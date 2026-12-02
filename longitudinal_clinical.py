"""
longitudinal_clinical.py
========================

Image-optional, LLM-based longitudinal assessment.

Two branches:

* **No MRI** — only the patient-reported clinical profile (age, sex, pain
  scale, pain duration, numbness/tingling, red flags, free-text symptoms) is
  used.
* **MRI provided** — the vision engine's findings are added as *context* to
  the same clinical profile before the LLM writes the summary.

Safety contract
---------------
This is a research-prototype decision-support aid, not a diagnosis:

* no numeric year-to-severe estimate, no probability/percentage;
* no named medication, dose or prescription — only topics for a clinician;
* "patterns to discuss", never a confirmed disease;
* any LLM failure or unsafe wording falls back to a deterministic,
  evidence-grounded narrative.

The LLM receives text facts only (no image pixels).
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from schemas import ClinicalLongitudinalAssessment, ClinicalLongitudinalInput

DISCLAIMER = (
    "This is an estimate from a research prototype based on information you "
    "provided, not a diagnosis. A qualified clinician must review it before "
    "any treatment decision."
)

# Heuristic banding is explicitly labelled as non-validated; it is not a
# calibrated risk score and never becomes a probability or year count.
_HIGH_FLAGS = ("red_flags", "weakness", "bowel", "bladder", "fever", "trauma")

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "patterns_to_discuss": {"type": "ARRAY", "items": {"type": "STRING"}},
        "trajectory": {"type": "STRING"},
        "precautions": {"type": "ARRAY", "items": {"type": "STRING"}},
        "medication_topics": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": [
        "summary", "patterns_to_discuss", "trajectory",
        "precautions", "medication_topics",
    ],
}

PROMPT = """You write a detailed plain-language longitudinal spine-symptom summary for a patient.

STRICT RULES:
- Use ONLY the FACTS below. Never invent a disease, finding, date, medication
  or detail the patient did not provide.
- Clearly separate (a) what the patient reported, (b) what the MRI model output
  says when mri_available is true, and (c) what is unknown. Never imply the MRI
  model output is a radiologist's diagnosis.
- Do NOT diagnose. Say "a pattern that may be worth discussing" instead of
  "you have" or "this confirms".
- Do NOT state any number of years to severe, any percentage, any probability,
  any numeric risk score, or any future grade. Describe the trajectory
  qualitatively (for example: "stable", "slowly changing", "may fluctuate").
  Never write a number (digits or words such as "three") immediately before
  "year" or "years". If duration matters, say "over a prolonged period". Never
  mention the outlook horizon as a number.
- Use "you reported ..." for symptoms. Do not use "you have ..." to state a
  diagnosis or name a disease as confirmed.
- You may reference an MRI finding's level and reported grade ONLY as model
  context, never as a prediction of what will happen.
- Do NOT name any medication, dose, brand, supplement or prescription, even as
  an example. The medication section must only list questions to ask a
  clinician about, such as whether a pain reliever is appropriate.
- If red flags are present, say the person should seek prompt clinical review.
- End the summary by saying this is a research-prototype estimate that needs
  clinician review and is not a diagnosis.
- Be specific and accurate about the facts that ARE present, and explicit about
  the important facts that are missing. Do not pad with generic reassurance.
- `summary`: 8 to 12 sentences, plain prose, no markdown, no bullets. Cover:
  the reported symptoms and their distribution; the reported pain level and
  duration in qualitative terms; what the MRI context adds or does not add;
  which everyday factors can influence the course; what cannot be concluded;
  and the recommended next step with the red-flag advice.
- `patterns_to_discuss`: 3 to 5 items. Each item names the observed pattern,
  why a clinician may want to assess it, and what information would help.
- `trajectory`: 3 to 4 sentences describing possible qualitative courses and
  the modifiable factors that could affect them. No numbers, no probabilities.
- `precautions`: 4 to 6 concrete, actionable items, including when to seek
  urgent care.
- `medication_topics`: 3 to 5 questions for a clinician. No drug names or doses.
- Return VALID JSON with exactly these keys: summary, patterns_to_discuss,
  trajectory, precautions, medication_topics. All list values are strings.

FACTS:
{facts}
"""

# Text that must never reach the user in this mode.
_WORD_NUMBERS = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)
_FORBIDDEN_TEXT = [
    (re.compile(rf"\b(?:\d+(?:\.\d+)?|{_WORD_NUMBERS})\s*(?:%|percent\b|per cent\b)", re.I),
     "percentage/risk"),
    (re.compile(rf"\b(?:\d+|{_WORD_NUMBERS})\s*(?:years?|yrs?)\b", re.I),
     "numeric timeline"),
    (re.compile(r"\b\d+\s*(?:mg|ml|mcg|tablets?|capsules?|doses?)\b", re.I), "dose"),
    (re.compile(
        r"\b(?:ibuprofen|paracetamol|acetaminophen|naproxen|diclofenac|"
        r"prednisone|gabapentin|opioid|codeine|morphine)\b", re.I),
     "named medication"),
    (re.compile(r"\b(?:you are diagnosed with|this confirms|definitely)\b", re.I),
     "diagnostic certainty"),
    (re.compile(
        r"\byou have (?:a |an )?(?:diagnosis|degenerative|disc herniation|"
        r"herniated disc|spinal stenosis|arthritis|disease|disorder)\b", re.I),
     "diagnosis"),
]


def validate_clinical_text(text: str) -> list[str]:
    """Return human-readable violations; empty means the prose is safe."""
    errors: list[str] = []
    for pattern, reason in _FORBIDDEN_TEXT:
        if pattern.search(text or ""):
            errors.append(f"Rejected {reason} in LLM output.")
    return errors


def _flag(profile: ClinicalLongitudinalInput, name: str,
          synonyms: tuple[str, ...]) -> bool:
    symptoms = profile.symptoms or {}
    for key, value in symptoms.items():
        if key.lower() in (name,) + synonyms:
            return bool(value)
    text = (profile.symptoms_text or "").lower()
    return any(word in text for word in (name,) + synonyms)


def symptom_flags(profile: ClinicalLongitudinalInput) -> dict[str, bool]:
    """Normalise structured flags + free text into the facts used for text."""
    return {
        "numbness": _flag(profile, "numbness", ("numb", "pins and needles")),
        "tingling": _flag(profile, "tingling", ("tingl", "pins and needles")),
        "weakness": _flag(profile, "weakness", ("leg weakness", "foot drop")),
        "radiation": _flag(profile, "radiation", ("radiating", "leg pain", "sciatica")),
        "red_flags": any(
            _flag(profile, flag, (flag,))
            for flag in _HIGH_FLAGS
        ),
    }


def build_facts(
    profile: ClinicalLongitudinalInput,
    mri_findings: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Small, explicit fact sheet shared by the prompt and deterministic text."""
    flags = symptom_flags(profile)
    return {
        "age": profile.age,
        "sex": profile.sex or "not stated",
        "pain_scale": profile.pain_scale,
        "pain_years": profile.pain_years,
        "start_year": profile.start_year,
        "modality": profile.modality or "not stated",
        "symptoms_text": profile.symptoms_text or "",
        "symptom_flags": flags,
        "horizon_years": profile.years_ahead,
        "numeric_time_to_severe_available": False,
        "mri_findings": list(mri_findings or []),
        "mri_available": bool(mri_findings),
    }


def findings_from_evidence(card) -> list[str]:
    """Derive MRI context from a real EvidenceCard; never invent findings."""
    out: list[str] = []
    for level in getattr(card, "ddd", []) or []:
        label = getattr(level, "pfirrmann_label", "") or ""
        grade = getattr(level, "pfirrmann_grade", None)
        severity = getattr(level, "severity", "") or ""
        if grade is None and not severity and not label:
            continue
        label = label or (f"grade {grade}" if grade is not None else "grade not reported")
        out.append(f"{getattr(level, 'level', '?')}: Pfirrmann {label} ({severity or 'severity not reported'})")
    detections = getattr(card, "detections", []) or []
    if detections:
        out.append(f"{len(detections)} vertebral/disc blocks localized on the MRI")
    segmentation = getattr(card, "segmentation", None)
    if isinstance(segmentation, dict) and segmentation.get("available"):
        out.append("U-Net segmentation of vertebra/disc/canal available")
    return out


def _heuristic_band(facts: dict[str, Any]) -> tuple[str, list[str]]:
    """Label reportable inputs only; explicitly not a calibrated risk score."""
    reasons: list[str] = []
    flags = facts["symptom_flags"]
    if flags["red_flags"]:
        reasons.append("reported red-flag symptoms")
    if facts["pain_scale"] is not None and facts["pain_scale"] >= 7:
        reasons.append("high pain scale")
    elif facts["pain_scale"] is not None and facts["pain_scale"] >= 4:
        reasons.append("moderate pain scale")
    if facts["pain_years"] is not None and facts["pain_years"] >= 5:
        reasons.append("long-standing pain")
    if flags["weakness"]:
        reasons.append("reported weakness")
    if flags["numbness"] or flags["tingling"]:
        reasons.append("reported numbness/tingling")
    if flags["radiation"]:
        reasons.append("pain radiating beyond the low back")
    if facts["age"] is not None and facts["age"] >= 60:
        reasons.append("older age group")
    severe_findings: list[str] = []
    if facts["mri_available"]:
        severe_findings = [
            finding for finding in facts["mri_findings"]
            if re.search(r"\b(?:IV|V)\b", finding) or "Severe" in finding
        ]
        if severe_findings:
            reasons.append("MRI shows at least one severely graded level")

    if not reasons:
        return "indeterminate", ["not enough clinical detail to classify"]
    weight = (
        len(reasons)
        + (2 if flags["red_flags"] else 0)
        + (2 if severe_findings else 0)
    )
    if weight >= 5:
        return "high", reasons
    if weight >= 2:
        return "moderate", reasons
    return "low", reasons


def _duration_phrase(pain_years: Optional[float]) -> str:
    """Qualitative duration for prompts/reports; never a numeric timeline."""
    if pain_years is None:
        return "not stated"
    if pain_years < 1:
        return "a recent onset of symptoms"
    if pain_years < 5:
        return "a symptom course lasting beyond the first few months"
    return "long-standing symptoms"


def _prompt_facts(facts: dict[str, Any]) -> dict[str, Any]:
    """Facts for the LLM with numeric timelines replaced by qualitative text.

    A raw ``pain_years``/``horizon_years`` value invites the model to write
    "in 3 years", which the safety validator must reject. The deterministic
    code still uses the numeric values internally.
    """
    prompt_facts = dict(facts)
    prompt_facts["pain_duration"] = _duration_phrase(facts.get("pain_years"))
    prompt_facts.pop("pain_years", None)
    prompt_facts.pop("horizon_years", None)
    prompt_facts["outlook_horizon"] = (
        "qualitative only; never state a number of years"
    )
    return prompt_facts


def _reported_context(profile: ClinicalLongitudinalInput) -> list[str]:
    """Qualitative descriptions of reported inputs, never a numeric timeline."""
    context: list[str] = []
    if profile.pain_scale is not None:
        if profile.pain_scale >= 7:
            context.append("a self-rated pain level in the high range")
        elif profile.pain_scale >= 4:
            context.append("a self-rated pain level in the moderate range")
        else:
            context.append("a self-rated pain level in the low range")
    if profile.pain_years is not None:
        context.append(_duration_phrase(profile.pain_years))
    if profile.age is not None:
        if profile.age >= 60:
            context.append("an older age group")
        elif profile.age < 30:
            context.append("a younger age group")
    return context


def deterministic_assessment(
    profile: ClinicalLongitudinalInput,
    mri_findings: Optional[list[str]] = None,
) -> ClinicalLongitudinalAssessment:
    """Evidence-grounded narrative used when no LLM is available."""
    facts = build_facts(profile, mri_findings)
    band, reasons = _heuristic_band(facts)
    flags = facts["symptom_flags"]

    described = []
    if flags["radiation"]:
        described.append("pain that radiates beyond the low back")
    if flags["numbness"]:
        described.append("numbness")
    if flags["tingling"]:
        described.append("tingling")
    if flags["weakness"]:
        described.append("weakness")
    symptom_text = ", ".join(described) or "the symptoms you described"
    context = _reported_context(profile)

    summary = f"You reported {symptom_text}."
    if context:
        summary += " You also described " + ", ".join(context) + "."
    if facts["mri_available"]:
        summary += (
            " The MRI model output supplied with this request is summarized "
            "below and was used only as context, not as a diagnosis."
        )
    else:
        summary += (
            " No MRI image was supplied, so this summary uses only the "
            "clinical details you entered."
        )
    summary += (
        f" Taking these details together, this report classifies the pattern "
        f"as {band} concern for further clinical discussion. This band is a "
        f"transparent rule applied to what you reported; it is not a validated "
        f"risk score, and it cannot establish the cause of the symptoms or "
        f"predict how they will change. The course of a spine symptom pattern "
        f"can remain stable, fluctuate, or change gradually, and it is often "
        f"shaped by factors a clinician can assess in person, such as "
        f"examination findings, function, sleep, activity tolerance and "
        f"response to simple care. The most useful next step is to review "
        f"these details with a clinician who can examine you and decide "
        f"whether further tests are needed. " + DISCLAIMER
    )

    patterns: list[str] = []
    if flags["radiation"] and (flags["numbness"] or flags["tingling"] or flags["weakness"]):
        patterns.append(
            "a nerve-root irritation pattern — pain radiating into the leg "
            "with sensory or strength changes — that a clinician may want to "
            "assess with an examination and a careful symptom history"
        )
    elif flags["numbness"] or flags["tingling"]:
        patterns.append(
            "a sensory-change pattern — numbness or tingling — that is worth "
            "discussing so a clinician can map its distribution and check "
            "nerve function"
        )
    if flags["weakness"]:
        patterns.append(
            "reported weakness, which needs an in-person examination to "
            "confirm whether it is true muscle weakness and which nerve or "
            "level may be involved"
        )
    if facts["pain_years"] is not None and facts["pain_years"] >= 5:
        patterns.append(
            "a persistent low-back symptom pattern, where the clinician may "
            "focus on function, activity tolerance and what has or has not "
            "helped over time"
        )
    if flags["red_flags"]:
        patterns.append(
            "reported red-flag features, which take priority over the "
            "longitudinal question and need prompt clinical assessment"
        )
    if facts["mri_available"]:
        patterns.append(
            "MRI model context is listed below; it can support a clinical "
            "discussion but does not by itself establish a diagnosis"
        )
    if len(patterns) < 2:
        patterns.append(
            "a non-specific low-back symptom pattern that needs clinical "
            "correlation, because the reported details alone do not localize "
            "a cause"
        )

    trajectory = (
        "The available information supports only a qualitative outlook: "
        "symptoms may remain stable, fluctuate, or change gradually. "
        "Function, sleep, activity tolerance and response to simple care can "
        "influence the course, and these are best reviewed in person."
    )
    if band == "high":
        trajectory = (
            "The reported pattern warrants prompt clinical review; symptoms "
            "should not be assumed to be harmless or self-limiting. A "
            "clinician should assess the reported red flags or weakness "
            "directly before any watch-and-wait approach. The longer-term "
            "course can still vary and needs to be reassessed after that "
            "review."
        )
    elif band == "low":
        trajectory = (
            "The reported pattern appears lower-concern, but new or worsening "
            "symptoms should be reassessed. It may remain stable or fluctuate "
            "with activity, sleep and load, so a symptom diary can make any "
            "change easier to discuss."
        )

    precautions = [
        "Keep a simple symptom diary (pain level, activities, numbness, tingling) to share with your clinician.",
        "Avoid prolonged sitting or heavy lifting that clearly worsens symptoms; stay gently active within a comfortable range.",
        "Seek prompt medical assessment for new leg weakness, bowel or bladder changes, fever, or pain after significant trauma.",
        "Bring any previous imaging and a list of current medicines to the appointment so the clinician can compare them with your history.",
        "Ask which warning signs should prompt same-day care, given your own symptom pattern.",
    ]
    meds = [
        "Whether a pain reliever or anti-inflammatory is appropriate for you — ask your clinician.",
        "Whether any medicine you already take affects the choice of pain treatment — ask your clinician.",
        "Whether a medicine needs review because of stomach, kidney, heart or sleep concerns — ask your clinician.",
        "Non-drug options (physiotherapy, activity pacing, sleep and stress management) to discuss with your clinician.",
    ]

    rationale = [f"Input used: {reason}." for reason in reasons]
    limitations = [
        "The classification is a transparent heuristic on self-reported inputs, not a validated risk model.",
        "No numeric probability, percentage, future grade or year-to-severe estimate is produced.",
    ]
    if not facts["mri_available"]:
        limitations.append("No imaging was provided, so no imaging findings were used.")
    else:
        limitations.append("MRI findings were supplied as context; the LLM did not receive image pixels.")
    if not flags["weakness"] and not flags["red_flags"]:
        limitations.append("No weakness or red-flag features were reported; this does not exclude them.")

    report = "\n".join([
        "LONGITUDINAL CLINICAL SUMMARY (research prototype)",
        f"Concern band: {band}",
        f"Reported symptoms: {symptom_text}",
        ("Reported context: " + " | ".join(context)) if context else "Reported context: not enough detail",
        f"Plain-language summary: {summary}",
        "Patterns to discuss: " + " | ".join(patterns),
        f"Qualitative trajectory: {trajectory}",
        "Precautions: " + " | ".join(precautions),
        "Medication topics for your clinician: " + " | ".join(meds),
        ("MRI findings used: " + " | ".join(facts["mri_findings"])) if facts["mri_findings"] else "MRI findings used: none",
        "Basis: " + " | ".join(rationale),
        "Limitations: " + " | ".join(limitations),
        f"Disclaimer: {DISCLAIMER}",
    ])

    return ClinicalLongitudinalAssessment(
        horizon_years=profile.years_ahead,
        severity_band=band,
        summary=summary,
        patterns_to_discuss=patterns,
        trajectory=trajectory,
        precautions=precautions,
        medication_topics=meds,
        mri_findings=list(mri_findings or []),
        mri_findings_used=bool(mri_findings),
        rationale=rationale,
        limitations=limitations,
        report_text=report,
        disclaimer=DISCLAIMER,
        source="deterministic",
        llm_used=False,
        numeric_model_available=False,
        overall_risk=None,
    )


def assess_longitudinal_clinical(
    profile: ClinicalLongitudinalInput,
    mri_findings: Optional[list[str]] = None,
    use_llm: bool = True,
    provider: Optional[str] = None,
) -> ClinicalLongitudinalAssessment:
    """Return the grounded clinical assessment, optionally written by an LLM."""
    fallback = deterministic_assessment(profile, mri_findings)
    if not use_llm:
        return fallback

    facts = build_facts(profile, mri_findings)
    import llm
    answer, client, used_provider, provider_errors = llm.complete_with_fallback(
        PROMPT.format(
            facts=json.dumps(_prompt_facts(facts), indent=2, default=str)
        ),
        response_schema=RESPONSE_SCHEMA,
        provider=provider,
        as_json=True,
    )
    if provider_errors:
        fallback.errors.extend(provider_errors)
    if client is None:
        return fallback

    if not isinstance(answer, dict):
        fallback.errors.append("LLM returned a non-object response.")
        return fallback

    def _text(key: str) -> str:
        value = answer.get(key, "")
        return value.strip() if isinstance(value, str) else ""

    def _list(key: str) -> list[str]:
        value = answer.get(key, [])
        if isinstance(value, str):
            value = [value]
        return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []

    summary = _text("summary")
    trajectory = _text("trajectory")
    patterns = _list("patterns_to_discuss")
    precautions = _list("precautions")
    meds = _list("medication_topics")

    joined = " ".join([summary, trajectory, *patterns, *precautions, *meds])
    problems = validate_clinical_text(joined)
    if not summary or problems:
        fallback.errors.append(
            "LLM output rejected: " + ("; ".join(problems) or "empty summary")
        )
        return fallback

    # Keep the answer complete: if the model omitted a section, use the
    # deterministic, evidence-grounded version rather than returning a gap.
    if not patterns:
        patterns = list(fallback.patterns_to_discuss)
    if not trajectory:
        trajectory = fallback.trajectory
    if not precautions:
        precautions = list(fallback.precautions)
    if not meds:
        meds = list(fallback.medication_topics)

    band, reasons = _heuristic_band(facts)
    rationale = [f"Input used: {reason}." for reason in reasons]
    limitations = list(fallback.limitations)
    limitations.append("The narrative was written by an LLM from the listed facts; it is not a clinical diagnosis.")
    flags = facts["symptom_flags"]
    described = []
    if flags["radiation"]:
        described.append("pain that radiates beyond the low back")
    if flags["numbness"]:
        described.append("numbness")
    if flags["tingling"]:
        described.append("tingling")
    if flags["weakness"]:
        described.append("weakness")
    symptom_text = ", ".join(described) or "the symptoms you described"
    context = _reported_context(profile)
    report = "\n".join([
        "LONGITUDINAL CLINICAL SUMMARY (research prototype)",
        f"Concern band: {band}",
        f"Reported symptoms: {symptom_text}",
        ("Reported context: " + " | ".join(context)) if context else "Reported context: not enough detail",
        f"Plain-language summary: {summary}",
        "Patterns to discuss: " + " | ".join(patterns),
        f"Qualitative trajectory: {trajectory}",
        "Precautions: " + " | ".join(precautions),
        "Medication topics for your clinician: " + " | ".join(meds),
        ("MRI findings used: " + " | ".join(facts["mri_findings"])) if facts["mri_findings"] else "MRI findings used: none",
        "Basis: " + " | ".join(rationale),
        "Limitations: " + " | ".join(limitations),
        f"Disclaimer: {DISCLAIMER}",
    ])
    return ClinicalLongitudinalAssessment(
        horizon_years=profile.years_ahead,
        severity_band=band,
        summary=summary,
        patterns_to_discuss=patterns,
        trajectory=trajectory,
        precautions=precautions,
        medication_topics=meds,
        mri_findings=list(mri_findings or []),
        mri_findings_used=bool(mri_findings),
        rationale=rationale,
        limitations=limitations,
        report_text=report,
        disclaimer=DISCLAIMER,
        source=used_provider or "llm",
        llm_used=True,
        llm_model=getattr(client, "model", None),
        numeric_model_available=False,
        overall_risk=None,
        errors=list(fallback.errors),
    )
