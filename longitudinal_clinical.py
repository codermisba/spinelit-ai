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

PROMPT = """You write a plain-language longitudinal spine-symptom summary for a patient.

STRICT RULES:
- Use ONLY the FACTS below. Never invent a disease, grade, date or medication.
- Do NOT diagnose. Say "a pattern that may be worth discussing" instead of
  "you have" or "this confirms".
- Do NOT state any number of years to severe, any percentage, any probability,
  any grade, or any numeric risk score. Describe the trajectory qualitatively
  (for example: "stable", "slowly changing", "may fluctuate").
- Do NOT name any medication, dose, brand, supplement or prescription. The
  medication section must only list topics to ask a clinician about.
- If red flags are present, say the person should seek prompt clinical review.
- End the summary by saying this is a research-prototype estimate that needs
  clinician review and is not a diagnosis.
- 5 to 8 short sentences in `summary`, plain prose, no markdown, no bullets.
- Return VALID JSON with exactly these keys: summary, patterns_to_discuss,
  trajectory, precautions, medication_topics. All list values are strings.

FACTS:
{facts}
"""

# Text that must never reach the user in this mode.
_FORBIDDEN_TEXT = [
    (re.compile(r"\b\d+(?:\.\d+)?\s*%", re.I), "percentage/risk"),
    (re.compile(r"\b\d+\s*(?:years?|yrs?)\b", re.I), "numeric timeline"),
    (re.compile(r"\b\d+\s*(?:mg|ml|mcg|tablets?|capsules?|doses?)\b", re.I), "dose"),
    (re.compile(
        r"\b(?:ibuprofen|paracetamol|acetaminophen|naproxen|diclofenac|"
        r"prednisone|gabapentin|opioid|codeine|morphine)\b", re.I),
     "named medication"),
    (re.compile(r"\b(?:you have|you are diagnosed with|this confirms|definitely)\b", re.I),
     "diagnostic certainty"),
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
    if facts["mri_available"]:
        severe = [
            finding for finding in facts["mri_findings"]
            if "IV" in finding or "V" in finding or "Severe" in finding
        ]
        if severe:
            reasons.append("MRI shows at least one severely graded level")

    if not reasons:
        return "indeterminate", ["not enough clinical detail to classify"]
    weight = len(reasons) + (2 if flags["red_flags"] else 0)
    if weight >= 5:
        return "high", reasons
    if weight >= 2:
        return "moderate", reasons
    return "low", reasons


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

    summary = (
        f"Based on the clinical details you provided, your symptom pattern "
        f"({symptom_text}) is classified here as {band} concern for further "
        f"clinical discussion. This classification uses only what you "
        f"reported"
    )
    if facts["mri_available"]:
        summary += " and the MRI findings supplied with this request"
    summary += (
        ". A pattern like this can fluctuate; an unreliable time-to-severe "
        "estimate cannot be given from these inputs alone. A clinician needs "
        "to confirm what is causing the symptoms. "
        + DISCLAIMER
    )

    patterns: list[str] = []
    if flags["radiation"] and (flags["numbness"] or flags["tingling"] or flags["weakness"]):
        patterns.append("a nerve-root irritation pattern to discuss with a clinician")
    elif flags["numbness"] or flags["tingling"]:
        patterns.append("a sensory-change pattern to discuss with a clinician")
    if facts["pain_years"] is not None and facts["pain_years"] >= 5:
        patterns.append("a persistent low-back symptom pattern")
    if not patterns:
        patterns.append("a non-specific low-back symptom pattern needing clinical correlation")
    if facts["mri_available"]:
        patterns.append("MRI context is included below; it does not by itself establish a diagnosis")

    trajectory = (
        "The available information supports only a qualitative outlook: "
        "symptoms may remain stable, fluctuate, or gradually change."
    )
    if band == "high":
        trajectory = (
            "The reported pattern warrants prompt clinical review; symptoms "
            "should not be assumed to be harmless or self-limiting."
        )
    elif band == "low":
        trajectory = "The reported pattern appears lower-concern, but new or worsening symptoms should be reassessed."

    precautions = [
        "Keep a simple symptom diary (pain level, activities, numbness, tingling) to share with your clinician.",
        "Avoid prolonged sitting or heavy lifting that clearly worsens symptoms; stay gently active within a comfortable range.",
        "Seek prompt medical assessment for new leg weakness, bowel or bladder changes, fever, or pain after significant trauma.",
    ]
    meds = [
        "Whether a pain reliever or anti-inflammatory is appropriate for you — ask your clinician.",
        "Whether any medicine you already take affects the choice of pain treatment — ask your clinician.",
        "Non-drug options (physiotherapy, activity pacing, sleep and stress management) to discuss with your clinician.",
    ]

    rationale = [f"Input used: {reason}." for reason in reasons]
    limitations = [
        "The classification is a transparent heuristic on self-reported inputs, not a validated risk model.",
        "No numeric probability, percentage, grade or year-to-severe estimate is produced.",
    ]
    if not facts["mri_available"]:
        limitations.append("No imaging was provided, so no imaging findings were used.")
    else:
        limitations.append("MRI findings were supplied as context; the LLM did not receive image pixels.")

    report = "\n".join([
        "LONGITUDINAL CLINICAL SUMMARY (research prototype)",
        f"Concern band: {band}",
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
    try:
        from llm import make_client
        client = make_client(provider)
        answer = client.complete_json(
            PROMPT.format(facts=json.dumps(facts, indent=2, default=str)),
            response_schema=RESPONSE_SCHEMA,
        )
    except Exception as exc:  # noqa: BLE001 - optional LLM; deterministic stays
        fallback.errors.append(f"{type(exc).__name__}: {exc}")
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

    band, reasons = _heuristic_band(facts)
    rationale = [f"Input used: {reason}." for reason in reasons]
    limitations = list(fallback.limitations)
    limitations.append("The narrative was written by an LLM from the listed facts; it is not a clinical diagnosis.")
    report = "\n".join([
        "LONGITUDINAL CLINICAL SUMMARY (research prototype)",
        f"Concern band: {band}",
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
        source=(provider or "").strip().lower() or "llm",
        llm_used=True,
        llm_model=getattr(client, "model", None),
        numeric_model_available=False,
        overall_risk=None,
    )
