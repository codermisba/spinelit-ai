"""
schemas.py
==========

Structured data contracts shared across every agent in the pipeline.

Using pydantic keeps fields typed and lets the LLM agents return clean,
validatable JSON (see `SchemaModel` helpers for parsing LLM output).

Key objects
-----------
- PatientInput      : raw case inputs (image path + clinical + symptoms text)
- StructuredSymptoms: free-text symptoms parsed into structured fields
- LevelFinding      : per-disc-level numeric finding for ONE disease
- EvidenceCard      : full machine-output evidence (what the models say)
- ClinicalInterpretation : fusion agent's reasoned assessment
- VerificationResult: critique agent's audit of the interpretation
- LongitudinalAssessment: progression prediction + agent explanation
- FinalReport       : radiologist-style narrative + tables
- PipelineResult    : everything bundled for the UI / export
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, Field

from config import DISC_LEVELS, VERTEBRAE


# ------------------------------------------------------------------
# Structured schemas returned by LLM agents (pydantic)
# ------------------------------------------------------------------

class StructuredSymptoms(BaseModel):
    """Free-text symptoms -> structured clinical signs."""
    pain_location: str = Field(default="", description="e.g. lower back (lumbar)")
    pain_radiation: str = Field(
        default="", description="radiation, e.g. to legs/buttock/bilateral"
    )
    neuro_symptoms: str = Field(
        default="", description="numbness, tingling, weakness, claudication"
    )
    pain_quality: str = Field(
        default="", description="sharp/dull/burning/radicular/mechanical"
    )
    exacerbating: str = Field(default="", description="what worsens the pain")
    relieving: str = Field(default="", description="what relieves the pain")
    pain_duration_hint: str = Field(
        default="", description="how long the pain has been present"
    )
    red_flags: str = Field(
        default="", description="any red-flag symptoms (cauda equina, fever, etc.)"
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="agent confidence the extraction matches the patient's words",
    )


class LevelFinding(BaseModel):
    """Numeric finding for a single disc level (DDD / Pfirrmann)."""
    level: str
    pfirrmann_grade: Optional[float] = None   # predicted Pfirrmann grade 1-5
    pfirrmann_label: str = ""                 # e.g. "III"
    severity: str = ""                        # Normal/Mild/Moderate/Severe
    class_probabilities: list[float] = Field(default_factory=list)  # 5 softmax probs
    raw_confidence: float = 0.0               # max class probability 0-1
    calibrated_probability: float = 0.0       # calibrated P(Pfirrmann >= 2)
    localization_quality: float = 0.0         # landmark quality 0-1
    evidence: str = ""                        # human-readable evidence for the finding


class EvidenceCard(BaseModel):
    """All machine-produced evidence for a case (vision + longitudinal)."""
    image_processed: bool = False
    image_name: str = ""
    image_size: list[int] = Field(default_factory=list)  # [width, height]
    landmark_points: list[list[float]] = Field(default_factory=list)
    landmark_conf: list[float] = Field(default_factory=list)
    geometric_indicators: list[dict] = Field(default_factory=list)
    ddd: list[LevelFinding] = Field(default_factory=list)
    ddd_available: bool = True
    detections: list[dict] = Field(default_factory=list)
    detection_source: str = ""
    segmentation: dict = Field(default_factory=dict)
    model_tasks: dict = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class Differential(BaseModel):
    """A single candidate diagnosis with evidence ties."""
    disease: str
    likelihood: float = Field(ge=0.0, le=1.0, description="0-1 probability")
    rationale: str = Field(default="", description="why, with cited evidence")
    evidence_ids: list[str] = Field(default_factory=list, description="evidence citations")


class ClinicalInterpretation(BaseModel):
    """Fusion agent's reasoned interpretation (per disease + overall)."""
    summaries: dict[str, str] = Field(
        default_factory=dict, description="per-disease narrative summary"
    )
    differentials: list[Differential] = Field(default_factory=list)
    key_evidence: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class VerificationItem(BaseModel):
    """Critique of one diagnosis/claim from the fusion agent."""
    claim: str = ""
    supports: str = ""            # evidence supporting the claim
    conflicts: str = ""           # evidence contradicting it (if any)
    status: str = "confirmed"     # confirmed | contested | rejected | low_confidence
    correction: str = ""          # suggested correction if contested/rejected
    agree_probability: float = Field(default=1.0, ge=0.0, le=1.0)


class VerificationResult(BaseModel):
    """Critique agent's audit of the clinical interpretation."""
    overall_status: str = "approved"   # approved | needs_revision | rejected
    items: list[VerificationItem] = Field(default_factory=list)
    summary: str = ""
    consistency_notes: list[str] = Field(default_factory=list)


class LongitudinalAssessment(BaseModel):
    """Progression prediction from the longitudinal model + agent explanation."""
    years_ahead: float = 5.0
    numeric_model_available: bool = False
    overall_risk: float = 0.0
    per_level_future_grade: list[float] = Field(default_factory=list)
    per_level_worsening_risk: list[float] = Field(default_factory=list)
    narrative: str = ""


class ClinicalLongitudinalInput(BaseModel):
    """Patient-reported context for the image-free / image-optional mode."""
    age: Optional[int] = Field(default=None, ge=1, le=110)
    sex: str = ""
    pain_scale: Optional[float] = Field(default=None, ge=0, le=10)
    pain_years: Optional[float] = Field(default=None, ge=0, le=60)
    start_year: Optional[int] = None
    modality: str = ""
    symptoms_text: str = ""
    symptoms: dict[str, Any] = Field(default_factory=dict)
    years_ahead: float = Field(default=5.0, ge=0, le=10)


class ClinicalLongitudinalAssessment(BaseModel):
    """Research-safe longitudinal summary produced by the clinical LLM mode.

    ``overall_risk`` deliberately stays ``None``: no validated numeric
    time-to-severe model exists, so no probability or year count is reported.
    """
    horizon_years: float = 5.0
    severity_band: str = "indeterminate"   # low | moderate | high | indeterminate
    summary: str = ""
    patterns_to_discuss: list[str] = Field(default_factory=list)
    trajectory: str = ""
    precautions: list[str] = Field(default_factory=list)
    medication_topics: list[str] = Field(default_factory=list)
    mri_findings: list[str] = Field(default_factory=list)
    mri_findings_used: bool = False
    vision_used: bool = False
    # PNG data URLs returned only when a real MRI file was supplied.  They let
    # the UI show the same input / segmentation / annotation trio as
    # ``/api/analyze`` without a second upload.
    input_image_data_url: str = ""
    segmentation_image_data_url: str = ""
    annotated_image_data_url: str = ""
    model_status: dict = Field(default_factory=dict)
    rationale: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    report_text: str = ""
    disclaimer: str = ""
    source: str = "deterministic"
    llm_used: bool = False
    llm_model: Optional[str] = None
    numeric_model_available: bool = False
    overall_risk: Optional[float] = None
    errors: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    """Radiologist-style written report generated by the report-writer agent."""
    impression: str = ""
    findings: str = ""
    diagnoses: list[dict] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    confidence_statement: str = ""
    caveats: list[str] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Everything the pipeline produced for one case (UI / export)."""
    patient: dict = Field(default_factory=dict)
    symptoms: Optional[StructuredSymptoms] = None
    evidence: Optional[EvidenceCard] = None
    interpretation: Optional[ClinicalInterpretation] = None
    verification: Optional[VerificationResult] = None
    longitudinal: Optional[LongitudinalAssessment] = None
    report: Optional[FinalReport] = None
    annotated_image_path: str = ""
    model_status: dict = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict:
        return self.model_dump()


# ------------------------------------------------------------------
# Plain (non-pydantic) input/output objects
# ------------------------------------------------------------------

@dataclass
class PatientInput:
    """Raw inputs for one case."""
    image_path: str = ""
    age: Optional[int] = None
    sex: str = ""
    pain_scale: Optional[float] = None     # VAS 0-10
    modality: str = ""                     # xray | mri
    pain_years: Optional[float] = None
    start_year: Optional[int] = None
    symptoms_text: str = ""
    years_ahead: float = 5.0

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------
# Helpers to build per-level findings
# ------------------------------------------------------------------

def _level_map(items: list[LevelFinding]):
    return {f.level: f for f in items}


def build_evidence_card(
    points,
    localization_conf,
    pixels,
    geo,
    ddd_grade,
    ddd_prob,
    ddd_conf,
    image_name: str = "",
    calibrate=None,
    ddd_available: bool = True,
    image_size=None,
) -> EvidenceCard:
    """Assemble a full EvidenceCard from raw vision-engine arrays."""
    card = EvidenceCard(
        image_processed=True,
        image_name=image_name,
        ddd_available=bool(ddd_available),
    )
    if image_size is not None:
        card.image_size = [int(image_size[0]), int(image_size[1])]
    card.landmark_points = [[float(x), float(y)] for x, y in points]
    card.landmark_conf = [float(c) for c in localization_conf]
    card.geometric_indicators = list(geo)

    # When the Pfirrmann head was never trained (no ddd_labels.csv) we must
    # not report random grades.  Landmarks + geometry are still valid.
    if not ddd_available:
        card.notes.append(
            "DDD (Pfirrmann) grading unavailable: the checkpoint has no "
            "trained DDD head (dataset/ddd_labels.csv was absent at training "
            "time). Landmark localisation and geometry are still valid."
        )
        return card

    for i, level in enumerate(DISC_LEVELS):
        g_grade = float(ddd_grade[i])
        g_prob_row = [float(p) for p in ddd_prob[i]]
        g_rc = float(ddd_conf[i])
        # Probability of *any* degeneration (Pfirrmann >= 2) is the model's
        # probability mass on grades 2-5.  This is what the isotonic
        # calibrator is fitted against (see train_calibrator.py), so the
        # reported probability is a real P(DDD), not P(predicted grade).
        p_ddd = float(min(1.0, max(0.0, sum(g_prob_row[1:]))))
        g_sev, g_prob = calibrate_ddd(g_grade, p_ddd) if calibrate else (
            severity_grade(g_grade), p_ddd
        )
        g_label = pfirrmann_label(g_grade)
        g_ev = (
            f"Model Pfirrmann grade {g_grade:.0f} ({g_label}, {g_sev}); "
            f"class probabilities {[round(p,2) for p in g_prob_row]}; "
            f"calibrated P(DDD) {g_prob:.2f}; "
            f"model confidence {g_rc:.2f}."
        )
        card.ddd.append(LevelFinding(
            level=level, pfirrmann_grade=round(g_grade, 3),
            pfirrmann_label=g_label, severity=g_sev,
            class_probabilities=g_prob_row,
            raw_confidence=round(g_rc, 3),
            calibrated_probability=round(g_prob, 3),
            localization_quality=round(
                float(localization_conf[len(VERTEBRAE) + i]), 3
            ),
            evidence=g_ev,
        ))

    return card


def severity_grade(pfirrmann_grade: float) -> str:
    g = round(float(pfirrmann_grade))
    if g <= 1:
        return "Normal"
    if g == 2:
        return "Mild"
    if g == 3:
        return "Moderate"
    return "Severe"


def pfirrmann_label(grade: float) -> str:
    from config import PFRRMANN_GRADES
    g = min(max(int(round(float(grade))) - 1, 0), len(PFRRMANN_GRADES) - 1)
    return PFRRMANN_GRADES[g]


def calibrate_ddd(pfirrmann_grade: float, raw_conf: float) -> tuple[str, float]:
    """
    Deterministic fallback calibration (no fitted calibrator):
    P(grade) blends the raw max-class confidence with a grade-based prior.
    When a fitted calibrator exists this is overridden in `calibration.py`.
    """
    severity = severity_grade(pfirrmann_grade)
    severity_prior = {"Normal": 0.30, "Mild": 0.50, "Moderate": 0.75,
                      "Severe": 0.90}.get(severity, 0.5)
    probability = 0.6 * severity_prior + 0.4 * raw_conf
    return severity, max(0.0, min(1.0, probability))
