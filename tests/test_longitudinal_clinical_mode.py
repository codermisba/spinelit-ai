"""Image-optional longitudinal clinical assessment tests.

Safety invariants: no numeric time-to-severe, no probability, no named drug
or dose, no diagnosis, and graceful fallback when the LLM is unavailable.
"""

import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import llm
from api_server import app
from longitudinal_clinical import (
    _prompt_facts,
    assess_longitudinal_clinical,
    build_facts,
    validate_clinical_text,
)
from schemas import ClinicalLongitudinalInput

client = TestClient(app)


def _profile(**overrides):
    data = {
        "age": 42,
        "sex": "female",
        "pain_scale": 6.5,
        "pain_years": 3,
        "symptoms_text": "low back pain radiating into the leg, numbness, tingling",
        "symptoms": {
            "numbness": True,
            "tingling": True,
            "weakness": False,
            "radiation": True,
            "red_flags": False,
        },
    }
    data.update(overrides)
    return ClinicalLongitudinalInput(**data)


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (12, 12, 28)).save(buf, format="PNG")
    return buf.getvalue()


def test_deterministic_clinical_summary_is_grounded_and_safe():
    out = assess_longitudinal_clinical(_profile(), use_llm=False)
    assert out.source == "deterministic"
    assert out.llm_used is False
    assert out.severity_band in {"low", "moderate", "high", "indeterminate"}
    assert "numbness" in out.summary.lower()
    assert "radiates" in out.summary.lower()
    assert "not a diagnosis" in out.summary.lower()
    assert out.medication_topics
    assert all("clinician" in m.lower() for m in out.medication_topics)
    assert out.overall_risk is None
    assert out.numeric_model_available is False
    assert out.report_text.startswith("LONGITUDINAL CLINICAL SUMMARY")
    assert "Reported symptoms:" in out.report_text
    assert "Qualitative trajectory:" in out.report_text
    assert len(out.summary.split()) >= 80       # detailed, not a one-liner
    assert len(out.patterns_to_discuss) >= 2
    assert len(out.precautions) >= 4
    assert validate_clinical_text(out.summary + " " + out.report_text) == []


def test_deterministic_fallback_without_any_clinical_detail():
    out = assess_longitudinal_clinical(ClinicalLongitudinalInput(), use_llm=False)
    assert out.severity_band == "indeterminate"
    assert "not enough clinical detail" in out.report_text
    assert "No imaging was provided" in out.report_text


def test_red_flags_raise_concern_band():
    out = assess_longitudinal_clinical(
        _profile(symptoms={"red_flags": True}), use_llm=False)
    assert out.severity_band == "high"
    assert "prompt clinical review" in out.trajectory.lower()


def test_severe_mri_finding_raises_the_concern_band():
    out = assess_longitudinal_clinical(
        _profile(), ["L4/5: Pfirrmann V (Severe)"], use_llm=False)
    assert out.severity_band == "high"
    assert "severely graded" in out.report_text


def test_prompt_facts_replace_numeric_timelines():
    facts = build_facts(_profile())
    prompt_facts = _prompt_facts(facts)
    assert "pain_years" not in prompt_facts
    assert "horizon_years" not in prompt_facts
    assert prompt_facts["pain_duration"].startswith("a symptom course")
    assert "never state a number of years" in prompt_facts["outlook_horizon"]


def test_validate_clinical_text_rejects_unsafe_claims():
    assert validate_clinical_text("In 3 years it will become severe.")  # timeline
    assert validate_clinical_text("In three years it will become severe.")  # timeline
    assert validate_clinical_text("There is a 60% chance of progression.")  # percent
    assert validate_clinical_text("There is a sixty percent chance.")  # percent
    assert validate_clinical_text("Take ibuprofen 200mg daily.")  # drug + dose
    assert validate_clinical_text("You have degenerative disc disease.")  # diagnosis
    assert validate_clinical_text("This confirms the diagnosis.")  # certainty
    assert validate_clinical_text(
        "You have reported low back pain radiating to the leg.") == []
    assert validate_clinical_text(
        "The pattern may fluctuate and needs clinician review.") == []


def test_llm_success_is_used(monkeypatch):
    class FakeClient:
        model = "fake-flash"

        def complete_json(self, prompt, response_schema=None):
            assert "numbness" in prompt
            assert "numeric_time_to_severe_available" in prompt
            assert "8 to 12 sentences" in prompt
            assert "Clearly separate" in prompt
            return {
                "summary": "Your symptom pattern may be worth discussing with a clinician and needs review, not a diagnosis.",
                "patterns_to_discuss": ["a nerve-root irritation pattern to discuss"],
                "trajectory": "Symptoms may fluctuate over time.",
                "precautions": ["Keep a symptom diary to share with your clinician."],
                "medication_topics": ["Ask your clinician whether a pain reliever is appropriate for you."],
            }

    monkeypatch.setattr(llm, "make_client", lambda provider=None: FakeClient())
    out = assess_longitudinal_clinical(_profile(), use_llm=True, provider="gemini")
    assert out.llm_used is True
    assert out.source == "gemini"
    assert out.llm_model == "fake-flash"
    assert "nerve-root" in out.patterns_to_discuss[0]
    assert out.overall_risk is None


def test_llm_failure_falls_back_to_deterministic(monkeypatch):
    def boom(provider=None):
        raise RuntimeError("no api key")

    monkeypatch.setattr(llm, "make_client", boom)
    out = assess_longitudinal_clinical(_profile(), use_llm=True)
    assert out.llm_used is False
    assert out.source == "deterministic"
    assert "no api key" in out.errors[0]
    assert "not a diagnosis" in out.summary.lower()


def test_unsafe_llm_output_is_rejected(monkeypatch):
    class BadClient:
        model = "bad"

        def complete_json(self, prompt, response_schema=None):
            return {
                "summary": "In about 4 years this will be severe; take ibuprofen 200mg.",
                "patterns_to_discuss": [],
                "trajectory": "Worsening.",
                "precautions": [],
                "medication_topics": [],
            }

    monkeypatch.setattr(llm, "make_client", lambda provider=None: BadClient())
    out = assess_longitudinal_clinical(_profile(), use_llm=True)
    assert out.source == "deterministic"
    assert any("Rejected" in e for e in out.errors)


def test_api_clinical_only_without_file():
    r = client.post(
        "/api/longitudinal/clinical",
        data={
            "use_llm": "false",
            "clinical": '{"age": 42, "sex": "female", "pain_scale": 6, '
                        '"symptoms": {"numbness": true, "radiation": true}}',
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["vision_used"] is False
    assert body["mri_findings_used"] is False
    assert body["mri_findings"] == []
    assert body["overall_risk"] is None
    assert body["report_text"]
    assert body["disclaimer"]
    assert body["input_image_data_url"] == ""
    assert body["segmentation_image_data_url"] == ""
    assert body["annotated_image_data_url"] == ""


def test_api_rejects_invalid_clinical_json():
    r = client.post(
        "/api/longitudinal/clinical",
        data={"use_llm": "false", "clinical": "not json"},
    )
    assert r.status_code == 400


def test_api_with_mri_but_no_vision_model_returns_503(monkeypatch):
    class NoEngine:
        available = False

        def status(self):
            return {"loaded": False}

    monkeypatch.setattr("api_server._ENGINE", NoEngine())
    r = client.post(
        "/api/longitudinal/clinical",
        files={"file": ("scan.png", _png_bytes(), "image/png")},
        data={"use_llm": "false", "clinical": "{}"},
    )
    assert r.status_code == 503
    assert "vision model is not loaded" in r.json()["detail"]


def test_api_with_mri_includes_real_findings(monkeypatch):
    card = SimpleNamespace(
        ddd=[
            SimpleNamespace(level="L2/3", pfirrmann_grade=4.0,
                            pfirrmann_label="IV", severity="Severe")
        ],
        detections=[SimpleNamespace(label="L2")],
        segmentation={"available": True},
    )

    class FakeEngine:
        available = True

        def status(self):
            return {"loaded": True, "model_version": "test"}

        def analyze_full(self, image, image_name, explain=True):
            return {
                "card": card,
                "annotated_image": image.copy(),
                "segmentation_image": image.copy(),
            }

    monkeypatch.setattr("api_server._ENGINE", FakeEngine())
    r = client.post(
        "/api/longitudinal/clinical",
        files={"file": ("scan.png", _png_bytes(), "image/png")},
        data={"use_llm": "false", "clinical": '{"age": 50}'},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["vision_used"] is True
    assert body["mri_findings_used"] is True
    assert any("L2/3" in f for f in body["mri_findings"])
    assert "MRI findings used:" in body["report_text"]
    assert body["overall_risk"] is None
    for field in ("input_image_data_url", "segmentation_image_data_url",
                  "annotated_image_data_url"):
        assert body[field].startswith("data:image/png;base64,"), field


def test_ui_exposes_clinical_only_question_and_endpoint():
    r = client.get("/ui")
    assert r.status_code == 200
    html = r.text
    assert 'name="hasMri"' in html
    assert 'id="lngRun"' in html
    assert "/api/longitudinal/clinical" in html
    assert 'id="lngInputImage"' in html
    assert 'id="lngSegImage"' in html
    assert 'id="lngAnnotatedImage"' in html
    assert "Complete report" in html
    assert "fetchJson" in html
    assert "with an empty response" in html
    assert 'id="mock"' not in html
