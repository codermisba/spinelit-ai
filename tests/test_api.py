"""
API server tests.

No trained checkpoint is required: without one the health endpoint reports
the missing model and /api/analyze returns a clear 503 so the frontend can
degrade gracefully.  The demo path only runs when mock_vision=true.
"""

import base64

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api_server
from api_server import app, evidence_to_inputs, _png_data_url
from schemas import EvidenceCard, LevelFinding

client = TestClient(app)


def test_each_request_gets_fresh_llm_provider_attempts():
    import llm
    llm._mark_provider_failed("gemini")
    assert llm._provider_recently_failed("gemini") is True
    assert client.get("/api/health").status_code == 200
    assert llm._provider_recently_failed("gemini") is False


@pytest.fixture
def missing_checkpoint(monkeypatch, tmp_path):
    """Force a deterministic 'no model available' state.

    These tests must not depend on whether the developer has trained a
    checkpoint locally, so point the registry at a file that cannot exist and
    drop the cached engine.  monkeypatch restores both at teardown.
    """
    monkeypatch.setenv(
        "VISION_CHECKPOINT", str(tmp_path / "definitely_missing_model.pth")
    )
    monkeypatch.setattr(api_server, "_ENGINE", None)
    return tmp_path


def test_health_reports_status_ok():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "vision" in body
    assert isinstance(body["ready"], bool)
    assert isinstance(body["gemini_configured"], bool)


def test_health_is_non_blocking_while_engine_warms(monkeypatch):
    """Render's 5-second health check must never wait for the vision warmup."""
    monkeypatch.setattr(api_server, "_ENGINE", None)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is False
    assert body["vision"]["warming"] is True
    assert api_server._ENGINE is None  # health did not trigger a blocking load


def test_root_reports_service_metadata():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "Spine MRI Decision Support API"
    assert "version" in body
    assert "/api/analyze" in body["endpoints"]
    assert "registry" in body


def test_analyze_without_checkpoint_returns_503_when_mock_disabled(
    missing_checkpoint,
):
    r = client.post(
        "/api/analyze",
        files={"file": ("scan.png", _png_bytes(), "image/png")},
        data={"use_llm": "true", "mock_vision": "false"},
    )
    assert r.status_code == 503
    body = r.json()
    assert "detail" in body
    assert body.get("model_status") is not None


def test_analyze_without_checkpoint_never_falls_back_to_mock_by_default(
    missing_checkpoint,
):
    r = client.post(
        "/api/analyze",
        files={"file": ("scan.png", _png_bytes(), "image/png")},
        data={"use_llm": "false", "mock_vision": ""},
    )
    assert r.status_code == 503
    assert r.json()["model_status"]["loaded"] is False


def test_analyze_bad_image_returns_400():
    r = client.post(
        "/api/analyze",
        files={"file": ("bad.txt", b"not an image", "text/plain")},
    )
    assert r.status_code == 400


def test_evidence_to_inputs_mapping_includes_model_version():
    card = EvidenceCard(
        image_processed=True,
        landmark_points=[[0.5, 0.4] for _ in range(10)],
        landmark_conf=[0.9] * 10,
        geometric_indicators=[
            {"level": "L1/L2", "relative_space": 1.02, "narrowed": False,
             "offset_ratio": 0.04, "offset_flag": False},
            {"level": "L4/L5", "relative_space": 0.72, "narrowed": True,
             "offset_ratio": 0.05, "offset_flag": False},
        ],
        ddd=[
            LevelFinding(level="L1/L2", pfirrmann_grade=3.0, raw_confidence=0.44,
                         calibrated_probability=0.45),
            LevelFinding(level="L5/S1", pfirrmann_grade=2.0, raw_confidence=0.6,
                         calibrated_probability=0.55),
        ],
    )
    ddd, geo = evidence_to_inputs(card, model_version="20260501-120000")
    assert len(ddd) == 2
    assert ddd[0]["level"] == "L1/L2"
    assert ddd[0]["model_version"] == "20260501-120000"
    assert geo[0]["level"] == "L1/L2"
    # narrowed -> space_narrowed True; offset_flag -> listhesis_possible
    assert geo[1]["space_narrowed"] is True
    assert geo[0]["listhesis_possible"] is False
    assert "landmark_confidence" in geo[0]


def test_png_data_url_shape():
    url = _png_data_url(Image.new("RGB", (8, 8)))
    assert url.startswith("data:image/png;base64,")
    raw = base64.b64decode(url.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_mock_vision_explicit_end_to_end():
    """The demo path runs only when mock_vision=true is passed explicitly."""
    r = client.post(
        "/api/analyze",
        files={"file": ("scan.png", _png_bytes(), "image/png")},
        data={
            "use_llm": "false",
            "mock_vision": "true",
            "clinical": '{"age": 52, "symptoms": {"right_leg_numbness": true}}',
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["mock_vision"] is True
    assert body["report"] is not None
    assert body["report"]["overall_status"]
    assert body["annotated_image_data_url"].startswith("data:image/png;base64,")
    assert body["evidence"]["image_processed"] is True
    assert body["case"]["overall_status"] == "NEEDS_REVIEW"


def test_api_key_is_enforced_when_configured(monkeypatch):
    monkeypatch.setattr(api_server, "API_KEYS", ["s3cret-key"])
    try:
        r = client.post(
            "/api/analyze",
            files={"file": ("scan.png", _png_bytes(), "image/png")},
            data={"mock_vision": "true"},
        )
        assert r.status_code == 401

        r = client.post(
            "/api/analyze",
            headers={"X-Api-Key": "s3cret-key"},
            files={"file": ("scan.png", _png_bytes(), "image/png")},
            data={"mock_vision": "true"},
        )
        assert r.status_code == 200
    finally:
        monkeypatch.setattr(api_server, "API_KEYS", [])


def _png_bytes() -> bytes:
    import io
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 10, 30)).save(buf, format="PNG")
    return buf.getvalue()