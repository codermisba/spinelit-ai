"""Gemini -> OpenRouter fallback tests.

OpenRouter defaults to free models only. The key must come from the host
environment; tests use a fake key and a fake HTTP layer.
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

import llm
from longitudinal_clinical import assess_longitudinal_clinical
from schemas import ClinicalLongitudinalInput


class _Response:
    """Minimal urlopen() context manager."""

    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def _request_body(request) -> dict:
    return json.loads(request.data.decode("utf-8"))


def test_openrouter_defaults_to_free_router_with_json_mode(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen: list[dict] = []

    def fake_urlopen(request, timeout=None):
        seen.append(_request_body(request))
        return _Response({"choices": [{"message": {"content": '{"ok": true}'}}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    client = llm.make_client("openrouter")
    assert client.model == "openrouter/free"
    assert client.complete_json(
        'Return JSON {"ok": true}', response_schema={"type": "OBJECT"}
    ) == {"ok": True}
    assert seen[0]["model"] == "openrouter/free"
    assert seen[0]["response_format"] == {"type": "json_object"}
    # Keep a large visible-output budget and turn reasoning off by default.
    assert seen[0]["max_tokens"] >= 3000
    assert seen[0]["reasoning"] == {"effort": "none"}


def test_openrouter_retries_another_free_model_on_503(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    models: list[str] = []

    def fake_urlopen(request, timeout=None):
        model = _request_body(request)["model"]
        models.append(model)
        if model == "openrouter/free":
            raise urllib.error.HTTPError(
                llm.OPENROUTER_REST_URL, 503, "busy", {},
                io.BytesIO(b'{"error":"high demand"}'))
        return _Response({"choices": [{"message": {"content": "done"}}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    client = llm.make_client("openrouter")
    assert client.complete_text("hello") == "done"
    assert models[0] == "openrouter/free"
    assert models[1] == "nvidia/nemotron-3-ultra-550b-a55b:free"


def test_openrouter_reports_reasoning_budget_diagnostics(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_urlopen(request, timeout=None):
        return _Response({
            "model": "nvidia/nemotron-3.5-lightning:free",
            "choices": [{"finish_reason": "length",
                         "message": {"content": ""}}],
            "usage": {
                "completion_tokens": 302,
                "completion_tokens_details": {"reasoning_tokens": 301},
            },
        })

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    client = llm.make_client("openrouter")
    with pytest.raises(llm.LLMConfigError) as exc:
        client.complete_text("hello")
    message = str(exc.value)
    assert "finish_reason=length" in message
    assert "reasoning_tokens=301" in message
    assert "empty content" in message


def test_openrouter_surfaces_error_inside_200_response(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_urlopen(request, timeout=None):
        return _Response({"error": {"code": 429, "message": "rate limited"}})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    client = llm.OpenRouterClient(api_key="test-key", fallback_models=[])
    with pytest.raises(llm.LLMConfigError) as exc:
        client.complete_text("hello")
    assert "rate limited" in str(exc.value)


def test_fallback_chain_reports_provider_that_answered(monkeypatch):
    class GeminiDown:
        model = "gemini-3.6-flash"

        def complete_text(self, prompt):
            raise RuntimeError("Gemini API error 503")

    class OpenRouterUp:
        model = "openrouter/free"

        def complete_text(self, prompt):
            return "Written by the free fallback."

    def fake_make_client(provider=None):
        return GeminiDown() if provider == "gemini" else OpenRouterUp()

    monkeypatch.setattr(llm, "make_client", fake_make_client)

    result, client, used, errors = llm.complete_with_fallback("hello")
    assert result == "Written by the free fallback."
    assert isinstance(client, OpenRouterUp)
    assert used == "openrouter"
    assert errors and errors[0].startswith("gemini:")


def test_failed_provider_is_skipped_for_following_agent_calls(monkeypatch):
    calls: list[str] = []

    class GeminiDown:
        model = "gemini-3.6-flash"

        def complete_text(self, prompt):
            calls.append("gemini")
            raise RuntimeError("Gemini API error 503")

    class OpenRouterUp:
        model = "openrouter/free"

        def complete_text(self, prompt):
            calls.append("openrouter")
            return "ok"

    def fake_make_client(provider=None):
        return GeminiDown() if provider == "gemini" else OpenRouterUp()

    monkeypatch.setattr(llm, "make_client", fake_make_client)

    first = llm.complete_with_fallback("hello")
    second = llm.complete_with_fallback("hello")
    assert first[2] == "openrouter"
    assert second[2] == "openrouter"
    assert calls == ["gemini", "openrouter", "openrouter"]
    assert any(error.startswith("gemini: skipped") for error in second[3])


def test_clinical_mode_uses_openrouter_when_gemini_is_down(monkeypatch):
    class GeminiDown:
        model = "gemini-3.6-flash"

        def complete_json(self, prompt, response_schema=None):
            raise RuntimeError("Gemini API error 503")

    class OpenRouterUp:
        model = "openrouter/free"

        def complete_json(self, prompt, response_schema=None):
            return {
                "summary": "Your symptom pattern needs clinician review and is not a diagnosis.",
                "patterns_to_discuss": ["a sensory pattern to discuss with a clinician"],
                "trajectory": "Symptoms may fluctuate.",
                "precautions": ["Keep a symptom diary to share with your clinician."],
                "medication_topics": ["Ask your clinician about suitable pain relief."],
            }

    def fake_make_client(provider=None):
        return GeminiDown() if provider == "gemini" else OpenRouterUp()

    monkeypatch.setattr(llm, "make_client", fake_make_client)

    out = assess_longitudinal_clinical(
        ClinicalLongitudinalInput(age=42, sex="female", pain_scale=5),
        use_llm=True,
    )
    assert out.llm_used is True
    assert out.source == "openrouter"
    assert out.llm_model == "openrouter/free"
    assert any(error.startswith("gemini:") for error in out.errors)
    assert out.overall_risk is None
