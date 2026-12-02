"""
llm.py
======

Thin, dependency-light client for the LLM backend used by every agent.

Supported backends (chosen via `config.LLM_PROVIDER`):

- "gemini": Google Gemini free API (REST over stdlib `urllib`).
            Set GEMINI_API_KEY. Best accuracy / reliability for agents.
- "openrouter": OpenRouter free-model router (OpenAI-compatible REST).
                Set OPENROUTER_API_KEY. Uses `openrouter/free`, which retries
                other free models when one is busy. Good fallback for Gemini.
- "ollama": Local Ollama server (JSON-over-HTTP, no API key).
            Requires a running `ollama serve` + a pulled model.

Use `complete_with_fallback()` for user-facing text: it tries Gemini, then
OpenRouter, then lets the caller fall back to deterministic text. A provider
that fails is skipped briefly so one outage cannot slow every agent in a
single request.

Both backends expose a uniform `LLMClient` interface:

    client.complete_json(prompt)      -> parsed Python dict/list
    client.complete_text(prompt)      -> raw text string

Every agent gets a fresh client so prompts/roles stay isolated and
reproducible (low temperature, deterministic tools).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import urllib.error

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_REST_URL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_APP_TITLE,
    OPENROUTER_APP_URL,
    OPENROUTER_DEADLINE,
    OPENROUTER_FALLBACK_MODELS,
    OPENROUTER_MAX_TOKENS,
    OPENROUTER_MODEL,
    OPENROUTER_REASONING_EFFORT,
    OPENROUTER_REST_URL,
    OPENROUTER_TIMEOUT,
)


class LLMConfigError(RuntimeError):
    """Raised when the configured LLM backend is not usable."""


# A single /api/analyze request runs several LLM agents. If one hosted
# provider is down, retrying it in every agent causes very long requests (and
# gateway timeouts). Remember failures briefly so the rest of that request
# uses the next provider instead.
PROVIDER_FAILURE_COOLDOWN = 60.0
_failed_until: dict[str, float] = {}


def reset_provider_failures() -> None:
    """Forget recent provider failures (used by tests and manual retries)."""
    _failed_until.clear()


def _provider_recently_failed(name: str) -> bool:
    return _failed_until.get(name, 0.0) > time.monotonic()


def _mark_provider_failed(name: str) -> None:
    _failed_until[name] = time.monotonic() + PROVIDER_FAILURE_COOLDOWN


def _mark_provider_ok(name: str) -> None:
    _failed_until.pop(name, None)


def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` fences and surrounding prose a model might add."""
    text = text.strip()
    # JSON object / array fences
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # If the model wrapped it in a code block with language, strip that too
    return text


def _extract_json(text: str):
    """Best-effort parse of JSON from an LLM completion."""
    text = _strip_markdown_fences(text)

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Pull the largest balanced {...} or [...] span
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            c = text[i]
            if c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"Could not parse JSON from model output:\n{text[:500]}")


class _BaseClient:
    temperature = LLM_TEMPERATURE

    def _chat(self, prompt: str, response_schema: str | None = None) -> str:
        raise NotImplementedError

    def complete_text(self, prompt: str) -> str:
        return self._chat(prompt).strip()

    def complete_json(self, prompt: str, response_schema: str | None = None):
        raw = self._chat(prompt, response_schema=response_schema)
        return _extract_json(raw)


class GeminiClient(_BaseClient):
    """Google Gemini free-tier REST client (stdlib only)."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        # Read from the live environment at call time so `$env:GEMINI_API_KEY`
        # (or a saved .env style export) works without editing config.py.
        live_key = os.environ.get("GEMINI_API_KEY", "")
        self.api_key = (api_key or live_key or GEMINI_API_KEY).strip()
        self.model = model or GEMINI_MODEL
        if not self.api_key:
            raise LLMConfigError(
                "GEMINI_API_KEY is not set. Get a free key from "
                "https://aistudio.google.com/apikey and set it in your "
                "environment or config.py."
            )

    def _chat(self, prompt: str, response_schema: str | None = None) -> str:
        url = (
            f"{GEMINI_REST_URL}{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        generation = {"temperature": self.temperature}
        if response_schema:
            generation["responseMimeType"] = "application/json"
            generation["responseSchema"] = response_schema

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": generation,
        }

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise LLMConfigError(
                f"Gemini API error {exc.code}: {body[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMConfigError(f"Network error calling Gemini: {exc}") from exc

        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMConfigError(
                f"Unexpected Gemini response: {json.dumps(data)[:500]}"
            ) from exc


class OllamaClient(_BaseClient):
    """Local Ollama server client (JSON over HTTP)."""

    def __init__(self, host: str | None = None, model: str | None = None):
        import urllib.parse

        self.host = (host or OLLAMA_HOST).rstrip("/")
        self.model = model or OLLAMA_MODEL
        self._quote = urllib.parse.quote

    def _chat(self, prompt: str, response_schema: str | None = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.host + "/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=LLM_TIMEOUT) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise LLMConfigError(
                f"Cannot reach Ollama at {self.host} ({exc}). Start it with "
                "`ollama serve` and pull a model, or switch LLM_PROVIDER."
            ) from exc
        return result.get("response", "")


class OpenRouterClient(_BaseClient):
    """OpenRouter client that defaults to free models only.

    ``openrouter/free`` is OpenRouter's free-model router: it picks an
    available free model and retries others when one is overloaded. A short
    list of known free slugs is kept as a second layer in case the router
    itself returns an unusable response.

    Free models often use reasoning tokens, which share the output token
    budget with the visible answer. Reasoning is disabled by default and the
    token budget stays generous, so a response does not end with empty content
    and ``finish_reason="length"``. A total deadline keeps one slow model from
    consuming the whole HTTP request.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 fallback_models: list[str] | None = None):
        live_key = os.environ.get("OPENROUTER_API_KEY", "")
        self.api_key = (api_key or live_key or OPENROUTER_API_KEY).strip()
        if not self.api_key:
            raise LLMConfigError(
                "OPENROUTER_API_KEY is not set. Create a free key at "
                "https://openrouter.ai/keys and set it on the host."
            )
        self.model = model or os.environ.get("OPENROUTER_MODEL", OPENROUTER_MODEL)
        self.timeout = OPENROUTER_TIMEOUT
        self.deadline = OPENROUTER_DEADLINE
        self.max_tokens = OPENROUTER_MAX_TOKENS
        self.reasoning_effort = OPENROUTER_REASONING_EFFORT
        fallbacks = (
            list(fallback_models)
            if fallback_models is not None
            else list(OPENROUTER_FALLBACK_MODELS)
        )
        self.models: list[str] = []
        for candidate in [self.model, *fallbacks]:
            if candidate and candidate not in self.models:
                self.models.append(candidate)

    def _chat(self, prompt: str, response_schema: str | None = None) -> str:
        payload: dict = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if response_schema:
            # OpenRouter accepts OpenAI-style JSON mode on chat completions.
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": OPENROUTER_APP_URL,
            "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
            "X-OpenRouter-Experimental-Metadata": "enabled",
        }
        errors: list[str] = []
        deadline = time.monotonic() + self.deadline
        for model in self.models:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                errors.append("deadline reached before trying the next model")
                break
            body = dict(payload, model=model)
            request = urllib.request.Request(
                OPENROUTER_REST_URL,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                timeout = max(1.0, min(self.timeout, remaining))
                with urllib.request.urlopen(request, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("response was not a JSON object")

                # A provider error can arrive in a 200 response body.
                choice = (data.get("choices") or [{}])[0]
                if not isinstance(choice, dict):
                    raise ValueError("unexpected choice shape")
                api_error = data.get("error") or choice.get("error")
                if api_error:
                    message = (
                        api_error.get("message")
                        if isinstance(api_error, dict) else str(api_error)
                    )
                    errors.append(f"{model}: {message or api_error}")
                    continue

                finish = choice.get("finish_reason")
                message = choice.get("message") or {}
                text = message.get("content") if isinstance(message, dict) else None
                if isinstance(text, list):
                    # A few providers return content as typed parts.
                    text = "".join(
                        part.get("text", "")
                        for part in text if isinstance(part, dict)
                    )
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                suffix = f", retry_after={retry_after}" if retry_after else ""
                errors.append(f"{model}: HTTP {exc.code}: {detail[:300]}{suffix}")
                # Auth/quota/budget errors will not be fixed by another model.
                if exc.code in (401, 402, 403):
                    break
                continue
            except (urllib.error.URLError, IndexError, TypeError, ValueError,
                    AttributeError) as exc:
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
                continue

            if not isinstance(text, str) or not text.strip():
                usage = data.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                errors.append(
                    f"{model}: empty content (finish_reason={finish}, "
                    f"completion_tokens={usage.get('completion_tokens')}, "
                    f"reasoning_tokens={details.get('reasoning_tokens')}, "
                    f"served_model={data.get('model')})"
                )
                continue

            # The router may answer with a different free model than requested.
            self.model = data.get("model") or model
            return text

        raise LLMConfigError(
            "OpenRouter free models unavailable: " + " | ".join(errors)
        )


def make_client(provider: str | None = None) -> _BaseClient:
    """Factory returning the configured LLM client for an agent."""
    provider = (provider or LLM_PROVIDER).strip().lower()
    if provider == "gemini":
        return GeminiClient()
    if provider == "openrouter":
        return OpenRouterClient()
    if provider == "ollama":
        return OllamaClient()
    raise LLMConfigError(f"Unknown LLM_PROVIDER: {provider!r}")


def _provider_order(provider: str | None = None) -> list[str]:
    """Requested provider first, then hosted fallbacks, de-duplicated."""
    requested = (provider or LLM_PROVIDER).strip().lower()
    order: list[str] = []
    for name in (requested, "gemini", "openrouter"):
        if name and name not in order:
            order.append(name)
    return order


def complete_with_fallback(
    prompt: str,
    response_schema: str | None = None,
    provider: str | None = None,
    as_json: bool = False,
    temperature: float | None = None,
) -> tuple[object | None, _BaseClient | None, str | None, list[str]]:
    """Try each provider in turn; never raise on individual provider failure.

    Returns ``(result, client, provider_name, errors)``. ``client`` is ``None``
    when every provider failed, so callers can degrade to deterministic text.
    A provider that fails is skipped briefly; this stops one outage from
    slowing every agent in a multi-agent request.
    """
    errors: list[str] = []
    for name in _provider_order(provider):
        if _provider_recently_failed(name):
            errors.append(f"{name}: skipped (recent provider failure)")
            continue
        try:
            client = make_client(name)
            if temperature is not None:
                client.temperature = temperature
            result = (
                client.complete_json(prompt, response_schema=response_schema)
                if as_json else client.complete_text(prompt)
            )
            _mark_provider_ok(name)
            return result, client, name, errors
        except Exception as exc:  # noqa: BLE001 - try the next provider
            _mark_provider_failed(name)
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return None, None, None, errors


if __name__ == "__main__":
    import sys

    try:
        client = make_client()
        answer = client.complete_json(
            'Return JSON: {"echo": "hello agentic pipeline"}'
        )
        print("Provider     :", LLM_PROVIDER)
        print("Model        :", getattr(client, "model", "?"))
        print("JSON response:", answer)
    except LLMConfigError as exc:
        print("Not configured:", exc)
        sys.exit(1)
