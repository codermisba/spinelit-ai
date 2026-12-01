"""
agents/agent_base.py
====================
Shared helpers for every LLM agent: a role prompt wrapper and a
tolerant JSON decoder using the LLMClient.
"""

from __future__ import annotations

import llm
from llm import _extract_json


class AgentError(RuntimeError):
    """Raised when an agent cannot complete its task."""


def _no_provider_message(errors: list[str]) -> str:
    return " | ".join(errors) or "No LLM provider available."


def run_json_agent(
    role_description: str,
    task: str,
    provider: str | None = None,
    temperature: float | None = None,
):
    """
    Run an LLM agent that must return JSON, with robust parsing.

    Returns the parsed Python object (dict/list) or raises AgentError.
    """
    prompt = (
        f"{role_description}\n\n"
        f"Return your answer as VALID JSON only (no markdown fences, no "
        f"extra prose).\n\nTASK:\n{task}"
    )
    generated, _client, _used, errors = llm.complete_with_fallback(
        prompt, provider=provider, as_json=False, temperature=temperature
    )
    if generated is None:
        raise AgentError(_no_provider_message(errors))
    try:
        return _extract_json(generated)
    except ValueError as exc:
        raise AgentError(str(exc)) from exc


def run_text_agent(
    role_description: str,
    task: str,
    provider: str | None = None,
    temperature: float | None = None,
) -> str:
    prompt = (
        f"{role_description}\n\nTASK:\n{task}"
    )
    generated, _client, _used, errors = llm.complete_with_fallback(
        prompt, provider=provider, as_json=False, temperature=temperature
    )
    if generated is None:
        raise AgentError(_no_provider_message(errors))
    return generated.strip() if isinstance(generated, str) else str(generated)
