from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeVar

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    OpenAI,
)
from pydantic import BaseModel

from .config import Provider

T = TypeVar("T", bound=BaseModel)


class LLMServiceError(Exception):
    """The LLM provider could not answer, explained for the user.

    Deliberately not a RuntimeError: those mean an unusable reply, which is
    worth asking for again. Repeating the request will not fix these.
    """


def _explain_api_error(exc: APIError, provider: Provider, model: str) -> str:
    """Say what went wrong with a provider and what to do about it."""
    name = "OpenRouter" if provider == "openrouter" else "Ollama"
    status = getattr(exc, "status_code", None)

    if isinstance(exc, APITimeoutError):
        return (
            f"{name} took too long to answer with {model}. Try again, use a "
            "faster model, or lower REVIEW_BATCH_CHARS."
        )
    if isinstance(exc, APIConnectionError):
        if provider == "ollama":
            return (
                "Could not connect to Ollama. Start the Ollama app or run "
                "`ollama serve`, and check OLLAMA_BASE_URL."
            )
        return (
            "Could not connect to OpenRouter. Check your internet connection "
            "and OPENROUTER_BASE_URL."
        )
    if status == 401:
        return f"{name} rejected the API key. Check {provider.upper()}_API_KEY."
    if status == 402:
        return (
            f"{name} needs more credits to use {model}. Add credits or choose "
            "another model."
        )
    if status == 404:
        if provider == "ollama":
            return (
                f"Ollama does not have the model {model}. Run "
                f"`ollama pull {model}`, or choose one from `ollama list`."
            )
        return (
            f"OpenRouter could not find the model {model}. Check the name, or "
            f"choose another model. Details: {exc.message}"
        )
    if status == 429:
        return (
            f"{name}'s rate limit was reached for {model}. Wait for it to "
            "reset, choose another model, or switch the provider to ollama. "
            f"Details: {exc.message}"
        )
    return f"{name} could not complete the request. Details: {exc.message}"


@contextmanager
def readable_llm_errors() -> Iterator[None]:
    """End a command with a short message instead of a traceback."""
    try:
        yield
    except LLMServiceError as exc:
        notes = getattr(exc, "__notes__", [])
        raise SystemExit("\n".join(["", f"Error: {exc}", *notes])) from None


def _client_for(provider: Provider) -> OpenAI:
    if provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter")
        return OpenAI(
            api_key=key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            timeout=120,
            max_retries=2,
        )
    if provider == "ollama":
        return OpenAI(
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            timeout=180,
            max_retries=1,
        )
    raise ValueError(f"Unsupported provider: {provider}")


def _strip_code_fences(value: str) -> str:
    value = value.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else value


def generate_structured(
    *,
    provider: Provider,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
) -> T:
    client = _client_for(provider)
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except APIError as exc:
        raise LLMServiceError(_explain_api_error(exc, provider, model)) from exc
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("LLM returned an empty response")
    try:
        payload = json.loads(_strip_code_fences(content))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM returned invalid JSON: {exc}") from exc
    return schema.model_validate(payload)
