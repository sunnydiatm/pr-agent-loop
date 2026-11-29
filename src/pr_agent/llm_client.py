from __future__ import annotations

import json
import os
import re
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

from .config import Provider

T = TypeVar("T", bound=BaseModel)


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
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("LLM returned an empty response")
    try:
        payload = json.loads(_strip_code_fences(content))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM returned invalid JSON: {exc}") from exc
    return schema.model_validate(payload)
