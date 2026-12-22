from __future__ import annotations

import os
import json

from dataclasses import dataclass
from typing import Literal

Provider = Literal["openrouter", "groq", "ollama"]


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    return value

def _command_from_env(name: str) -> tuple[str, ...] | None:
    raw = os.getenv(name)

    if not raw:
        return None

    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be a valid JSON array") from exc

    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(
            f"{name} must be a non-empty JSON array of non-empty strings"
        )

    return tuple(value)

@dataclass(frozen=True)
class Settings:
    github_token: str
    openrouter_api_key: str
    openrouter_base_url: str
    groq_api_key: str
    groq_base_url: str
    ollama_base_url: str
    ollama_api_key: str
    reviewer_provider: Provider
    fixer_provider: Provider
    reviewer_model: str
    fixer_model: str
    max_rounds: int
    max_threads_per_pass: int
    fixer_test_command: tuple[str, ...] | None

    @classmethod
    def from_env(cls) -> "Settings":
        reviewer_provider = os.getenv("REVIEWER_PROVIDER", "openrouter").lower()
        fixer_provider = os.getenv("FIXER_PROVIDER", "ollama").lower()
        valid = {"openrouter", "groq", "ollama"}
        if reviewer_provider not in valid or fixer_provider not in valid:
            raise ValueError(
                "REVIEWER_PROVIDER and FIXER_PROVIDER must be openrouter, "
                "groq or ollama"
            )
        return cls(
            github_token=os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN", ""),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
            openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            ollama_api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            reviewer_provider=reviewer_provider,  # type: ignore[arg-type]
            fixer_provider=fixer_provider,  # type: ignore[arg-type]
            reviewer_model=os.getenv("REVIEWER_MODEL", "openai/gpt-4o-mini"),
            fixer_model=os.getenv("FIXER_MODEL", "qwen2.5-coder:7b"),
            max_rounds=_positive_int("MAX_ROUNDS", 3),
            max_threads_per_pass=_positive_int("MAX_THREADS_PER_PASS", 5),
            fixer_test_command=_command_from_env("FIXER_TEST_COMMAND"),
        )

    def validate_for_runtime(self) -> None:
        if not self.github_token:
            raise ValueError("Set GITHUB_TOKEN (or GH_TOKEN) in your environment")
        if self.reviewer_provider == "openrouter" and not self.openrouter_api_key:
            raise ValueError("Set OPENROUTER_API_KEY for the reviewer provider")
        if self.fixer_provider == "openrouter" and not self.openrouter_api_key:
            raise ValueError("Set OPENROUTER_API_KEY for the fixer provider")
        if self.reviewer_provider == "groq" and not self.groq_api_key:
            raise ValueError("Set GROQ_API_KEY for the reviewer provider")
        if self.fixer_provider == "groq" and not self.groq_api_key:
            raise ValueError("Set GROQ_API_KEY for the fixer provider")
