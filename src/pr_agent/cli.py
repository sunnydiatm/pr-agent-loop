"""Shared behaviour of the command-line entry points."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager

import requests
from github import GithubException

from .llm_client import LLMServiceError


def repository_name(value: str) -> str:
    """Validate a repository argument."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not in the form owner/repository"
        )
    return value


def _explain(exc: Exception) -> str:
    if isinstance(exc, GithubException):
        if exc.status == 401:
            return "GitHub rejected the token. Check GITHUB_TOKEN."
        if exc.status == 404:
            return (
                "GitHub could not find that repository or pull request. Check "
                "--repo and --pr, and that GITHUB_TOKEN can access it."
            )
        detail = exc.data.get("message") if isinstance(exc.data, dict) else None
        if exc.status in {403, 429}:
            return (
                "GitHub refused the request. The token may lack a permission, "
                f"or its rate limit was reached. Details: {detail or exc}"
            )
        return f"GitHub could not complete the request. Details: {detail or exc}"
    if isinstance(exc, requests.RequestException):
        return f"Could not reach GitHub. Details: {exc}"
    return str(exc)


@contextmanager
def readable_errors() -> Iterator[None]:
    """End a command with a short message instead of a traceback.

    Set PR_AGENT_DEBUG=1 to see the traceback. Other exception types are
    unexpected, so they are never hidden.
    """
    try:
        yield
    except (
        LLMServiceError,
        GithubException,
        requests.RequestException,
        RuntimeError,
        ValueError,
    ) as exc:
        if os.getenv("PR_AGENT_DEBUG", "").strip().lower() in {"1", "true", "yes"}:
            raise
        notes = getattr(exc, "__notes__", [])
        raise SystemExit(
            "\n".join(["", f"Error: {_explain(exc)}", *notes])
        ) from None
