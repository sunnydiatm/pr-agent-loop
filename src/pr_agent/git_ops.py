from __future__ import annotations

import os
import subprocess
from pathlib import Path


class GitCommandError(RuntimeError):
    pass


def run_git(args: list[str], cwd: Path, *, timeout: int = 60) -> str:
    repo = cwd.expanduser().resolve()
    if not repo.is_dir():
        raise GitCommandError(f"Repository directory does not exist: {repo}")
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            env=env,
            check=False,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitCommandError(f"git {' '.join(args)} timed out after {timeout}s") from exc
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise GitCommandError(f"git {' '.join(args)} failed ({result.returncode}): {detail}")
    return result.stdout.strip()


def ensure_repository(repo_path: Path) -> Path:
    repo = repo_path.expanduser().resolve()
    run_git(["rev-parse", "--show-toplevel"], repo)
    return repo


def ensure_clean_worktree(repo_path: Path) -> None:
    status = run_git(["status", "--porcelain"], repo_path)
    if status:
        raise GitCommandError(f"Refusing to run with a dirty working tree:\n{status}")
