from __future__ import annotations

import os
import subprocess
from pathlib import Path


class GitCommandError(RuntimeError):
    pass


class FileMissingAtCommitError(GitCommandError):
    """The path does not exist, or is not a file, at the commit."""

    status = 404


def run_git(args: list[str], cwd: Path, *, timeout: int = 60) -> str:
    repo = cwd.expanduser().resolve()
    if not repo.is_dir():
        raise GitCommandError(f"Repository directory does not exist: {repo}")
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        result = subprocess.run(
            # Print non-ASCII paths as they are instead of escaping them.
            ["git", "-c", "core.quotepath=false", *args],
            cwd=repo,
            env=env,
            check=False,
            encoding="utf-8",
            errors="replace",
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
    """Refuse uncommitted changes to tracked files.

    Untracked files are allowed: test runs often leave reports behind, and the
    fixer only ever edits and stages the exact tracked paths it was given.
    """
    status = run_git(
        ["status", "--porcelain", "--untracked-files=no"], repo_path
    )
    if status:
        raise GitCommandError(f"Refusing to run with a dirty working tree:\n{status}")


def has_commit(repo_path: Path, sha: str) -> bool:
    try:
        run_git(["cat-file", "-e", f"{sha}^{{commit}}"], repo_path)
    except GitCommandError:
        return False
    return True


def read_file_at(repo_path: Path, sha: str, path: str) -> str:
    """Return a text file exactly as it is at a commit."""
    result = subprocess.run(
        ["git", "cat-file", "blob", f"{sha}:{path}"],
        cwd=repo_path,
        check=False,
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise FileMissingAtCommitError(f"No file {path} at {sha}")
    return result.stdout.decode("utf-8")


def list_python_files_at(repo_path: Path, sha: str) -> list[str]:
    output = run_git(["ls-tree", "-r", "-z", "--name-only", sha], repo_path)
    return [
        path
        for path in output.split("\0")
        if path.endswith(".py") and not path.startswith(".")
    ]
