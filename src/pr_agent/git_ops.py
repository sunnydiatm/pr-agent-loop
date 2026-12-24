from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from .repository_context import is_source_file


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


def ensure_on_pr_commit(repo_path: Path, branch: str, sha: str) -> None:
    """Refuse a clone that is not ready to fix the PR, saying how to fix it."""
    repo = ensure_repository(repo_path)
    # First, because uncommitted changes can also stop a branch switch.
    ensure_clean_worktree(repo)

    def steps(*commands: str) -> str:
        prefix = f"git -C {shlex.quote(str(repo))}"
        lines = [f"  {prefix} {command}" for command in commands]
        return "\n".join(["Nothing was reviewed or posted. Run:", *lines])

    current = run_git(["branch", "--show-current"], repo)
    if current != branch:
        where = f"on branch {current!r}" if current else "not on a branch"
        raise RuntimeError(
            f"{repo} is {where}, but the PR's branch is {branch!r}. "
            + steps("fetch origin", f"switch {shlex.quote(branch)}")
        )

    local_sha = run_git(["rev-parse", "HEAD"], repo)
    if local_sha == sha:
        return

    try:
        run_git(["merge-base", "--is-ancestor", sha, local_sha], repo)
    except GitCommandError:
        raise RuntimeError(
            f"{repo} does not have the PR's latest commit ({sha[:7]}). "
            + steps("pull --ff-only")
        ) from None
    raise RuntimeError(
        f"{repo} has commits that are not on the PR yet. "
        + steps(f"push origin {shlex.quote(branch)}")
    )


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


def list_source_files_at(repo_path: Path, sha: str) -> list[str]:
    output = run_git(["ls-tree", "-r", "-z", "--name-only", sha], repo_path)
    return [
        path
        for path in output.split("\0")
        if is_source_file(path)
    ]
