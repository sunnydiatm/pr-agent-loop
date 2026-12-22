
import shutil
import subprocess

import pytest

from src.pr_agent.git_ops import (
    GitCommandError,
    ensure_clean_worktree,
    ensure_repository,
    run_git,
)


@pytest.fixture
def git_repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("Git is not installed")

    subprocess.run(
        ["git", "init", str(tmp_path)],
        check=True,
        capture_output=True,
    )

    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=tmp_path,
        check=True,
    )

    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=tmp_path,
        check=True,
    )

    return tmp_path


def test_ensure_repository_accepts_valid_repository(git_repo):
    result = ensure_repository(git_repo)

    assert result == git_repo.resolve()


def test_ensure_repository_rejects_non_repository(tmp_path):
    with pytest.raises(GitCommandError):
        ensure_repository(tmp_path)


def test_ensure_clean_worktree_accepts_clean_repository(git_repo):
    ensure_clean_worktree(git_repo)


def test_ensure_clean_worktree_rejects_modified_files(git_repo):
    file_path = git_repo / "example.txt"
    file_path.write_text("original", encoding="utf-8")
    run_git(["add", "."], git_repo)
    run_git(["commit", "-m", "initial"], git_repo)
    file_path.write_text("changed", encoding="utf-8")

    with pytest.raises(
        GitCommandError,
        match="dirty working tree",
    ):
        ensure_clean_worktree(git_repo)


def test_run_git_returns_command_output(git_repo):
    result = run_git(
        ["branch", "--show-current"],
        git_repo,
    )

    # The branch name depends on the local Git configuration.
    assert isinstance(result, str)


def test_run_git_rejects_missing_directory(tmp_path):
    missing = tmp_path / "does-not-exist"

    with pytest.raises(GitCommandError):
        run_git(["status"], missing)
