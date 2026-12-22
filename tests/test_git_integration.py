
from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.pr_agent import fixer
from src.pr_agent.schemas import FilePatch, FixResult, LineCommentItem
from src.pr_agent.git_ops import GitCommandError


BRANCH = "feat/test"


def git(args: list[str], cwd: Path) -> str:
    """Run a real Git command in a test repository."""

    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )

    return result.stdout.strip()


@pytest.fixture
def git_repositories(tmp_path, monkeypatch):
    """
    Create a real working repository and a local bare origin.

    No GitHub repository or network connection is involved.
    """

    repo_path = tmp_path / "working-repo"
    remote_path = tmp_path / "remote.git"

    repo_path.mkdir()

    # Create a bare repository to act as origin.
    git(["init", "--bare", str(remote_path)], tmp_path)

    # Create the working repository.
    git(["init"], repo_path)

    # Configure identity locally for test commits.
    git(["config", "user.name", "Integration Test"], repo_path)
    git(["config", "user.email", "integration@example.com"], repo_path)

    # Create the initial main branch commit.
    (repo_path / "README.md").write_text(
        "# Integration test repository\n",
        encoding="utf-8",
    )

    source_file = repo_path / "src" / "example.py"
    source_file.parent.mkdir()
    source_file.write_text(
        "def greet(name):\n"
        "    return name\n",
        encoding="utf-8",
    )

    git(["add", "."], repo_path)
    git(["commit", "-m", "Initial commit"], repo_path)
    git(["branch", "-M", "main"], repo_path)

    # Create the feature branch that represents the PR branch.
    git(["checkout", "-b", BRANCH], repo_path)

    # Configure the local bare repository as origin.
    git(["remote", "add", "origin", str(remote_path)], repo_path)

    # Publish the initial feature branch.
    git(["push", "-u", "origin", BRANCH], repo_path)

    reviewed_sha = git(["rev-parse", "HEAD"], repo_path)

    return {
        "repo_path": repo_path,
        "remote_path": remote_path,
        "source_file": source_file,
        "reviewed_sha": reviewed_sha,
    }


@pytest.fixture
def finding():
    return LineCommentItem(
        path="src/example.py",
        line=2,
        severity="MAJOR",
        body="Validate the input before returning it.",
    )


@pytest.fixture
def successful_plan():
    return FixResult(
        commit_message="Validate greeting input",
        reply_summary="Added input validation.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content=(
                    "def greet(name):\n"
                    "    if not name:\n"
                    "        raise ValueError('Name is required')\n"
                    "    return name\n"
                ),
            )
        ],
    )


def mock_external_services(monkeypatch, reviewed_sha):
    """
    Mock external services while leaving all Git operations real.
    """

    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")
    monkeypatch.setattr(fixer, "is_fork_pr", Mock(return_value=False))

    monkeypatch.setattr(
        fixer,
        "get_pr_head",
        Mock(return_value=(BRANCH, reviewed_sha)),
    )

    monkeypatch.setattr(
        fixer,
        "fetch_unresolved_threads",
        Mock(return_value=[]),
    )

    monkeypatch.setattr(
        fixer,
        "reply_to_thread",
        Mock(),
    )


def test_real_git_fix_commits_and_pushes_only_intended_file(
    git_repositories,
    finding,
    successful_plan,
    monkeypatch,
):
    """
    Exercise the complete fixer workflow using real Git operations.

    Verify:
    - The source file is modified.
    - A real commit is created.
    - Only the intended file is committed.
    - The commit is pushed to the local bare origin.
    - The working tree is clean afterwards.
    """

    repo_path = git_repositories["repo_path"]
    remote_path = git_repositories["remote_path"]
    source_file = git_repositories["source_file"]
    reviewed_sha = git_repositories["reviewed_sha"]

    original_readme = (repo_path / "README.md").read_text(
        encoding="utf-8"
    )

    mock_external_services(monkeypatch, reviewed_sha)

    # Mock the LLM-generated plan only.
    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=successful_plan),
    )

    result = fixer.run_fix_pass(
        repo_path=repo_path,
        repo_full_name="owner/repo",
        pr_number=1,
        findings=[finding],
        expected_branch=BRANCH,
        expected_head_sha=reviewed_sha,
        fixer_test_command=("python", "-c", "pass"),
    )

    # One file was changed.
    assert result == 1

    # The actual file content was updated.
    updated_content = source_file.read_text(encoding="utf-8")

    assert "if not name:" in updated_content
    assert "ValueError" in updated_content

    # An actual Git commit was created.
    local_head = git(["rev-parse", "HEAD"], repo_path)

    assert local_head != reviewed_sha

    commit_message = git(
        ["log", "-1", "--pretty=%s"],
        repo_path,
    )

    assert commit_message == "Validate greeting input"

    # Only the intended file is included in the new commit.
    committed_files = git(
        ["diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
        repo_path,
    ).splitlines()

    assert committed_files == ["src/example.py"]

    # The unrelated README was not modified.
    assert (repo_path / "README.md").read_text(
        encoding="utf-8"
    ) == original_readme

    # The real push updated the local bare origin.
    remote_head = git(
        ["--git-dir", str(remote_path), "rev-parse", f"refs/heads/{BRANCH}"],
        repo_path,
    )

    assert remote_head == local_head

    # The successful workflow leaves a clean working tree.
    assert git(["status", "--porcelain"], repo_path) == ""

    # GitHub's external API was mocked, not contacted.
    assert fixer.get_pr_head.call_count == 3


def test_real_git_fix_does_not_commit_or_push_without_approval(
    git_repositories,
    finding,
    successful_plan,
    monkeypatch,
):
    repo_path = git_repositories["repo_path"]
    remote_path = git_repositories["remote_path"]
    source_file = git_repositories["source_file"]
    reviewed_sha = git_repositories["reviewed_sha"]
    original_content = source_file.read_text(encoding="utf-8")

    mock_external_services(monkeypatch, reviewed_sha)
    monkeypatch.setattr("builtins.input", lambda _prompt: "NO")
    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=successful_plan),
    )

    result = fixer.run_fix_pass(
        repo_path=repo_path,
        repo_full_name="owner/repo",
        pr_number=1,
        findings=[finding],
        expected_branch=BRANCH,
        expected_head_sha=reviewed_sha,
        fixer_test_command=("python", "-c", "pass"),
    )

    assert result == 0
    assert source_file.read_text(encoding="utf-8") == original_content
    assert git(["rev-parse", "HEAD"], repo_path) == reviewed_sha
    assert git(["status", "--porcelain"], repo_path) == ""

    remote_head = git(
        ["--git-dir", str(remote_path), "rev-parse", f"refs/heads/{BRANCH}"],
        repo_path,
    )
    assert remote_head == reviewed_sha
    fixer.get_pr_head.assert_called_once()


def test_fix_pass_rejects_dirty_real_working_tree(
    git_repositories,
    finding,
    monkeypatch,
):
    repo_path = git_repositories["repo_path"]
    reviewed_sha = git_repositories["reviewed_sha"]

    # Introduce a real uncommitted change.
    readme = repo_path / "README.md"
    readme.write_text("Uncommitted change\n", encoding="utf-8")

    mock_external_services(monkeypatch, reviewed_sha)

    with pytest.raises(
        GitCommandError,
        match="dirty working tree",
    ):
        fixer.run_fix_pass(
            repo_path=repo_path,
            repo_full_name="owner/repo",
            pr_number=1,
            findings=[finding],
            expected_branch=BRANCH,
            expected_head_sha=reviewed_sha,
            fixer_test_command=("python", "-c", "pass"),
        )

    # No commit should have been created.
    assert git(["rev-parse", "HEAD"], repo_path) == reviewed_sha

    # The user's uncommitted change remains untouched.
    assert readme.read_text(encoding="utf-8") == "Uncommitted change\n"


def test_fix_pass_rejects_wrong_real_local_branch(
    git_repositories,
    finding,
    monkeypatch,
):
    repo_path = git_repositories["repo_path"]
    reviewed_sha = git_repositories["reviewed_sha"]

    # Move to a different feature branch.
    git(["checkout", "-b", "feat/other"], repo_path)

    mock_external_services(monkeypatch, reviewed_sha)

    with pytest.raises(
        RuntimeError,
        match="Local branch does not match",
    ):
        fixer.run_fix_pass(
            repo_path=repo_path,
            repo_full_name="owner/repo",
            pr_number=1,
            findings=[finding],
            expected_branch=BRANCH,
            expected_head_sha=reviewed_sha,
            fixer_test_command=("python", "-c", "pass"),
        )

    # No commit was created.
    assert git(["rev-parse", "HEAD"], repo_path) == reviewed_sha

    # No push was performed to the PR branch.
    remote_head = git(
        ["--git-dir", str(git_repositories["remote_path"]),
         "rev-parse", f"refs/heads/{BRANCH}"],
        repo_path,
    )

    assert remote_head == reviewed_sha


def test_fix_pass_rejects_wrong_real_local_commit_sha(
    git_repositories,
    finding,
    monkeypatch,
):
    repo_path = git_repositories["repo_path"]
    reviewed_sha = git_repositories["reviewed_sha"]

    mock_external_services(monkeypatch, reviewed_sha)

    with pytest.raises(
        RuntimeError,
        match="Local HEAD does not match",
    ):
        fixer.run_fix_pass(
            repo_path=repo_path,
            repo_full_name="owner/repo",
            pr_number=1,
            findings=[finding],
            expected_branch=BRANCH,
            expected_head_sha="incorrect-reviewed-sha",
            fixer_test_command=("python", "-c", "pass"),
        )

    # The real repository remains unchanged.
    assert git(["rev-parse", "HEAD"], repo_path) == reviewed_sha
    assert git(["status", "--porcelain"], repo_path) == ""

    # The GitHub head check is not reached.
    fixer.get_pr_head.assert_not_called()


def test_fix_pass_rejects_changed_remote_pr_head(
    git_repositories,
    finding,
    monkeypatch,
):
    repo_path = git_repositories["repo_path"]
    reviewed_sha = git_repositories["reviewed_sha"]

    # Simulate GitHub reporting a newer PR commit.
    monkeypatch.setattr(fixer, "is_fork_pr", Mock(return_value=False))
    monkeypatch.setattr(
        fixer,
        "get_pr_head",
        Mock(return_value=(BRANCH, "newer-remote-sha")),
    )

    with pytest.raises(
        RuntimeError,
        match="changed since review",
    ):
        fixer.run_fix_pass(
            repo_path=repo_path,
            repo_full_name="owner/repo",
            pr_number=1,
            findings=[finding],
            expected_branch=BRANCH,
            expected_head_sha=reviewed_sha,
            fixer_test_command=("python", "-c", "pass"),
        )

    # No files, commits or pushes should be changed.
    assert git(["rev-parse", "HEAD"], repo_path) == reviewed_sha
    assert git(["status", "--porcelain"], repo_path) == ""

    remote_head = git(
        ["--git-dir", str(git_repositories["remote_path"]),
         "rev-parse", f"refs/heads/{BRANCH}"],
        repo_path,
    )

    assert remote_head == reviewed_sha
