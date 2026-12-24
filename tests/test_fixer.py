import ast
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.pr_agent import fixer
from src.pr_agent.fixer import _restore_atomically, _write_atomically
from src.pr_agent.schemas import FilePatch, FixResult, LineCommentItem

REVIEWED_BRANCH = "feat/test"
REVIEWED_SHA = "reviewed-sha"
REAL_RUN_FIXER_TESTS = fixer._run_fixer_tests

@pytest.fixture(autouse=True)
def mock_github_pr_head(monkeypatch):
    """Keep fixer tests independent of the real GitHub API."""
    monkeypatch.setattr(
        fixer,
        "get_pr_head",
        Mock(return_value=(REVIEWED_BRANCH, REVIEWED_SHA)),
    )
    monkeypatch.setattr(fixer, "is_fork_pr", Mock(return_value=False))
    # Never execute a real test suite from unit tests.
    monkeypatch.setattr(fixer, "_run_fixer_tests", Mock())
    # Existing positive-path tests explicitly simulate an approved change.
    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")


@pytest.fixture
def finding():
    return LineCommentItem(
        path="src/example.py",
        line=2,
        severity="MAJOR",
        body="Validate the input before using it.",
    )

@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("YES", True),
        ("  YES  ", True),
        ("yes", False),
        ("Yes", False),
        ("Y", False),
        ("NO", False),
        ("", False),
    ],
)
def test_request_commit_approval_requires_exact_yes(
    tmp_path,
    monkeypatch,
    response,
    expected,
):
    monkeypatch.setattr(
        "builtins.input",
        lambda _prompt: response,
    )

    monkeypatch.setattr(
        fixer,
        "run_git",
        lambda *args, **kwargs: "sample diff",
    )

    assert fixer._request_commit_approval(
        tmp_path,
        [("src/example.py", tmp_path / "src" / "example.py")],
    ) is expected


def test_request_commit_approval_rejects_eof(
    tmp_path,
    monkeypatch,
):
    def raise_eof(_prompt):
        raise EOFError

    monkeypatch.setattr(
        "builtins.input",
        raise_eof,
    )

    monkeypatch.setattr(
        fixer,
        "run_git",
        lambda *args, **kwargs: "sample diff",
    )

    assert fixer._request_commit_approval(
        tmp_path,
        [("src/example.py", tmp_path / "src" / "example.py")],
    ) is False

def test_safe_target_accepts_allowed_repository_file(tmp_path):
    file_path = tmp_path / "src" / "example.py"
    file_path.parent.mkdir()
    file_path.write_text("print('hello')", encoding="utf-8")

    target = fixer._safe_target(
        tmp_path,
        "src/example.py",
        {"src/example.py"},
    )

    assert target == file_path.resolve()


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "src/../../outside.py",
        "/etc/passwd",
    ],
)
def test_safe_target_rejects_traversal_paths(tmp_path, path):
    with pytest.raises(ValueError):
        fixer._safe_target(tmp_path, path, {path})


def test_safe_target_rejects_path_not_in_allowed_set(tmp_path):
    with pytest.raises(ValueError, match="not referenced"):
        fixer._safe_target(
            tmp_path,
            "src/other.py",
            {"src/example.py"},
        )


def test_safe_target_rejects_symlink(tmp_path):
    real_file = tmp_path / "real.py"
    real_file.write_text("print('hello')", encoding="utf-8")

    link = tmp_path / "linked.py"
    link.symlink_to(real_file)

    with pytest.raises(ValueError, match="symlink"):
        fixer._safe_target(
            tmp_path,
            "linked.py",
            {"linked.py"},
        )


def test_python_validation_accepts_valid_python(tmp_path):
    target = tmp_path / "example.py"

    patch = FilePatch(
        path="example.py",
        new_content="def greet():\n    return 'hello'\n",
    )

    errors = fixer._python_validation_errors(
        [patch],
        {"example.py": target},
    )

    assert errors == []


def test_python_validation_rejects_invalid_python(tmp_path):
    target = tmp_path / "example.py"

    patch = FilePatch(
        path="example.py",
        new_content="def greet(\n    return 'hello'\n",
    )

    errors = fixer._python_validation_errors(
        [patch],
        {"example.py": target},
    )

    assert len(errors) == 1
    assert "example.py" in errors[0]


def test_python_validation_skips_non_python_files(tmp_path):
    target = tmp_path / "README.md"

    patch = FilePatch(
        path="README.md",
        new_content="This is not Python syntax: def (",
    )

    errors = fixer._python_validation_errors(
        [patch],
        {"README.md": target},
    )

    assert errors == []


def test_find_matching_threads_matches_latest_finding(finding):
    threads = [
        {
            "id": "thread-123",
            "path": "src/example.py",
            "line": 3,
            "comments": {
                "nodes": [
                    {
                        "body": (
                            "**[MAJOR]** "
                            "Validate the input before using it."
                        )
                    }
                ]
            },
        },
        {
            "id": "old-thread",
            "path": "src/old.py",
            "line": 10,
            "comments": {
                "nodes": [
                    {"body": "An unrelated historical comment."}
                ]
            },
        },
    ]

    matching_finding = finding.model_copy(update={"line": 3})
    matches = fixer._find_matching_threads([matching_finding], threads)

    assert len(matches) == 1
    assert matches[0]["id"] == "thread-123"


def test_find_matching_threads_ignores_historical_threads(finding):
    historical_threads = [
        {
            "id": "old-thread",
            "path": "src/old.py",
            "line": 10,
            "comments": {
                "nodes": [
                    {"body": "Fix this old issue."}
                ]
            },
        }
    ]

    matches = fixer._find_matching_threads(
        [finding],
        historical_threads,
    )

    assert matches == []


def test_run_fix_pass_returns_zero_when_no_findings(monkeypatch):
    repository_mock = Mock()

    monkeypatch.setattr(
        fixer,
        "ensure_repository",
        repository_mock,
    )

    result = fixer.run_fix_pass(
        repo_path=Path("/tmp/fake-repo"),
        repo_full_name="owner/repo",
        pr_number=1,
        fixer_test_command=("python", "-m", "pytest", "-q"),
        expected_branch=REVIEWED_BRANCH,
        expected_head_sha=REVIEWED_SHA,
        findings=[],
    )

    assert result == 0
    repository_mock.assert_not_called()


def test_run_fix_pass_rejects_missing_test_command(
    tmp_path,
    monkeypatch,
    finding,
):
    repository_mock = Mock()
    monkeypatch.setattr(fixer, "ensure_repository", repository_mock)

    with pytest.raises(ValueError, match="FIXER_TEST_COMMAND must be configured"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=None,
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    repository_mock.assert_not_called()


def test_run_fix_pass_rejects_negative_thread_limit(finding):
    with pytest.raises(
        ValueError,
        match="max_threads_per_pass cannot be negative",
    ):
        fixer.run_fix_pass(
            repo_path=Path("/tmp/fake-repo"),
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            max_threads_per_pass=-1,
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )


def test_run_fix_pass_rejects_invalid_repository_name(finding):
    with pytest.raises(
        ValueError,
        match="owner/repository",
    ):
        fixer.run_fix_pass(
            repo_path=Path("/tmp/fake-repo"),
            repo_full_name="invalid-repository-name",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )


def test_fix_pass_uses_latest_findings_and_pushes_changes(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()
    source_file.write_text(
        "def greet(name):\n    return name\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Validate greeting input",
        reply_summary="Added input validation.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content=(
                    "def greet(name):\n"
                    "    if not name:\n"
                    "        return 'there'\n"
                    "    return name\n"
                ),
            )
        ],
    )

    generate_mock = Mock(return_value=plan)
    monkeypatch.setattr(fixer, "generate_structured", generate_mock)

    events = []

    def fake_run_git(args, cwd, **kwargs):
        events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        if args == ["diff", "--cached", "--name-only"]:
            return "src/example.py"

        if args == ["rev-parse", "--short", "HEAD"]:
            return "abc123"

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    fetch_mock = Mock(return_value=[])
    monkeypatch.setattr(
        fixer,
        "fetch_unresolved_threads",
        fetch_mock,
    )

    reply_mock = Mock()
    monkeypatch.setattr(fixer, "reply_to_thread", reply_mock)

    result = fixer.run_fix_pass(
        repo_path=tmp_path,
        repo_full_name="owner/repo",
        pr_number=1,
        fixer_test_command=("python", "-m", "pytest", "-q"),
        expected_branch=REVIEWED_BRANCH,
        expected_head_sha=REVIEWED_SHA,
        findings=[finding],
    )

    assert result == 1
    assert "if not name:" in source_file.read_text(encoding="utf-8")

    prompt = generate_mock.call_args.kwargs["user_prompt"]
    assert "Validate the input before using it." in prompt
    assert "LATEST REVIEW FINDINGS" in prompt

    push_index = events.index(("push", "origin", REVIEWED_BRANCH))
    assert push_index < len(events)

    fetch_mock.assert_called_once_with("owner", "repo", 1)
    reply_mock.assert_not_called()

    # The PR head is checked before modification, before commit,
    # and again immediately before push.
    assert fixer.get_pr_head.call_count == 3


def test_fix_pass_replies_only_to_matching_latest_review_thread(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()
    source_file.write_text(
        "def greet(name):\n    return name\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Validate greeting input",
        reply_summary="Added input validation.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content=(
                    "def greet(name):\n"
                    "    if not name:\n"
                    "        return 'there'\n"
                    "    return name\n"
                ),
            )
        ],
    )

    generate_mock = Mock(return_value=plan)
    monkeypatch.setattr(fixer, "generate_structured", generate_mock)

    events = []

    def fake_run_git(args, cwd, **kwargs):
        events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        if args == ["diff", "--cached", "--name-only"]:
            return "src/example.py"

        if args == ["rev-parse", "--short", "HEAD"]:
            return "abc123"

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    matching_thread = {
        "id": "thread-123",
        "path": finding.path,
        "line": finding.line,
        "comments": {
            "nodes": [
                {
                    "body": (
                        f"**[{finding.severity}]** "
                        f"{finding.body}"
                    )
                }
            ]
        },
    }

    historical_thread = {
        "id": "old-thread",
        "path": "src/old.py",
        "line": 10,
        "comments": {
            "nodes": [
                {
                    "body": "An unrelated historical comment."
                }
            ]
        },
    }

    def fake_fetch_threads(owner, repo, pr_number):
        events.append(("fetch_threads",))
        return [matching_thread, historical_thread]

    fetch_mock = Mock(side_effect=fake_fetch_threads)
    monkeypatch.setattr(
        fixer,
        "fetch_unresolved_threads",
        fetch_mock,
    )

    def fake_reply(thread_id, body):
        events.append(("reply_thread", thread_id))

    reply_mock = Mock(side_effect=fake_reply)
    monkeypatch.setattr(fixer, "reply_to_thread", reply_mock)

    result = fixer.run_fix_pass(
        repo_path=tmp_path,
        repo_full_name="owner/repo",
        pr_number=1,
        fixer_test_command=("python", "-m", "pytest", "-q"),
        expected_branch=REVIEWED_BRANCH,
        expected_head_sha=REVIEWED_SHA,
        findings=[finding],
    )

    assert result == 1

    assert "if not name:" in source_file.read_text(encoding="utf-8")

    fetch_mock.assert_called_once_with("owner", "repo", 1)

    reply_mock.assert_called_once_with(
        "thread-123",
        "Added input validation. "
        "(pushed in commit `abc123`). Please re-check.",
    )

    # Threads are matched while they are still current, before the push makes
    # them outdated. Replies wait until the fix has been pushed.
    push_index = events.index(("push", "origin", REVIEWED_BRANCH))
    fetch_index = events.index(("fetch_threads",))
    reply_index = events.index(("reply_thread", "thread-123"))

    assert fetch_index < push_index < reply_index



def test_generate_valid_plan_retries_after_invalid_python(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "example.py"

    invalid_plan = FixResult(
        commit_message="Fix syntax",
        reply_summary="Corrected syntax.",
        file_patches=[
            FilePatch(
                path="example.py",
                new_content="def greet(\n",
            )
        ],
    )

    valid_plan = FixResult(
        commit_message="Fix syntax",
        reply_summary="Corrected syntax.",
        file_patches=[
            FilePatch(
                path="example.py",
                new_content="def greet():\n    return 'hello'\n",
            )
        ],
    )

    generate_mock = Mock(side_effect=[invalid_plan, valid_plan])
    monkeypatch.setattr(fixer, "generate_structured", generate_mock)

    result = fixer._generate_valid_plan(
        provider="ollama",
        model="test-model",
        prompt="Fix the syntax.",
        targets={"example.py": target},
    )

    assert result == valid_plan
    assert generate_mock.call_count == 2

    second_prompt = generate_mock.call_args_list[1].kwargs["user_prompt"]
    assert "PREVIOUS GENERATION FAILED VALIDATION" in second_prompt


def test_generate_valid_plan_returns_none_after_all_retries_fail(
    tmp_path,
    monkeypatch,
):
    invalid_plan = FixResult(
        commit_message="Fix syntax",
        reply_summary="Attempted syntax correction.",
        file_patches=[
            FilePatch(
                path="example.py",
                new_content="def greet(\n",
            )
        ],
    )

    generate_mock = Mock(return_value=invalid_plan)
    monkeypatch.setattr(fixer, "generate_structured", generate_mock)

    result = fixer._generate_valid_plan(
        provider="ollama",
        model="test-model",
        prompt="Fix the syntax.",
        targets={"example.py": tmp_path / "example.py"},
    )

    assert result is None
    assert generate_mock.call_count == fixer.MAX_VALIDATION_ATTEMPTS


def test_generate_valid_plan_rejects_unexpected_file(
    tmp_path,
    monkeypatch,
):
    plan = FixResult(
        commit_message="Modify another file",
        reply_summary="Updated another file.",
        file_patches=[
            FilePatch(
                path="other.py",
                new_content="print('hello')",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "generate_structured",
        Mock(return_value=plan),
    )

    result = fixer._generate_valid_plan(
        provider="ollama",
        model="test-model",
        prompt="Fix the issue.",
        targets={"example.py": tmp_path / "example.py"},
    )

    assert result is None
    assert fixer.generate_structured.call_count == 3


def test_fix_pass_restores_original_file_when_write_fails(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=plan),
    )

    def write_then_fail(target, content):
        target.write_text(content, encoding="utf-8")
        raise OSError("Simulated write failure")

    monkeypatch.setattr(fixer, "_write_atomically", write_then_fail)

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    with pytest.raises(OSError, match="Simulated write failure"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    assert source_file.read_text(encoding="utf-8") == original_content
    assert ("reset",) in git_events


def test_fix_pass_restores_original_file_when_commit_fails(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=plan),
    )

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        if args == ["diff", "--cached", "--name-only"]:
            return "src/example.py"

        if args == ["commit", "-m", "Update greeting"]:
            raise RuntimeError("Simulated commit failure")

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    with pytest.raises(RuntimeError, match="Simulated commit failure"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    assert source_file.read_text(encoding="utf-8") == original_content
    assert ("reset",) in git_events


def test_fix_pass_preserves_local_commit_when_push_fails(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=plan),
    )

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        if args == ["diff", "--cached", "--name-only"]:
            return "src/example.py"

        if args == ["push", "origin", REVIEWED_BRANCH]:
            raise RuntimeError("Simulated push failure")

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    with pytest.raises(RuntimeError, match="Simulated push failure"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    # A successful commit must not be rolled back because the push failed.
    assert source_file.read_text(encoding="utf-8") != original_content
    assert ("commit", "-m", "Update greeting") in git_events
    assert ("push", "origin", REVIEWED_BRANCH) in git_events
    assert ("reset",) not in git_events


def test_fix_pass_rejects_remote_sha_change_before_commit(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=plan),
    )

    # Initial check succeeds. The pre-commit check sees a newer remote SHA.
    remote_head_mock = Mock(
        side_effect=[
            (REVIEWED_BRANCH, REVIEWED_SHA),
            (REVIEWED_BRANCH, "newer-remote-sha"),
        ]
    )
    monkeypatch.setattr(fixer, "get_pr_head", remote_head_mock)

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        if args == ["diff", "--cached", "--name-only"]:
            return "src/example.py"

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    with pytest.raises(RuntimeError, match="changed since review"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    # The uncommitted file change is rolled back.
    assert source_file.read_text(encoding="utf-8") == original_content

    # Commit and push must not happen.
    assert not any(event[0] == "commit" for event in git_events)
    assert not any(event[0] == "push" for event in git_events)
    assert ("reset",) in git_events
    assert remote_head_mock.call_count == 2


def test_fix_pass_preserves_commit_if_remote_sha_changes_before_push(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        Mock(return_value=plan),
    )

    # Initial and pre-commit checks succeed. The pre-push check fails.
    remote_head_mock = Mock(
        side_effect=[
            (REVIEWED_BRANCH, REVIEWED_SHA),
            (REVIEWED_BRANCH, REVIEWED_SHA),
            (REVIEWED_BRANCH, "newer-remote-sha"),
        ]
    )
    monkeypatch.setattr(fixer, "get_pr_head", remote_head_mock)

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["branch", "--show-current"]:
            return REVIEWED_BRANCH

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        if args == ["diff", "--cached", "--name-only"]:
            return "src/example.py"

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    with pytest.raises(RuntimeError, match="changed since review"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    # Commit has already succeeded, so the local changes are retained.
    assert source_file.read_text(encoding="utf-8") != original_content

    assert ("commit", "-m", "Update greeting") in git_events
    assert not any(event[0] == "push" for event in git_events)
    assert ("reset",) not in git_events
    assert remote_head_mock.call_count == 3


def test_write_atomically_preserves_file_permissions(tmp_path):
    target = tmp_path / "example.py"
    target.write_text("print('old')\n")
    target.chmod(0o755)

    _write_atomically(target, "print('new')")

    assert target.read_text() == "print('new')"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755


def test_restore_atomically_preserves_file_permissions(tmp_path):
    target = tmp_path / "example.py"
    target.write_text("print('changed')\n")
    target.chmod(0o755)

    _restore_atomically(target, b"print('original')\n")

    assert target.read_bytes() == b"print('original')\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755


def test_fix_pass_rejects_file_changed_during_llm_generation(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "hello.py"
    target.write_text("print('original')\n")

    finding = LineCommentItem(
        path="hello.py",
        line=1,
        severity="MAJOR",
        body="Improve this code",
    )

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )
    monkeypatch.setattr(
        fixer,
        "_safe_branch",
        lambda *args: "feature/test",
    )
    monkeypatch.setattr(
        fixer,
        "get_pr_head",
        Mock(return_value=("feature/test", REVIEWED_SHA)),
    )

    def fake_run_git(args, cwd, **kwargs):
        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA
        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    def generate_plan(*args, **kwargs):
        target.write_text("print('concurrent change')\n")

        return FixResult(
            commit_message="Improve greeting",
            reply_summary="Updated greeting",
            file_patches=[
                FilePatch(
                    path="hello.py",
                    new_content="print('fixed')",
                )
            ],
        )

    monkeypatch.setattr(fixer, "_generate_valid_plan", generate_plan)

    with pytest.raises(RuntimeError, match="changed while the fixer"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch="feature/test",
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    # The concurrent change must remain untouched.
    assert target.read_text() == "print('concurrent change')\n"


def test_rollback_attempts_all_restorations_and_git_reset(
    tmp_path,
    monkeypatch,
):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"

    first.write_text("changed")
    second.write_text("changed")

    originals = {
        first: b"original first",
        second: b"original second",
    }

    changed = [
        ("first.py", first),
        ("second.py", second),
    ]

    restored = []
    git_calls = []

    def restore(target, original):
        restored.append(target)

        if target == second:
            raise OSError("Simulated restore failure")

    def fake_run_git(args, cwd):
        git_calls.append(args)
        return ""

    monkeypatch.setattr(fixer, "_restore_atomically", restore)
    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    errors = fixer._rollback_changes(changed, originals, tmp_path)

    assert restored == [second, first]
    assert git_calls == [["reset"]]
    assert len(errors) == 1
    assert "second.py" in errors[0]


def test_rollback_reports_git_reset_failure(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "example.py"
    target.write_text("changed")

    changed = [("example.py", target)]
    originals = {target: b"original"}

    monkeypatch.setattr(
        fixer,
        "_restore_atomically",
        lambda target, original: None,
    )

    def failing_git(*args, **kwargs):
        raise RuntimeError("Git reset failed")

    monkeypatch.setattr(fixer, "run_git", failing_git)

    errors = fixer._rollback_changes(changed, originals, tmp_path)

    assert len(errors) == 1
    assert "Could not reset Git staging" in errors[0]


def test_fix_pass_skips_unchanged_patch(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content)

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )
    monkeypatch.setattr(
        fixer,
        "_safe_branch",
        lambda *args: REVIEWED_BRANCH,
    )

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="No changes required.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content=original_content,
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        lambda *args: plan,
    )

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    result = fixer.run_fix_pass(
        repo_path=tmp_path,
        repo_full_name="owner/repo",
        pr_number=1,
        fixer_test_command=("python", "-m", "pytest", "-q"),
        expected_branch=REVIEWED_BRANCH,
        expected_head_sha=REVIEWED_SHA,
        findings=[finding],
    )

    assert result == 0
    assert source_file.read_text() == original_content


def test_fix_pass_skips_all_unchanged_patches(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()

    original_content = "print('hello')\n"
    source_file.write_text(original_content)

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(
        fixer,
        "ensure_clean_worktree",
        lambda path: None,
    )
    monkeypatch.setattr(
        fixer,
        "_safe_branch",
        lambda *args: REVIEWED_BRANCH,
    )

    plan = FixResult(
        commit_message="No changes",
        reply_summary="No changes needed.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="print('hello')",
            )
        ],
    )

    monkeypatch.setattr(
        fixer,
        "_generate_valid_plan",
        lambda *args: plan,
    )

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))

        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA

        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    result = fixer.run_fix_pass(
        repo_path=tmp_path,
        repo_full_name="owner/repo",
        pr_number=1,
        fixer_test_command=("python", "-m", "pytest", "-q"),
        expected_branch=REVIEWED_BRANCH,
        expected_head_sha=REVIEWED_SHA,
        findings=[finding],
    )

    assert result == 0
    assert source_file.read_text() == original_content


@pytest.mark.parametrize(
    "raw_path",
    [
        "",
        ".",
        "./src/example.py",
        "src/./example.py",
        "src//example.py",
        "src\\example.py",
    ],
)
def test_safe_target_rejects_noncanonical_paths(tmp_path, raw_path):
    with pytest.raises(ValueError):
        fixer._safe_target(
            tmp_path,
            raw_path,
            {"src/example.py"},
        )


def test_run_fixer_tests_executes_configured_command(tmp_path, monkeypatch):
    command = ("python", "-m", "pytest", "-q")
    completed = Mock(returncode=0, stdout="3 passed", stderr="")
    run_mock = Mock(return_value=completed)
    monkeypatch.setattr(fixer.subprocess, "run", run_mock)
    monkeypatch.setattr(fixer, "_run_fixer_tests", REAL_RUN_FIXER_TESTS)

    fixer._run_fixer_tests(command, tmp_path)

    run_mock.assert_called_once_with(
        command,
        cwd=tmp_path,
        env=fixer._test_environment(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_run_fixer_tests_rejects_nonzero_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fixer.subprocess,
        "run",
        Mock(return_value=Mock(returncode=1, stdout="failed", stderr="")),
    )
    monkeypatch.setattr(fixer, "_run_fixer_tests", REAL_RUN_FIXER_TESTS)

    with pytest.raises(RuntimeError, match="tests failed with exit code 1"):
        fixer._run_fixer_tests(("python", "-m", "pytest"), tmp_path)


def test_run_fixer_tests_rejects_timeout(tmp_path, monkeypatch):
    command = ("python", "-m", "pytest")
    monkeypatch.setattr(
        fixer.subprocess,
        "run",
        Mock(
            side_effect=fixer.subprocess.TimeoutExpired(
                cmd=command,
                timeout=300,
            )
        ),
    )
    monkeypatch.setattr(fixer, "_run_fixer_tests", REAL_RUN_FIXER_TESTS)

    with pytest.raises(RuntimeError, match="timed out after 300 seconds"):
        fixer._run_fixer_tests(command, tmp_path)


def test_run_fixer_tests_rejects_command_start_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fixer.subprocess,
        "run",
        Mock(side_effect=OSError("executable not found")),
    )
    monkeypatch.setattr(fixer, "_run_fixer_tests", REAL_RUN_FIXER_TESTS)

    with pytest.raises(RuntimeError, match="Could not start fixer tests"):
        fixer._run_fixer_tests(("missing-test-runner",), tmp_path)


def test_fix_pass_rolls_back_when_tests_fail(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()
    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(fixer, "ensure_clean_worktree", lambda path: None)
    monkeypatch.setattr(fixer, "_safe_branch", lambda *args: REVIEWED_BRANCH)

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )
    monkeypatch.setattr(fixer, "_generate_valid_plan", Mock(return_value=plan))

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))
        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA
        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)
    monkeypatch.setattr(
        fixer,
        "_run_fixer_tests",
        Mock(side_effect=RuntimeError("Fixer tests failed")),
    )

    with pytest.raises(RuntimeError, match="Fixer tests failed"):
        fixer.run_fix_pass(
            repo_path=tmp_path,
            repo_full_name="owner/repo",
            pr_number=1,
            fixer_test_command=("python", "-m", "pytest", "-q"),
            expected_branch=REVIEWED_BRANCH,
            expected_head_sha=REVIEWED_SHA,
            findings=[finding],
        )

    assert source_file.read_text(encoding="utf-8") == original_content
    assert ("reset",) in git_events
    assert not any(event[0] in {"add", "commit", "push"} for event in git_events)


def test_fix_pass_rolls_back_when_commit_approval_is_rejected(
    tmp_path,
    monkeypatch,
    finding,
):
    source_file = tmp_path / "src" / "example.py"
    source_file.parent.mkdir()
    original_content = "def greet(name):\n    return name\n"
    source_file.write_text(original_content, encoding="utf-8")

    monkeypatch.setattr(fixer, "ensure_repository", lambda path: path)
    monkeypatch.setattr(fixer, "ensure_clean_worktree", lambda path: None)
    monkeypatch.setattr(fixer, "_safe_branch", lambda *args: REVIEWED_BRANCH)
    monkeypatch.setattr("builtins.input", lambda _prompt: "NO")

    plan = FixResult(
        commit_message="Update greeting",
        reply_summary="Updated greeting.",
        file_patches=[
            FilePatch(
                path="src/example.py",
                new_content="def greet(name):\n    return 'hello'\n",
            )
        ],
    )
    monkeypatch.setattr(fixer, "_generate_valid_plan", Mock(return_value=plan))

    git_events = []

    def fake_run_git(args, cwd, **kwargs):
        git_events.append(tuple(args))
        if args == ["rev-parse", "HEAD"]:
            return REVIEWED_SHA
        if args[:1] == ["diff"]:
            return "diff --git a/src/example.py b/src/example.py"
        return ""

    monkeypatch.setattr(fixer, "run_git", fake_run_git)

    result = fixer.run_fix_pass(
        repo_path=tmp_path,
        repo_full_name="owner/repo",
        pr_number=1,
        fixer_test_command=("python", "-m", "pytest", "-q"),
        expected_branch=REVIEWED_BRANCH,
        expected_head_sha=REVIEWED_SHA,
        findings=[finding],
    )

    assert result == 0
    assert source_file.read_text(encoding="utf-8") == original_content
    assert any(event[0] == "diff" for event in git_events)
    assert ("reset",) in git_events
    assert not any(event[0] in {"add", "commit", "push"} for event in git_events)



def test_change_scope_rejects_module_docstring_change(tmp_path, finding):
    target = tmp_path / "example.py"

    original = (
        '"""Module documentation."""\n'
        "\n"
        "def greet(name):\n"
        '    return f"Hello, {name}"\n'
    )

    updated = (
        "# Module documentation.\n"
        "\n"
        "def greet(name):\n"
        '    return f"Hello, {name.strip()}"\n'
    )

    target.write_text(original, encoding="utf-8")

    patch = FilePatch(
        path="example.py",
        new_content=updated,
    )

    relevant_finding = LineCommentItem(
        path="example.py",
        line=4,
        severity="MAJOR",
        body="Strip whitespace from the name.",
    )

    errors = fixer._change_scope_errors(
        [patch],
        {target: original.encode("utf-8")},
        {"example.py": target},
        [relevant_finding],
    )

    assert any("outside the function or statement" in error for error in errors)


def test_change_scope_allows_change_to_finding_statement(tmp_path):
    target = tmp_path / "example.py"

    original = (
        "def greet(name):\n"
        '    return f"Hello, {name}"\n'
    )

    updated = (
        "def greet(name):\n"
        '    return f"Hello, {name.strip()}"\n'
    )

    target.write_text(original, encoding="utf-8")

    patch = FilePatch(
        path="example.py",
        new_content=updated,
    )

    finding = LineCommentItem(
        path="example.py",
        line=2,
        severity="MAJOR",
        body="Strip whitespace from the name.",
    )

    errors = fixer._change_scope_errors(
        [patch],
        {target: original.encode("utf-8")},
        {"example.py": target},
        [finding],
    )

    assert errors == []


def test_reconstruct_scoped_plan_restores_unrelated_module_docstring(
    tmp_path,
):
    target = tmp_path / "hello_agent.py"

    original = (
        '"""Greeting helpers for agent responses."""\n'
        "\n"
        "\n"
        "def greet(name: object) -> str:\n"
        '    """Return a greeting for a non-empty string."""\n'
        "    if not isinstance(name, str) or not name.strip():\n"
        '        return "Hello, there"\n'
        "\n"
        '    return f"Hello, {name}"\n'
    )

    # Simulate the LLM damaging the module docstring while making
    # the intended change to the return statement.
    generated = (
        '"Greeting helpers for agent responses."\n'
        "\n"
        "\n"
        "def greet(name: object) -> str:\n"
        '    """Return a greeting for a non-empty string."""\n'
        "    if not isinstance(name, str) or not name.strip():\n"
        '        return "Hello, there"\n'
        "\n"
        '    return f"Hello, {name.strip()}"\n'
    )

    finding = LineCommentItem(
        path="hello_agent.py",
        line=9,
        severity="MAJOR",
        body="Strip whitespace from the name.",
    )

    plan = FixResult(
        commit_message="Trim greeting name",
        reply_summary="Trim whitespace from the greeting name.",
        file_patches=[
            FilePatch(
                path="hello_agent.py",
                new_content=generated,
            )
        ],
    )

    result, errors = fixer._reconstruct_scoped_plan(
        plan,
        {target: original.encode("utf-8")},
        {"hello_agent.py": target},
        [finding],
    )

    assert errors == []

    reconstructed = result.file_patches[0].new_content

    assert reconstructed.startswith(
        '"""Greeting helpers for agent responses."""'
    )
    assert 'return f"Hello, {name.strip()}"' in reconstructed
    ast.parse(reconstructed)


@pytest.mark.parametrize(
    ("original", "generated", "expected"),
    [
        (b"old\n", "new", "new\n"),
        (b"old", "new\n", "new"),
        (b"old\n", "new\n", "new\n"),
        (b"old", "new", "new"),
        (b"", "", ""),
    ],
)
def test_preserve_final_newline(original, generated, expected):
    assert fixer._preserve_final_newline(
        generated,
        original,
    ) == expected


def test_write_atomically_preserves_missing_final_newline(tmp_path):
    target = tmp_path / "example.py"
    target.write_bytes(b"print('old')")

    fixer._write_atomically(target, "print('new')")

    assert target.read_bytes() == b"print('new')"


def test_write_atomically_preserves_existing_final_newline(tmp_path):
    target = tmp_path / "example.py"
    target.write_bytes(b"print('old')\n")

    fixer._write_atomically(target, "print('new')\n")

    assert target.read_bytes() == b"print('new')\n"


@pytest.mark.parametrize(
    "updated",
    [
        "def greet(name):\n    name = name.strip()\n    return name or 'x'\n",
        "def greet(name):\n    return (\n        name.strip()\n    )\n",
    ],
)
def test_change_scope_allows_finding_statement_to_grow(tmp_path, updated):
    target = tmp_path / "example.py"
    original = "def greet(name):\n    return name\n"

    errors = fixer._change_scope_errors(
        [FilePatch(path="example.py", new_content=updated)],
        {target: original.encode("utf-8")},
        {"example.py": target},
        [
            LineCommentItem(
                path="example.py", line=2, severity="MAJOR", body="Normalize."
            )
        ],
    )

    assert errors == []


def test_change_scope_allows_guard_clause_before_finding(
    tmp_path,
):
    target = tmp_path / "example.py"

    original = (
        "def greet(name):\n"
        "    return name\n"
    )

    updated = (
        "def greet(name):\n"
        "    if not name:\n"
        "        return 'Hello, there'\n"
        "    return name\n"
    )

    target.write_text(original, encoding="utf-8")

    patch = FilePatch(
        path="example.py",
        new_content=updated,
    )

    finding = LineCommentItem(
        path="example.py",
        line=2,
        severity="MAJOR",
        body="Handle an empty name before returning it.",
    )

    errors = fixer._change_scope_errors(
        [patch],
        {target: original.encode("utf-8")},
        {"example.py": target},
        [finding],
    )

    assert errors == []


def test_change_scope_rejects_insertion_in_another_function(
    tmp_path,
):
    target = tmp_path / "example.py"

    original = (
        "def greet(name):\n"
        "    return name\n"
        "\n"
        "def other():\n"
        "    return 1\n"
    )

    updated = (
        "def greet(name):\n"
        "    return name\n"
        "\n"
        "def other():\n"
        "    print('unrelated')\n"
        "    return 1\n"
    )

    target.write_text(original, encoding="utf-8")

    patch = FilePatch(
        path="example.py",
        new_content=updated,
    )

    finding = LineCommentItem(
        path="example.py",
        line=2,
        severity="MAJOR",
        body="Normalize the name.",
    )

    errors = fixer._change_scope_errors(
        [patch],
        {target: original.encode("utf-8")},
        {"example.py": target},
        [finding],
    )

    assert any(
        "outside the function or statement" in error
        for error in errors
    )

def test_change_scope_rejects_module_level_guard_with_extra_side_effect(tmp_path):
    target = tmp_path / "example.py"

    original = (
        "name = load()\n"
        "send(name)\n"
    )

    updated = (
        "name = load()\n"
        "if not name:\n"
        "    print('unexpected side effect')\n"
        "    raise SystemExit\n"
        "send(name)\n"
    )

    target.write_text(original, encoding="utf-8")

    patch = FilePatch(
        path="example.py",
        new_content=updated,
    )

    finding = LineCommentItem(
        path="example.py",
        line=2,
        severity="MAJOR",
        body="Handle an empty name before returning it.",
    )

    errors = fixer._change_scope_errors(
        [patch],
        {target: original.encode("utf-8")},
        {"example.py": target},
        [finding],
    )

    assert any(
        "outside the function or statement" in error
        for error in errors
    )


def test_reconstruct_scoped_plan_rejects_distant_non_python_changes(tmp_path):
    target = tmp_path / "README.md"
    original = "# Project\n" + "text\n" * 50
    generated = original + "Added unrelated documentation.\n"

    finding = LineCommentItem(
        path="README.md",
        line=1,
        severity="MAJOR",
        body="Fix the documented behaviour.",
    )

    plan = FixResult(
        commit_message="Update documentation",
        reply_summary="Updated documentation.",
        file_patches=[
            FilePatch(
                path="README.md",
                new_content=generated,
            )
        ],
    )

    result, errors = fixer._reconstruct_scoped_plan(
        plan,
        {target: original.encode("utf-8")},
        {"README.md": target},
        [finding],
    )

    assert errors == [
        (
            "README.md: change at original line 52 is more than "
            "20 lines from any finding"
        )
    ]
    assert result is plan


def test_reconstruct_scoped_plan_allows_unchanged_non_python_file(
    tmp_path,
):
    target = tmp_path / "README.md"
    original = "# Project\n"

    finding = LineCommentItem(
        path="README.md",
        line=1,
        severity="MAJOR",
        body="Fix the documented behaviour.",
    )

    plan = FixResult(
        commit_message="Update documentation",
        reply_summary="No documentation changes.",
        file_patches=[
            FilePatch(
                path="README.md",
                new_content=original,
            )
        ],
    )

    result, errors = fixer._reconstruct_scoped_plan(
        plan,
        {target: original.encode("utf-8")},
        {"README.md": target},
        [finding],
    )

    assert errors == []
    assert result.file_patches[0].new_content == original


IMPORT_ORIGINAL = '''"""Module."""
from __future__ import annotations

import json
from .models import User


def other(value):
    return json.dumps(value)


def target(value):
    return value
'''


def scoped_imports(new_import, body="return NAME(value)", original=IMPORT_ORIGINAL):
    """Return the scope errors for adding an import used by target()."""
    target = Path("a.py")
    findings = [
        LineCommentItem(
            path="a.py",
            line=len(original.splitlines()),
            severity="MAJOR",
            body="bug",
        )
    ]
    generated = original.replace("import json\n", f"{new_import}import json\n", 1)
    generated = generated.replace("    return value\n", f"    {body}\n", 1)
    result, errors = fixer._reconstruct_scoped_plan(
        FixResult(
            commit_message="fix",
            reply_summary="fix",
            file_patches=[FilePatch(path="a.py", new_content=generated)],
        ),
        {target: original.encode()},
        {"a.py": target},
        findings,
    )
    if not errors:
        assert result.file_patches[0].new_content == generated
        assert not fixer._change_scope_errors(
            result.file_patches,
            {target: original.encode()},
            {"a.py": target},
            findings,
        )
    return errors


@pytest.mark.parametrize(
    ("new_import", "name"),
    [
        ("import re\n", "re.escape"),
        ("from html import escape\n", "escape"),
        ("import os.path\n", "os.path.abspath"),
        ("import html as h\n", "h.escape"),
        ("from json import (\n    loads,\n)\n", "loads"),
        ("from .models import Group\n", "Group"),
        ("import re\nfrom html import escape\n", "re.escape(value) or escape"),
    ],
)
def test_fix_may_add_a_safe_import(new_import, name):
    assert scoped_imports(new_import, f"return {name}(value)") == []


@pytest.mark.parametrize(
    ("new_import", "body"),
    [
        ("import requests\n", "return requests.get(value)"),
        ("from .secrets import key\n", "return key(value)"),
        ("from html import *\n", "return escape(value)"),
        # Not used by the fix.
        ("import re\n", "return str(value)"),
        # Would change what other code in the file does.
        ("from pickle import dumps as json\n", "return json(value)"),
        ("from os import open\n", "return open(value)"),
        ("from html import escape as other\n", "return other(value)"),
        # More than imports.
        ("import re\nre.purge()\n", "return re.escape(value)"),
        ("import re; re.purge()\n", "return re.escape(value)"),
        ("# note\nimport re\n", "return re.escape(value)"),
        ("import re\nDEBUG = True\n", "return re.escape(value)"),
    ],
)
def test_fix_may_not_add_an_unsafe_import(new_import, body):
    assert scoped_imports(new_import, body)


def test_new_import_must_come_after_future_imports():
    original = IMPORT_ORIGINAL.replace(
        "from __future__ import annotations\n\nimport json\n",
        "import json\n",
    )
    assert scoped_imports("import re\n", "return re.escape(value)", original) == []

    before_future = IMPORT_ORIGINAL.replace(
        "from __future__", "import re\nfrom __future__"
    )
    lines = before_future.splitlines()
    index = lines.index("import re")
    assert not fixer._is_import_insertion(
        IMPORT_ORIGINAL, before_future, index, index + 1, ast.parse(IMPORT_ORIGINAL)
    )
