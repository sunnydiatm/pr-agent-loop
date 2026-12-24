
import pytest

from src.pr_agent import reviewer
from src.pr_agent.schemas import (
    FindingVerdict,
    FindingVerificationResult,
    LineCommentItem,
    ReviewResult,
)


class FakeNotFoundError(Exception):
    status = 404

@pytest.fixture(autouse=True)
def mock_finding_verification(monkeypatch):
    monkeypatch.setattr(
        reviewer,
        "get_file_contents",
        lambda owner, repo_name, path, ref: (
            "def example(value):\n    return value\n"
        ),
    )

    monkeypatch.setattr(
        reviewer,
        "get_pr_details",
        lambda *args: {
            "title": "",
            "body": "",
            "state": "open",
            "draft": False,
            "base_sha": "base",
        },
    )
    monkeypatch.setattr(reviewer, "_load_rules", lambda *args: "")
    monkeypatch.setattr(
        reviewer, "set_commit_status", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        reviewer, "fetch_unresolved_threads", lambda *args: []
    )
    monkeypatch.setattr(
        reviewer, "get_authenticated_user_login", lambda: "agent-bot"
    )

    monkeypatch.setattr(
        reviewer,
        "get_source_file_paths",
        lambda owner, repo_name, ref: [],
    )

    monkeypatch.setattr(
        reviewer,
        "get_pr_head",
        lambda owner, repo_name, pr_number: (
            "feat/agent-pr-test",
            "abc123",
        ),
    )

    def fake_verify_findings(
        *,
        provider,
        model,
        diff,
        source_files,
        candidates,
    ):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=index,
                    verdict="VALID",
                    reason="Confirmed by the source code.",
                )
                for index, _ in enumerate(candidates)
            ]
        )

    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        fake_verify_findings,
    )


def make_comment(
    path="src/example.py",
    line=2,
    severity="MAJOR",
    body="Potential bug",
):
    return LineCommentItem(
        path=path,
        line=line,
        severity=severity,
        body=body,
    )


def test_run_review_does_not_approve_when_no_text_diff(
    monkeypatch,
):
    def fake_get_diff(owner, repo_name, pr_number):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "image.png",
                "status": "added",
                "patch": None,
            }
        ]

    def fail_if_called(**kwargs):
        raise AssertionError("LLM should not be called")

    def fail_if_called_post(*args, **kwargs):
        raise AssertionError("GitHub review should not be posted")

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fail_if_called,
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fail_if_called_post,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
    )

    assert result.approve is False
    assert result.comments == []
    assert "No reviewable text diff" in result.summary

    # Verify PR metadata is retained even when there is no reviewable diff.
    assert result.head_branch == "feat/agent-pr-test"
    assert result.head_sha == "abc123"


def test_run_review_calls_llm_with_diff_and_schema(
    monkeypatch,
):
    captured = {}

    def fake_get_diff(owner, repo_name, pr_number):
        assert (owner, repo_name, pr_number) == ("owner", "repo", 10)

        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": """\
@@ -1,2 +1,3 @@
 first
+added line
 second
""",
            }
        ]

    expected = ReviewResult(
        summary="Found one issue",
        approve=False,
        comments=[make_comment()],
    )

    def fake_generate_structured(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )

    result = reviewer.run_review(
        "owner/repo",
        10,
        model="test-model",
        provider="ollama",
        publish=False,
    )

    assert result is expected
    assert captured["provider"] == "ollama"
    assert captured["model"] == "test-model"
    assert captured["schema"] is ReviewResult
    assert "src/example.py" in captured["user_prompt"]
    assert "+added line" in captured["user_prompt"]

    # Verify the review result contains the exact PR version reviewed.
    assert result.head_branch == "feat/agent-pr-test"
    assert result.head_sha == "abc123"


def test_run_review_filters_invalid_paths(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": """\
@@ -1,2 +1,3 @@
 first
+added line
 second
""",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Review completed",
            comments=[
                make_comment(
                    path="src/example.py",
                    line=2,
                ),
                make_comment(
                    path="src/other.py",
                    line=2,
                ),
            ],
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert len(result.comments) == 1
    assert result.comments[0].path == "src/example.py"


def test_run_review_filters_lines_not_in_diff(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": """\
@@ -1,2 +1,3 @@
 first
+added line
 second
""",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Review completed",
            comments=[
                make_comment(line=2),
                make_comment(line=1),
                make_comment(line=100),
            ],
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert len(result.comments) == 1
    assert result.comments[0].line == 2


def test_run_review_forces_approve_false_when_findings_exist(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Issue found",
            approve=True,
            comments=[make_comment()],
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert result.comments
    assert result.approve is False


def test_run_review_publishes_inline_comments(
    monkeypatch,
):
    captured = {}

    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Found an issue",
            approve=False,
            comments=[
                make_comment(
                    path="src/example.py",
                    line=2,
                    severity="CRITICAL",
                    body="Possible security issue",
                )
            ],
        )

    def fake_post_review_comments(
        owner,
        repo_name,
        pr_number,
        body,
        comments,
        **kwargs,
    ):
        captured["owner"] = owner
        captured["repo_name"] = repo_name
        captured["pr_number"] = pr_number
        captured["body"] = body
        captured["comments"] = comments
        captured.update(kwargs)

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fake_post_review_comments,
    )

    reviewer.run_review(
        "owner/repo",
        10,
        publish=True,
    )

    assert captured["owner"] == "owner"
    assert captured["repo_name"] == "repo"
    assert captured["pr_number"] == 10
    assert captured["body"] == "1 issue found: 1 critical."
    assert captured["event"] == "COMMENT"
    assert captured["commit_id"] == "abc123"

    assert captured["comments"] == [
        {
            "path": "src/example.py",
            "line": 2,
            "side": "RIGHT",
            "body": "**[CRITICAL]** Possible security issue",
        }
    ]


def test_run_review_does_not_publish_when_publish_is_false(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Found an issue",
            comments=[make_comment()],
        )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Review should not be published")

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fail_if_called,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert len(result.comments) == 1


def test_run_review_uses_environment_defaults(
    monkeypatch,
):
    captured = {}

    monkeypatch.setenv("REVIEWER_PROVIDER", "ollama")
    monkeypatch.setenv("REVIEWER_MODEL", "my-local-model")

    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        captured.update(kwargs)
        return ReviewResult(
            summary="No issues",
            approve=True,
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )

    reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert captured["provider"] == "ollama"
    assert captured["model"] == "my-local-model"


def test_run_review_skips_files_without_patch(
    monkeypatch,
):
    captured = {}

    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "image.png",
                "status": "added",
                "patch": None,
            },
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            },
        ]

    def fake_generate_structured(**kwargs):
        captured.update(kwargs)
        return ReviewResult(
            summary="Review complete",
            approve=True,
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )

    reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert "src/example.py" in captured["user_prompt"]
    assert "image.png" not in captured["user_prompt"]

def test_run_review_only_keeps_valid_findings(monkeypatch):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Found three candidate issues",
            approve=False,
            comments=[
                make_comment(line=2, body="Valid issue"),
                make_comment(line=2, body="False positive"),
                make_comment(line=2, body="Needs more evidence"),
            ],
        )

    def fake_verify_findings(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="Confirmed defect.",
                ),
                FindingVerdict(
                    finding_index=1,
                    verdict="INVALID",
                    reason="The implementation is correct.",
                ),
                FindingVerdict(
                    finding_index=2,
                    verdict="UNCERTAIN",
                    reason="Insufficient evidence.",
                ),
            ]
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        fake_verify_findings,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert len(result.comments) == 1
    assert result.comments[0].body == "Valid issue"
    assert result.approve is False

def test_run_review_does_not_publish_when_verification_fails(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Found an issue",
            approve=False,
            comments=[make_comment()],
        )

    def fail_verification(**kwargs):
        raise RuntimeError("Verifier unavailable")

    def fail_if_published(*args, **kwargs):
        raise AssertionError("Unverified findings must not be published")

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        fail_verification,
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fail_if_published,
    )

    with pytest.raises(RuntimeError, match="Verifier unavailable"):
        reviewer.run_review(
            "owner/repo",
            1,
            publish=True,
        )

def test_run_review_does_not_publish_incomplete_verification(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Found two issues",
            approve=False,
            comments=[
                make_comment(body="Issue one"),
                make_comment(body="Issue two"),
            ],
        )

    def incomplete_verification(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="Confirmed defect.",
                )
            ]
        )

    def fail_if_published(*args, **kwargs):
        raise AssertionError("Incomplete verification must not be published")

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        incomplete_verification,
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fail_if_published,
    )

    with pytest.raises(ValueError, match="exactly one verdict"):
        reviewer.run_review(
            "owner/repo",
            1,
            publish=True,
        )


def test_run_review_publishes_only_verified_findings(monkeypatch):
    captured = {}

    def fake_get_diff(*args):
        return "feat/agent-pr-test", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Review completed",
            approve=False,
            comments=[
                make_comment(body="Valid issue"),
                make_comment(body="False positive"),
            ],
        )

    def fake_verify_findings(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="Confirmed defect.",
                ),
                FindingVerdict(
                    finding_index=1,
                    verdict="INVALID",
                    reason="No actual defect.",
                ),
            ]
        )

    def fake_post_review_comments(
        owner,
        repo_name,
        pr_number,
        body,
        comments,
        **kwargs,
    ):
        captured["comments"] = comments
        captured["body"] = body

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        fake_verify_findings,
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fake_post_review_comments,
    )

    reviewer.run_review(
        "owner/repo",
        1,
        publish=True,
    )

    assert len(captured["comments"]) == 1
    assert "Valid issue" in captured["comments"][0]["body"]
    assert all(
        "False positive" not in comment["body"]
        for comment in captured["comments"]
    )


def test_run_review_approves_when_all_findings_are_invalid(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feature", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Potential issue",
            approve=False,
            comments=[make_comment()],
        )

    def fake_verify_findings(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="INVALID",
                    reason="No defect exists.",
                )
            ]
        )

    monkeypatch.setattr(
        reviewer, "get_pr_diff_summary", fake_get_diff
    )
    monkeypatch.setattr(
        reviewer, "generate_structured", fake_generate_structured
    )
    monkeypatch.setattr(
        reviewer, "verify_findings", fake_verify_findings
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert result.comments == []
    assert result.approve is True


def test_run_review_does_not_approve_when_findings_are_uncertain(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feature", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Potential issue",
            approve=True,
            comments=[make_comment()],
        )

    def fake_verify_findings(**kwargs):
        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="UNCERTAIN",
                    reason="Insufficient evidence.",
                )
            ]
        )

    monkeypatch.setattr(
        reviewer, "get_pr_diff_summary", fake_get_diff
    )
    monkeypatch.setattr(
        reviewer, "generate_structured", fake_generate_structured
    )
    monkeypatch.setattr(
        reviewer, "verify_findings", fake_verify_findings
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    assert result.comments == []
    assert result.approve is False
    assert "could not be independently verified" in result.summary


def test_run_review_does_not_publish_when_pr_head_changes(
    monkeypatch,
):
    def fake_get_diff(*args):
        return "feature", "abc123", [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1,1 +1,2 @@\n first\n+added\n",
            }
        ]

    def fake_generate_structured(**kwargs):
        return ReviewResult(
            summary="Found an issue",
            approve=False,
            comments=[make_comment()],
        )

    def fail_if_published(*args, **kwargs):
        raise AssertionError("Stale review must not be published")

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "get_pr_head",
        lambda *args: ("feature", "newer456"),
    )
    monkeypatch.setattr(
        reviewer,
        "post_review_comments",
        fail_if_published,
    )

    with pytest.raises(RuntimeError, match="head changed during review"):
        reviewer.run_review(
            "owner/repo",
            1,
            publish=True,
        )


def test_run_review_uses_cross_file_repository_context(monkeypatch):
    fetched = []
    captured = {}

    repository_files = {
        "src/app/user_service.py": (
            "from .normalizer import normalize_email\n"
            "\n"
            "def register_user(email):\n"
            "    return normalize_email(email)\n"
        ),
        "src/app/normalizer.py": (
            "def normalize_email(email):\n"
            "    if not isinstance(email, str) or not email.strip():\n"
            "        raise ValueError('Email is required')\n"
            "    return email.strip().lower()\n"
        ),
        "tests/test_user_service.py": (
            "import pytest\n"
            "from src.app.user_service import register_user\n"
            "\n"
            "def test_register_user_rejects_empty_email():\n"
            "    with pytest.raises(ValueError):\n"
            "        register_user('')\n"
        ),
    }

    def fake_get_diff(owner, repo_name, pr_number):
        return "feat/cross-file-test", "abc123", [
            {
                "filename": "src/app/user_service.py",
                "status": "modified",
                "patch": (
                    "@@ -1,2 +1,4 @@\n"
                    "+from .normalizer import normalize_email\n"
                    "+\n"
                    "+def register_user(email):\n"
                    "+    return normalize_email(email)\n"
                ),
            }
        ]

    def fake_get_file(owner, repo_name, path, ref):
        assert ref == "abc123"
        fetched.append(path)

        if path not in repository_files:
            raise FakeNotFoundError(f"File not found: {path}")

        return repository_files[path]

    def fake_generate_structured(**kwargs):
        captured["prompt"] = kwargs["user_prompt"]

        return ReviewResult(
            summary="Missing input validation in register_user.",
            approve=False,
            comments=[
                make_comment(
                    path="src/app/user_service.py",
                    line=4,
                    body="Validate the email before passing it to the normalizer.",
                )
            ],
        )

    def fake_verify_findings(
        *,
        provider,
        model,
        diff,
        source_files,
        candidates,
    ):
        captured["source_files"] = source_files
        captured["candidates"] = candidates

        return FindingVerificationResult(
            verdicts=[
                FindingVerdict(
                    finding_index=0,
                    verdict="VALID",
                    reason="The changed service does not enforce its input contract.",
                )
            ]
        )

    monkeypatch.setattr(
        reviewer,
        "get_pr_diff_summary",
        fake_get_diff,
    )
    monkeypatch.setattr(
        reviewer,
        "get_file_contents",
        fake_get_file,
    )
    monkeypatch.setattr(
        reviewer,
        "generate_structured",
        fake_generate_structured,
    )
    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        fake_verify_findings,
    )

    result = reviewer.run_review(
        "owner/repo",
        1,
        publish=False,
    )

    # The first-stage reviewer received cross-file context.
    assert "src/app/normalizer.py" in captured["prompt"]
    assert "Email is required" in captured["prompt"]
    assert "tests/test_user_service.py" in captured["prompt"]
    assert "test_register_user_rejects_empty_email" in captured["prompt"]

    # The independent verifier received the same supporting files.
    assert "src/app/normalizer.py" in captured["source_files"]
    assert "tests/test_user_service.py" in captured["source_files"]

    # The finding remains attached to the changed file and line.
    assert len(captured["candidates"]) == 1
    assert captured["candidates"][0].path == "src/app/user_service.py"
    assert captured["candidates"][0].line == 4

    assert len(result.comments) == 1
    assert result.comments[0].path == "src/app/user_service.py"
    assert result.comments[0].line == 4
    assert result.approve is False

    # All repository reads use the reviewed commit.
    assert set(fetched) >= {
        "src/app/user_service.py",
        "src/app/normalizer.py",
        "tests/test_user_service.py",
    }
