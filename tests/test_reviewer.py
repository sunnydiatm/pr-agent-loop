
from src.pr_agent import reviewer
from src.pr_agent.schemas import LineCommentItem, ReviewResult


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


def test_run_review_returns_approved_result_when_no_text_diff(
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

    assert result.approve is True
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
    assert captured["body"] == "Found an issue"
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
