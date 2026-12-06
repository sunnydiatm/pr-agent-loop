
import pytest

from src.pr_agent.historical_thread_resolver import (
    select_agent_authored_threads,
)


def make_thread(
    *,
    author="agent-bot",
    body="**[MAJOR]** Validate the input before using it.",
    resolved=False,
    reply_author=None,
):
    comments = [
        {
            "id": "comment-1",
            "body": body,
            "author": {"login": author},
        }
    ]

    if reply_author:
        comments.append(
            {
                "id": "comment-2",
                "body": "I disagree with this review.",
                "author": {"login": reply_author},
            }
        )

    return {
        "id": "thread-1",
        "isResolved": resolved,
        "isOutdated": True,
        "path": "src/example.py",
        "line": None,
        "comments": {"nodes": comments},
    }


def test_selects_agent_authored_outdated_thread():
    thread = make_thread()

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == [thread]


def test_login_comparison_is_case_insensitive():
    thread = make_thread(author="Agent-Bot")

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == [thread]


def test_does_not_select_human_authored_thread():
    thread = make_thread(author="human-reviewer")

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == []


def test_original_author_controls_ownership_not_reply_author():
    thread = make_thread(reply_author="human-reviewer")

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == [thread]


def test_does_not_select_resolved_thread():
    thread = make_thread(resolved=True)

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == []


def test_does_not_select_unformatted_comment():
    thread = make_thread(body="Please validate this input.")

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == []


def test_does_not_select_thread_without_original_author():
    thread = make_thread()
    thread["comments"]["nodes"][0]["author"] = None

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == []


def test_does_not_select_thread_without_path():
    thread = make_thread()
    thread["path"] = None

    result = select_agent_authored_threads([thread], "agent-bot")

    assert result == []


def test_requires_authenticated_login():
    import pytest

    with pytest.raises(ValueError, match="login is required"):
        select_agent_authored_threads([make_thread()], "")



from unittest.mock import patch

from src.pr_agent.historical_thread_resolver import (
    assess_historical_threads,
)


@patch("src.pr_agent.historical_thread_resolver.generate_structured")
@patch("src.pr_agent.historical_thread_resolver.get_file_contents")
@patch("src.pr_agent.historical_thread_resolver.get_pr_diff_summary")
@patch("src.pr_agent.historical_thread_resolver.fetch_unresolved_threads")
@patch("src.pr_agent.historical_thread_resolver.get_authenticated_user_login")
def test_assessment_uses_current_head_and_returns_fixed(
    mock_login,
    mock_threads,
    mock_diff,
    mock_file,
    mock_llm,
):
    from src.pr_agent.schemas import (
        HistoricalThreadVerdict,
        HistoricalThreadVerificationResult,
    )

    thread = make_thread()
    mock_login.return_value = "agent-bot"
    mock_threads.return_value = [thread]
    mock_diff.return_value = (
        "feature-branch",
        "abc123",
        [
            {
                "filename": "src/example.py",
                "status": "modified",
                "patch": "@@ -1 +1 @@",
            }
        ],
    )
    mock_file.return_value = "safe_operation(value)"
    mock_llm.return_value = HistoricalThreadVerificationResult(
        verdicts=[
            HistoricalThreadVerdict(
                thread_index=0,
                verdict="FIXED",
                reason="The current implementation validates the input.",
            )
        ]
    )

    result = assess_historical_threads(
        "owner",
        "repo",
        1,
        provider="openrouter",
        model="test-model",
    )

    mock_threads.assert_called_once_with(
        "owner",
        "repo",
        1,
        include_outdated=True,
    )
    mock_file.assert_called_once_with(
        "owner",
        "repo",
        "src/example.py",
        "abc123",
    )
    assert result["head_sha"] == "abc123"
    assert result["assessments"][0]["verdict"] == "FIXED"


@patch("src.pr_agent.historical_thread_resolver.generate_structured")
@patch("src.pr_agent.historical_thread_resolver.get_file_contents")
@patch("src.pr_agent.historical_thread_resolver.get_pr_diff_summary")
@patch("src.pr_agent.historical_thread_resolver.fetch_unresolved_threads")
@patch("src.pr_agent.historical_thread_resolver.get_authenticated_user_login")
def test_unreadable_source_is_uncertain_and_not_sent_to_llm(
    mock_login,
    mock_threads,
    mock_diff,
    mock_file,
    mock_llm,
):
    mock_login.return_value = "agent-bot"
    mock_threads.return_value = [make_thread()]
    mock_diff.return_value = ("feature-branch", "abc123", [])
    mock_file.side_effect = RuntimeError("File unavailable")

    result = assess_historical_threads(
        "owner",
        "repo",
        1,
        provider="openrouter",
        model="test-model",
    )

    assert result["assessments"][0]["verdict"] == "UNCERTAIN"
    mock_llm.assert_not_called()


@patch("src.pr_agent.historical_thread_resolver.generate_structured")
@patch("src.pr_agent.historical_thread_resolver.get_file_contents")
@patch("src.pr_agent.historical_thread_resolver.get_pr_diff_summary")
@patch("src.pr_agent.historical_thread_resolver.fetch_unresolved_threads")
@patch("src.pr_agent.historical_thread_resolver.get_authenticated_user_login")
def test_invalid_llm_result_leaves_thread_uncertain(
    mock_login,
    mock_threads,
    mock_diff,
    mock_file,
    mock_llm,
):
    mock_login.return_value = "agent-bot"
    mock_threads.return_value = [make_thread()]
    mock_diff.return_value = ("feature-branch", "abc123", [])
    mock_file.return_value = "current source"
    mock_llm.side_effect = RuntimeError("Invalid LLM response")

    result = assess_historical_threads(
        "owner",
        "repo",
        1,
        provider="openrouter",
        model="test-model",
    )

    assert result["assessments"][0]["verdict"] == "UNCERTAIN"



from unittest.mock import call


def make_assessment(verdict="FIXED"):
    thread = make_thread()
    thread["id"] = "PRRT_test123"

    return {
        "head_branch": "feature-branch",
        "head_sha": "abc123",
        "assessments": [
            {
                "thread": thread,
                "verdict": verdict,
                "reason": "The reported defect is demonstrably fixed.",
            }
        ],
    }


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_resolves_fixed_thread_after_explicit_approval(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import (
        resolve_verified_threads,
    )

    current_thread = make_thread()
    current_thread["id"] = "PRRT_test123"
    mock_fetch_review_thread.return_value = current_thread

    mock_head.return_value = ("feature-branch", "abc123")
    mock_resolve.return_value = True

    result = resolve_verified_threads(
        "owner",
        "repo",
        1,
        make_assessment(),
        input_fn=lambda _: "YES",
        output_fn=lambda _: None,
    )

    assert result == ["PRRT_test123"]
    mock_head.assert_called_once_with("owner", "repo", 1)
    mock_resolve.assert_called_once_with("PRRT_test123")


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_declined_approval_does_not_resolve(
    mock_head,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import (
        resolve_verified_threads,
    )

    result = resolve_verified_threads(
        "owner",
        "repo",
        1,
        make_assessment(),
        input_fn=lambda _: "no",
        output_fn=lambda _: None,
    )

    assert result == []
    mock_head.assert_not_called()
    mock_resolve.assert_not_called()


@pytest.mark.parametrize("verdict", ["STILL_PRESENT", "UNCERTAIN"])
@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_non_fixed_thread_is_never_resolved(
    mock_head,
    mock_resolve,
    mock_login,
    verdict,
):
    from src.pr_agent.historical_thread_resolver import (
        resolve_verified_threads,
    )

    result = resolve_verified_threads(
        "owner",
        "repo",
        1,
        make_assessment(verdict),
        input_fn=lambda _: "YES",
        output_fn=lambda _: None,
    )

    assert result == []
    mock_head.assert_not_called()
    mock_resolve.assert_not_called()


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_changed_head_aborts_resolution(
    mock_head,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import (
        resolve_verified_threads,
    )

    mock_head.return_value = ("feature-branch", "new-sha")

    with pytest.raises(RuntimeError, match="PR head changed"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            make_assessment(),
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )

    mock_resolve.assert_not_called()


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_github_resolution_failure_is_not_reported_as_success(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import (
        resolve_verified_threads,
    )

    mock_head.return_value = ("feature-branch", "abc123")
    mock_resolve.return_value = False
    current_thread = make_thread()
    current_thread["id"] = "PRRT_test123"
    mock_fetch_review_thread.return_value = current_thread

    with pytest.raises(RuntimeError, match="did not confirm resolution"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            make_assessment(),
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_rechecks_head_before_every_thread_resolution(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import (
        resolve_verified_threads,
    )

    assessment = make_assessment()
    second_thread = make_thread()
    second_thread["id"] = "PRRT_test456"

    assessment["assessments"].append(
        {
            "thread": second_thread,
            "verdict": "FIXED",
            "reason": "Second finding is fixed.",
        }
    )

    mock_head.side_effect = [
        ("feature-branch", "abc123"),
        ("feature-branch", "new-sha"),
    ]
    mock_resolve.return_value = True

    current_thread = make_thread()
    current_thread["id"] = "PRRT_test123"
    mock_fetch_review_thread.return_value = current_thread

    with pytest.raises(RuntimeError, match="PR head changed"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            assessment,
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )

    assert mock_resolve.call_args_list == [
        call("PRRT_test123")
    ]



@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
def test_does_not_resolve_human_authored_thread(mock_login):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    assessment = make_assessment()
    assessment["assessments"][0]["thread"] = make_thread(author="human-user")

    result = resolve_verified_threads(
        "owner", "repo", 1, assessment,
        input_fn=lambda _: "YES",
        output_fn=lambda _: None,
    )

    assert result == []


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
def test_does_not_resolve_thread_with_missing_original_comment(mock_login):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    assessment = make_assessment()
    assessment["assessments"][0]["thread"]["comments"]["nodes"] = []

    result = resolve_verified_threads(
        "owner", "repo", 1, assessment,
        input_fn=lambda _: "YES",
        output_fn=lambda _: None,
    )

    assert result == []


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
def test_does_not_resolve_thread_without_verification_reason(mock_login):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    assessment = make_assessment()
    del assessment["assessments"][0]["reason"]

    result = resolve_verified_threads(
        "owner", "repo", 1, assessment,
        input_fn=lambda _: "YES",
        output_fn=lambda _: None,
    )

    assert result == []



@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_does_not_resolve_when_original_comment_changes(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    current_thread = make_thread()
    current_thread["id"] = "PRRT_test123"
    current_thread["comments"]["nodes"][0]["body"] = (
        "**[MAJOR]** A different comment was posted."
    )

    mock_head.return_value = ("feature-branch", "abc123")
    mock_fetch_review_thread.return_value = current_thread

    with pytest.raises(RuntimeError, match="changed since assessment"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            make_assessment(),
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )

    mock_resolve.assert_not_called()


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_does_not_resolve_thread_already_resolved(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    current_thread = make_thread()
    current_thread["id"] = "PRRT_test123"
    current_thread["isResolved"] = True

    mock_head.return_value = ("feature-branch", "abc123")
    mock_fetch_review_thread.return_value = current_thread

    with pytest.raises(RuntimeError, match="changed since assessment"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            make_assessment(),
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )

    mock_resolve.assert_not_called()


@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_does_not_resolve_when_original_comment_is_missing(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    current_thread = make_thread()
    current_thread["id"] = "PRRT_test123"
    current_thread["comments"]["nodes"] = []

    mock_head.return_value = ("feature-branch", "abc123")
    mock_fetch_review_thread.return_value = current_thread

    with pytest.raises(RuntimeError, match="changed since assessment"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            make_assessment(),
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )

    mock_resolve.assert_not_called()



@patch(
    "src.pr_agent.historical_thread_resolver.get_authenticated_user_login",
    return_value="agent-bot",
)
@patch("src.pr_agent.historical_thread_resolver.resolve_review_thread")
@patch("src.pr_agent.historical_thread_resolver.fetch_review_thread")
@patch("src.pr_agent.historical_thread_resolver.get_pr_head")
def test_does_not_resolve_when_freshness_check_api_fails(
    mock_head,
    mock_fetch_review_thread,
    mock_resolve,
    mock_login,
):
    from src.pr_agent.historical_thread_resolver import resolve_verified_threads

    mock_head.return_value = ("feature-branch", "abc123")
    mock_fetch_review_thread.side_effect = RuntimeError(
        "GitHub API unavailable"
    )

    with pytest.raises(RuntimeError, match="GitHub API unavailable"):
        resolve_verified_threads(
            "owner",
            "repo",
            1,
            make_assessment(),
            input_fn=lambda _: "YES",
            output_fn=lambda _: None,
        )

    mock_fetch_review_thread.assert_called_once_with("PRRT_test123")
    mock_resolve.assert_not_called()

