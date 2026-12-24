"""Skipping files whose changes already passed an earlier review."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.pr_agent import gh_client, reviewer
from tests.test_pr_types import changed, finding, review  # noqa: F401

NEW = "@@ -1 +1 @@\n-a\n+c"


@pytest.fixture
def rereview(review, monkeypatch):  # noqa: F811
    """Review a PR for which an earlier commit passed with these patches."""
    monkeypatch.setenv("REVIEW_ONLY_CHANGES", "true")

    def run(files, earlier, *, passed="1234567890", **options):
        run.lookup = Mock(return_value=passed)
        monkeypatch.setattr(reviewer, "find_passed_commit", run.lookup)
        monkeypatch.setattr(
            reviewer,
            "get_patches_at",
            earlier
            if callable(earlier)
            else lambda *a: {
                item["filename"]: (item["status"], item["patch"])
                for item in earlier
            },
        )
        result = review(files, **options)
        run.prompts, run.statuses = review.prompts, review.statuses
        return result

    return run


def test_only_changed_files_are_reviewed(rereview):
    result = rereview(
        [changed("a.js"), changed("b.js", patch=NEW)],
        [changed("a.js"), changed("b.js")],
    )

    assert "FILE: b.js" in rereview.prompts[0]
    assert "FILE: a.js" not in rereview.prompts[0]
    assert result.approve is True
    assert "same as in 1234567, which passed: `a.js`" in result.summary


def test_nothing_new_passes_without_calling_the_llm(rereview):
    result = rereview([changed("a.js")], [changed("a.js")], publish=True)

    assert rereview.prompts == []
    assert result.approve is True
    assert rereview.statuses[0]["passed"] is True


def test_new_problem_still_fails(rereview):
    result = rereview(
        [changed("a.js"), changed("b.js", patch=NEW)],
        [changed("a.js")],
        replies=[[finding("b.js")]],
    )

    assert result.approve is False


def test_finding_on_a_skipped_file_is_kept(rereview):
    result = rereview(
        [changed("a.js"), changed("b.js", patch=NEW)],
        [changed("a.js")],
        replies=[[finding("a.js")]],
    )

    assert [item.path for item in result.comments] == ["a.js"]
    assert result.approve is False


@pytest.mark.parametrize(
    "earlier",
    [
        # Its change was undone, which may break a.js.
        [changed("a.js"), changed("helper.js")],
        [changed("a.js", status="added")],
        [],
        Mock(side_effect=RuntimeError("GitHub is down")),
    ],
)
def test_everything_is_reviewed_when_in_doubt(rereview, earlier):
    result = rereview([changed("a.js")], earlier)

    assert "FILE: a.js" in rereview.prompts[0]
    assert "passed:" not in result.summary


def test_everything_is_reviewed_without_an_earlier_pass(rereview):
    rereview([changed("a.js")], [changed("a.js")], passed=None)

    assert "FILE: a.js" in rereview.prompts[0]


def test_file_without_a_patch_still_stops_the_pass(rereview):
    image = changed("a.png", patch="")

    assert rereview([image], [image]).approve is False


def test_it_is_off_by_default(review, monkeypatch):  # noqa: F811
    lookup = Mock()
    monkeypatch.setattr(reviewer, "find_passed_commit", lookup)

    review([changed("a.js")], publish=True)

    lookup.assert_not_called()
    assert "[" not in review.statuses[0]["description"]


def test_passing_status_carries_the_marker_that_is_looked_up(rereview):
    rereview([changed("a.js")], [], publish=True)

    marker = rereview.lookup.call_args.args[-1]
    assert rereview.statuses[0]["description"].endswith(f" {marker}")


def test_failing_status_has_no_marker(rereview):
    rereview([changed("a.js")], [], replies=[[finding("a.js")]], publish=True)

    assert "[" not in rereview.statuses[0]["description"]


def test_marker_fits_in_the_status(monkeypatch):
    status = Mock()
    monkeypatch.setattr(reviewer, "set_commit_status", status)

    reviewer._publish_status("o", "r", "sha", True, "x" * 200, "[abc]")

    description = status.call_args.kwargs["description"]
    assert len(description) == 140
    assert description.endswith(" [abc]")


def test_marker_depends_on_what_decides_a_pass(monkeypatch):
    base = ("rules", ("CRITICAL",), "groq", "m")
    markers = {
        reviewer._settings_marker(*base),
        reviewer._settings_marker("other", *base[1:]),
        reviewer._settings_marker("rules", ("CRITICAL", "MAJOR"), "groq", "m"),
        reviewer._settings_marker(*base[:3], "other"),
    }
    monkeypatch.setenv("REVIEW_IGNORE", "*.md")
    markers.add(reviewer._settings_marker(*base))

    assert len(markers) == 5


def status(state="success", creator="agent", description="ok [m]", context=None):
    return SimpleNamespace(
        state=state,
        creator=SimpleNamespace(login=creator),
        description=description,
        context=context or gh_client.STATUS_CONTEXT,
    )


@pytest.fixture
def passed_commit(monkeypatch):
    def run(statuses, author="agent"):
        repository = Mock()
        repository.get_pull.return_value.get_reviews.return_value = [
            SimpleNamespace(commit_id=sha, user=SimpleNamespace(login=author))
            for sha in statuses
        ]
        repository.get_commit.side_effect = lambda sha: SimpleNamespace(
            get_statuses=lambda: statuses[sha]
        )
        github = Mock()
        github.get_repo.return_value = repository
        monkeypatch.setattr(gh_client, "_github", lambda: github)
        monkeypatch.setattr(
            gh_client, "get_authenticated_user_login", lambda: "agent"
        )
        return gh_client.find_passed_commit("o", "r", 1, "[m]")

    return run


def test_latest_passing_commit_is_used(passed_commit):
    assert passed_commit({"old": [status()], "new": [status()]}) == "new"
    assert passed_commit({"old": [status()], "new": [status("failure")]}) == "old"


@pytest.mark.parametrize(
    "statuses",
    [
        [],
        [status(creator="someone-else")],
        [status(description="ok [other]")],
        [status(context="ci")],
        # Only the newest status counts.
        [status("failure"), status()],
    ],
)
def test_untrusted_or_outdated_passes_are_ignored(passed_commit, statuses):
    assert passed_commit({"sha": statuses}) is None


def test_reviews_by_others_are_ignored(passed_commit):
    assert passed_commit({"sha": [status()]}, author="someone-else") is None
