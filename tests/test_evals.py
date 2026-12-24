"""The benchmark in evals/ must stay runnable without calling an LLM here."""

from unittest.mock import Mock

import pytest

from evals import run
from pr_agent import reviewer
from pr_agent.schemas import FindingVerificationResult, ReviewResult

CASES = run.load_cases()


def result(*comments, approve=False, summary="s"):
    return ReviewResult(
        summary=summary,
        approve=approve,
        comments=[
            {"path": path, "line": line, "severity": "MAJOR", "body": "b"}
            for path, line in comments
        ],
    )


def case(name):
    return next(item for item in CASES if item.name == name)


@pytest.mark.parametrize("item", CASES, ids=lambda item: item.name)
def test_every_case_is_usable(item):
    assert all(entry["patch"].startswith("@@") for entry in item.files)
    for bug in item.bugs:
        assert item.bug_line(bug) > 0


def test_there_are_cases_with_and_without_bugs():
    assert {bool(item.bugs) for item in CASES} == {True, False}


def test_finding_near_the_bug_counts():
    item = case("off_by_one")
    path, line = item.bugs[0]["path"], item.bug_line(item.bugs[0])

    assert vars(run.score(item, result((path, line + 2)))) == {
        "found": 1,
        "missed": 0,
        "other": 0,
        "correct": True,
    }
    far = run.score(item, result((path, line + 50), approve=True))
    assert (far.found, far.missed, far.other, far.correct) == (0, 1, 1, False)


def test_finding_listed_in_the_summary_counts():
    item = case("removed_check")
    summary = "- **[MAJOR]** `app/api.py` (near line 7): no check"

    assert run.score(item, result(summary=summary)).found == 1


def test_clean_case_should_pass_without_findings():
    item = case("clean_refactor")

    assert run.score(item, result(approve=True)).correct is True
    wrong = run.score(item, result(("blog/slug.py", 3)))
    assert (wrong.other, wrong.correct) == (1, False)


def test_case_is_reviewed_with_its_related_files(monkeypatch):
    monkeypatch.delenv("REVIEW_PER_FILE", raising=False)
    generate = Mock(return_value=result())
    monkeypatch.setattr(reviewer, "generate_structured", generate)
    monkeypatch.setattr(
        reviewer,
        "verify_findings",
        lambda **kwargs: FindingVerificationResult(verdicts=[]),
    )

    review = run.review_case(case("broken_caller"), "ollama", "m")

    prompt = generate.call_args.kwargs["user_prompt"]
    assert "FILE: shop/rates.py (modified)" in prompt
    assert "round(amount * get_rate(currency), 2)" in prompt
    assert review.approve is True


def test_unknown_case_is_rejected():
    with pytest.raises(ValueError, match="Unknown case: nope"):
        run.load_cases(["nope"])
