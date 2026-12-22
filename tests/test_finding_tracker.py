
import pytest

from src.pr_agent.finding_tracker import (
    FindingStatus,
    FindingTracker,
    finding_fingerprint,
    normalize_finding_body,
)
from src.pr_agent.schemas import LineCommentItem


@pytest.fixture
def finding():
    return LineCommentItem(
        path="src/example.py",
        line=10,
        severity="MAJOR",
        body="Validate the input before processing.",
    )


def test_normalize_finding_body():
    assert normalize_finding_body(
        "  Validate   the INPUT before processing. "
    ) == "validate the input before processing"


def test_fingerprint_ignores_line_number(finding):
    another_line = finding.model_copy(update={"line": 25})

    assert finding_fingerprint(finding) == finding_fingerprint(
        another_line
    )


def test_fingerprint_ignores_case_and_punctuation(finding):
    equivalent = finding.model_copy(
        update={
            "body": "VALIDATE the input before processing!",
        }
    )

    assert finding_fingerprint(finding) == finding_fingerprint(
        equivalent
    )


def test_fingerprint_changes_when_body_changes(finding):
    different = finding.model_copy(
        update={
            "body": "Handle database exceptions.",
        }
    )

    assert finding_fingerprint(finding) != finding_fingerprint(
        different
    )


def test_first_observation_creates_new_record(finding):
    tracker = FindingTracker()

    records = tracker.observe([finding], round_number=1)

    assert len(records) == 1
    assert records[0].status == FindingStatus.NEW
    assert records[0].occurrences == 1
    assert records[0].first_seen_round == 1
    assert records[0].last_seen_round == 1


def test_repeated_observation_updates_existing_record(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    records = tracker.observe([finding], round_number=2)

    assert len(tracker.records()) == 1
    assert records[0].status == FindingStatus.REPEATED
    assert records[0].occurrences == 2
    assert records[0].first_seen_round == 1
    assert records[0].last_seen_round == 2


def test_fix_attempt_is_recorded(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.mark_fix_attempted([finding], round_number=1)

    record = tracker.get(finding)

    assert record is not None
    assert record.status == FindingStatus.FIX_ATTEMPTED
    assert record.attempted_rounds == [1]


def test_repeated_fix_attempt_is_not_duplicated(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.mark_fix_attempted([finding], round_number=1)
    tracker.mark_fix_attempted([finding], round_number=1)

    record = tracker.get(finding)

    assert record is not None
    assert record.attempted_rounds == [1]


def test_finding_can_be_marked_for_human_review(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.mark_needs_human([finding])

    record = tracker.get(finding)

    assert record is not None
    assert record.status == FindingStatus.NEEDS_HUMAN


def test_cannot_mark_unobserved_finding_as_attempted(finding):
    tracker = FindingTracker()

    with pytest.raises(
        ValueError,
        match="has not been observed",
    ):
        tracker.mark_fix_attempted([finding], round_number=1)


def test_cannot_mark_unobserved_finding_for_human_review(finding):
    tracker = FindingTracker()

    with pytest.raises(
        ValueError,
        match="has not been observed",
    ):
        tracker.mark_needs_human([finding])


def test_rejects_invalid_round_number(finding):
    tracker = FindingTracker()

    with pytest.raises(
        ValueError,
        match="round_number must be >= 1",
    ):
        tracker.observe([finding], round_number=0)

def test_attempted_finding_is_fixed_when_absent_from_next_review(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.mark_fix_attempted([finding], round_number=1)

    tracker.observe([], round_number=2)

    record = tracker.get(finding)

    assert record is not None
    assert record.status == FindingStatus.FIXED
    assert record.fixed_round == 2


def test_unattempted_finding_is_not_marked_fixed_when_absent(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.observe([], round_number=2)

    record = tracker.get(finding)

    assert record is not None
    assert record.status == FindingStatus.NEW
    assert record.fixed_round is None


def test_attempted_finding_remains_attempted_if_it_reappears(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.mark_fix_attempted([finding], round_number=1)

    records = tracker.observe([finding], round_number=2)

    assert records[0].status == FindingStatus.FIX_ATTEMPTED


def test_fixed_finding_reappearing_requires_human_review(finding):
    tracker = FindingTracker()

    tracker.observe([finding], round_number=1)
    tracker.mark_fix_attempted([finding], round_number=1)
    tracker.observe([], round_number=2)

    records = tracker.observe([finding], round_number=3)

    assert records[0].status == FindingStatus.NEEDS_HUMAN
