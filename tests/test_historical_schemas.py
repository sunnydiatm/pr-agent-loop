
import pytest
from pydantic import ValidationError

from src.pr_agent.schemas import (
    HistoricalThreadVerdict,
    HistoricalThreadVerificationResult,
)


def test_historical_verdict_accepts_fixed():
    verdict = HistoricalThreadVerdict(
        thread_index=0,
        verdict="FIXED",
        reason="The unsafe operation is now guarded.",
    )

    assert verdict.verdict == "FIXED"


def test_historical_verdict_rejects_invalid_status():
    with pytest.raises(ValidationError):
        HistoricalThreadVerdict(
            thread_index=0,
            verdict="INVALID",
            reason="Not a historical status.",
        )


def test_historical_result_rejects_duplicate_indexes():
    with pytest.raises(ValueError, match="duplicate indexes"):
        HistoricalThreadVerificationResult(
            verdicts=[
                HistoricalThreadVerdict(
                    thread_index=0,
                    verdict="FIXED",
                    reason="Fixed.",
                ),
                HistoricalThreadVerdict(
                    thread_index=0,
                    verdict="STILL_PRESENT",
                    reason="Still present.",
                ),
            ]
        )


def test_historical_result_requires_every_thread():
    result = HistoricalThreadVerificationResult(
        verdicts=[
            HistoricalThreadVerdict(
                thread_index=0,
                verdict="FIXED",
                reason="Fixed.",
            )
        ]
    )

    with pytest.raises(ValueError, match="exactly one verdict"):
        result.validate_for_threads(2)
