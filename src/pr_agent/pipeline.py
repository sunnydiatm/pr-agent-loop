
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from .cli import readable_errors, repository_name
from .config import Settings
from .finding_tracker import FindingTracker
from .fixer import run_fix_pass
from .gh_client import get_pr_head, is_fork_pr
from .git_ops import ensure_on_pr_commit
from .historical_thread_resolver import (
    assess_historical_threads,
    describe_thread,
    resolve_verified_threads,
    shorten,
)
from .llm_client import LLMServiceError
from .reviewer import run_review
from .schemas import SEVERITIES


def _wait_for_new_head(
    owner: str,
    repo_name: str,
    pr_number: int,
    old_sha: str,
    *,
    attempts: int = 15,
    delay: float = 2,
) -> bool:
    """Wait until GitHub's API shows the commit that was just pushed."""
    for attempt in range(attempts):
        if attempt:
            time.sleep(delay)
        if get_pr_head(owner, repo_name, pr_number)[1] != old_sha:
            return True
    return False


def run_pr_loop(
    repo_path: Path,
    repo_full_name: str,
    pr_number: int,
    max_rounds: int = 3,
    reviewer_model: str | None = None,
    fixer_model: str | None = None,
) -> None:
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")

    settings = Settings.from_env()
    settings.validate_for_runtime()

    # Check this before publishing anything to GitHub.
    if not settings.fixer_test_command:
        raise ValueError(
            "FIXER_TEST_COMMAND must be configured before running the loop, "
            'for example ["python", "-m", "pytest", "-q"]'
        )

    # Fork PRs are review-only, so they need no checkout.
    owner, repo_name = repo_full_name.split("/", 1)
    if not is_fork_pr(owner, repo_name, pr_number):
        ensure_on_pr_commit(
            repo_path, *get_pr_head(owner, repo_name, pr_number)
        )

    tracker = FindingTracker()

    for round_number in range(1, max_rounds + 1):
        print(f"\n=== PR loop round {round_number}/{max_rounds} ===")

        try:
            review = run_review(
                repo_full_name,
                pr_number,
                reviewer_model,
                provider=settings.reviewer_provider,
                repo_path=repo_path,
            )
        except LLMServiceError as exc:
            exc.add_note(
                f"Round {round_number} did not finish. "
                "No review was posted for it."
            )
            raise

        print(f"Review summary: {review.summary}")
        print(f"Findings in latest review: {len(review.comments)}")

        # Reconcile this review against findings from previous rounds.
        records = tracker.observe(review.comments, round_number)

        fixed_this_round = [
            record
            for record in tracker.records()
            if record.fixed_round == round_number
        ]

        if fixed_this_round:
            print(
                f"Verified {len(fixed_this_round)} previously attempted "
                "finding(s) as fixed."
            )

        if review.approve or not review.comments:
            if not review.approve:
                print(
                    "Review is not approved: see the summary above for "
                    "what was not verified. Stopping for human review."
                )
                return

            if review.comments:
                print(
                    f"The review passed. {len(review.comments)} minor "
                    "finding(s) left as comments. Stopping."
                )
            else:
                print("Latest review has no actionable findings. Stopping.")

            historical_assessment = assess_historical_threads(
                owner=repo_full_name.split("/")[0],
                repo_name=repo_full_name.split("/")[1],
                pr_number=pr_number,
                provider=settings.reviewer_provider,
                model=reviewer_model or settings.reviewer_model,
            )

            historical_items = historical_assessment["assessments"]

            if not historical_items:
                print("No eligible historical review threads found.")
            else:
                # Fixed threads are listed once, when asking to resolve them.
                still_open = [
                    item
                    for item in historical_items
                    if item["verdict"] != "FIXED"
                ]
                if still_open:
                    print("\nOlder comments that stay open:")
                for item in still_open:
                    print(
                        f"  [{item['verdict']}] {describe_thread(item['thread'])}"
                        f"\n      Why: {shorten(item['reason'])}"
                    )

                resolve_verified_threads(
                    owner=repo_full_name.split("/")[0],
                    repo_name=repo_full_name.split("/")[1],
                    pr_number=pr_number,
                    assessment=historical_assessment,
                )

            return

        # The fixer must know exactly which PR version was reviewed.
        if not review.head_branch or not review.head_sha:
            raise RuntimeError(
                "Review is missing PR head branch or commit SHA. "
                "Refusing to run fixer without reviewed PR metadata."
            )

        if is_fork_pr(*repo_full_name.split("/", 1), pr_number):
            print(
                "This PR comes from a fork, so it is review-only. "
                "No fixes were attempted."
            )
            return

        findings_to_fix = []
        findings_for_human = []

        for finding, record in zip(review.comments, records, strict=True):
            if record.attempted_rounds:
                findings_for_human.append(finding)
            else:
                findings_to_fix.append(finding)

        if findings_for_human:
            tracker.mark_needs_human(findings_for_human)

            print(
                f"{len(findings_for_human)} finding(s) reappeared "
                "after a previous fix attempt."
            )
            print(
                "These findings will not be sent to the fixer again "
                "and require human review."
            )

        if not findings_to_fix:
            print(
                "No new actionable findings remain. "
                "Stopping to avoid repeating unsuccessful fixes."
            )
            return

        print(f"New findings eligible for fixing: {len(findings_to_fix)}")

        # Fix the most serious findings first.
        findings_to_fix.sort(key=lambda item: SEVERITIES.index(item.severity))

        # Mark only what the fixer will receive as attempted. The rest stay
        # eligible for the next round.
        limit = settings.max_threads_per_pass
        if len(findings_to_fix) > limit:
            later = "the next round" if round_number < max_rounds else "a later run"
            print(
                f"Fixing the first {limit}; "
                f"{len(findings_to_fix) - limit} deferred to {later}."
            )
            findings_to_fix = findings_to_fix[:limit]

        print(f"Reviewed branch: {review.head_branch}")
        print(f"Reviewed commit: {review.head_sha}")

        # Record the attempt before invoking the fixer.
        tracker.mark_fix_attempted(findings_to_fix, round_number)

        try:
            changed_files = run_fix_pass(
                repo_path=repo_path,
                repo_full_name=repo_full_name,
                pr_number=pr_number,
                model=fixer_model,
                max_threads_per_pass=settings.max_threads_per_pass,
                provider=settings.fixer_provider,
                fixer_test_command=settings.fixer_test_command,
                findings=findings_to_fix,
                expected_branch=review.head_branch,
                expected_head_sha=review.head_sha,
            )
        except LLMServiceError as exc:
            exc.add_note(
                "The review finished, but the fixer could not run. "
                "No files were changed in this round."
            )
            raise

        if changed_files == 0:
            print("Fixer made no changes. Stopping to avoid an unproductive loop.")
            return

        print(f"Fixer updated {changed_files} file(s).")
        if round_number < max_rounds:
            print("A new review will run next round.")
            if not _wait_for_new_head(
                *repo_full_name.split("/", 1), pr_number, review.head_sha
            ):
                print(
                    "GitHub is not showing the pushed fix yet. "
                    "Run the command again in a minute to review it."
                )
                return

    print("Reached max rounds; human review is required.")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run the GitHub PR review/fix loop"
    )
    parser.add_argument(
        "--pr",
        type=int,
        default=os.getenv("TEST_PR_NUMBER") or "0",
    )
    parser.add_argument(
        "--repo",
        type=repository_name,
        default=os.getenv("TEST_REPO_FULL_NAME") or None,
    )
    parser.add_argument("--path", default=os.getenv("TEST_REPO_PATH"))
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--reviewer-model")
    parser.add_argument("--fixer-model")

    args = parser.parse_args()

    if not args.repo or not args.path or args.pr < 1:
        parser.error(
            "Set TEST_REPO_FULL_NAME, TEST_REPO_PATH, TEST_PR_NUMBER "
            "or pass --repo/--path/--pr"
        )

    settings = Settings.from_env()

    max_rounds = (
        args.max_rounds
        if args.max_rounds is not None
        else settings.max_rounds
    )

    if max_rounds < 1:
        parser.error("--max-rounds must be >= 1")

    run_pr_loop(
        Path(args.path).expanduser().resolve(),
        args.repo,
        args.pr,
        max_rounds,
        args.reviewer_model,
        args.fixer_model,
    )


if __name__ == "__main__":
    with readable_errors():
        main()
