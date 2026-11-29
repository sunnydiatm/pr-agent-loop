
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from .config import Settings
from .fixer import run_fix_pass
from .reviewer import run_review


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

    for round_number in range(1, max_rounds + 1):
        print(f"\n=== PR loop round {round_number}/{max_rounds} ===")

        review = run_review(
            repo_full_name,
            pr_number,
            reviewer_model,
            provider=settings.reviewer_provider,
        )

        print(f"Review summary: {review.summary}")
        print(f"Findings in latest review: {len(review.comments)}")

        # Only findings from this review can trigger a fix pass.
        if not review.comments:
            print("Latest review has no actionable findings. Stopping.")
            print("Any historical unresolved threads require human review.")
            return

        # The fixer must know exactly which PR version was reviewed.
        if not review.head_branch or not review.head_sha:
            raise RuntimeError(
                "Review is missing PR head branch or commit SHA. "
                "Refusing to run fixer without reviewed PR metadata."
            )

        print(f"Reviewed branch: {review.head_branch}")
        print(f"Reviewed commit: {review.head_sha}")

        changed_files = run_fix_pass(
            repo_path=repo_path,
            repo_full_name=repo_full_name,
            pr_number=pr_number,
            model=fixer_model,
            max_threads_per_pass=settings.max_threads_per_pass,
            provider=settings.fixer_provider,
            findings=review.comments,
            expected_branch=review.head_branch,
            expected_head_sha=review.head_sha,
        )

        if changed_files == 0:
            print("Fixer made no changes. Stopping to avoid an unproductive loop.")
            return

        print(
            f"Fixer updated {changed_files} file(s). "
            "A new review will run next round."
        )

    print("Reached max rounds; human review is required.")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run the GitHub PR review/fix loop"
    )
    parser.add_argument(
        "--pr",
        type=int,
        default=int(os.getenv("TEST_PR_NUMBER", "0")),
    )
    parser.add_argument("--repo", default=os.getenv("TEST_REPO_FULL_NAME"))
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
    main()
