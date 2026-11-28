import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from .fixer import run_fix_pass
from .gh_client import fetch_unresolved_threads
from .reviewer import run_review


def run_pr_loop(
    repo_path: Path,
    repo_full_name: str,
    pr_number: int,
    max_rounds: int = 3,
    reviewer_model: str | None = None,
    fixer_model: str | None = None,
) -> None:
    owner, repo_name = repo_full_name.split("/", 1)

    for round_num in range(1, max_rounds + 1):
        print(f"\n=== Round {round_num}/{max_rounds}: Reviewing PR #{pr_number} ===")
        review = run_review(
            repo_full_name=repo_full_name,
            pr_number=pr_number,
            model=reviewer_model,
        )
        print(f"Approve={review.approve} | Comments={len(review.comments)}")

        unresolved_threads = fetch_unresolved_threads(owner, repo_name, pr_number)

        if review.approve and not review.comments and not unresolved_threads:
            print("PR approved with no open review comments or unresolved threads. Stopping loop.")
            return

        if unresolved_threads:
            print(f"Found {len(unresolved_threads)} unresolved thread(s) on GitHub.")

        print(f"=== Round {round_num}/{max_rounds}: Fixing feedback on PR #{pr_number} ===")
        fixed_count = run_fix_pass(
            repo_path=repo_path,
            repo_full_name=repo_full_name,
            pr_number=pr_number,
            model=fixer_model,
        )
        print(f"Addressed {fixed_count} thread(s)")

        if fixed_count == 0:
            print("No unresolved threads to fix. Stopping loop.")
            return

    print(f"Reached max_rounds ({max_rounds}).")


if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run automated PR review + fix loop")
    parser.add_argument("--pr", type=int, required=True, help="Pull request number")
    parser.add_argument("--max-rounds", type=int, default=3, help="Maximum review-fix cycles")
    args = parser.parse_args()

    raw_path = os.environ.get("TEST_REPO_PATH")
    repo_full_name = os.environ.get("TEST_REPO_FULL_NAME")
    if not raw_path or not repo_full_name:
        raise RuntimeError("Set TEST_REPO_PATH and TEST_REPO_FULL_NAME in .env")

    run_pr_loop(
        repo_path=Path(raw_path).expanduser().resolve(),
        repo_full_name=repo_full_name,
        pr_number=args.pr,
        max_rounds=args.max_rounds,
    )