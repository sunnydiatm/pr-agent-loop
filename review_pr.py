
import json
from dotenv import load_dotenv

from src.pr_agent.config import Settings
from src.pr_agent.llm_client import readable_llm_errors
from src.pr_agent.reviewer import run_review


def main():
    load_dotenv()

    settings = Settings.from_env()
    settings.validate_for_runtime()

    repo = "sunnydiatm/pr-bot-playground"
    pr_number = 1

    print(f"Reviewing {repo} PR #{pr_number}")
    print(f"Reviewer provider: {settings.reviewer_provider}")
    print(f"Reviewer model: {settings.reviewer_model}")
    print("Publishing: DISABLED")
    print("-" * 60)

    result = run_review(
        repo_full_name=repo,
        pr_number=pr_number,
        model=settings.reviewer_model,
        provider=settings.reviewer_provider,
        publish=False,
    )

    print("\nREVIEW RESULT")
    print("=" * 60)

    print(json.dumps(
        result.model_dump(),
        indent=2,
    ))

    print("\nPR METADATA")
    print("=" * 60)
    print(f"Branch: {result.head_branch}")
    print(f"Commit SHA: {result.head_sha}")

    print("\nFINDINGS")
    print("=" * 60)

    if not result.comments:
        print("No actionable findings.")
    else:
        for index, finding in enumerate(result.comments, start=1):
            print(f"\nFinding #{index}")
            print(f"Severity: {finding.severity}")
            print(f"File: {finding.path}")
            print(f"Line: {finding.line}")
            print(f"Comment: {finding.body}")


if __name__ == "__main__":
    with readable_llm_errors():
        main()
