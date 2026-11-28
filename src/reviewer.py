import os
from .gh_client import get_pr_diff_summary, post_review_comments
from .llm_client import generate_structured
from .schemas import ReviewResult

REVIEWER_SYSTEM = """
You are an independent, thorough code reviewer.
Review only the provided PR diff. Focus on correctness bugs, edge cases,
security issues, and missing tests. Ignore minor formatting nitpicks.
Only include inline line comments when you have a concrete line number in the new code.

Always return a JSON object with ALL of these keys:
- "summary": concise non-empty string summarizing your review findings
- "approve": boolean (true if the changes are acceptable, false if changes are needed)
- "comments": list of objects, each having "path" (string), "line" (integer >= 1), "severity" ("CRITICAL" | "MAJOR" | "NIT"), and "body" (non-empty string). Use [] if there are no inline comments.
"""


def run_review(repo_full_name: str, pr_number: int, model: str | None = None) -> ReviewResult:
    model = model or os.environ.get("REVIEWER_MODEL", "gpt-4o-mini")
    head_sha, files = get_pr_diff_summary(repo_full_name, pr_number)

    diff_text = "\n\n".join(
        f"File: {f['filename']} ({f['status']})\n```diff\n{f['patch']}\n```"
        for f in files
        if f["patch"]
    )

    result = generate_structured(
        provider="openrouter",
        model=model,
        system_prompt=REVIEWER_SYSTEM,
        user_prompt=f"PR #{pr_number} diff:\n\n{diff_text}",
        schema=ReviewResult,
    )

    line_comments = [
        {
            "path": c.path,
            "line": c.line,
            "body": f"**[{c.severity}]** {c.body}",
        }
        for c in result.comments
    ]

    post_review_comments(
        repo_full_name=repo_full_name,
        pr_number=pr_number,
        commit_sha=head_sha,
        summary_body=result.summary,
        line_comments=line_comments,
    )
    return result


if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Run OpenRouter code review on a PR")
    parser.add_argument("--pr", type=int, default=1, help="Pull request number")
    parser.add_argument("--repo", default=os.environ.get("TEST_REPO_FULL_NAME"), help="owner/repo")
    parser.add_argument("--model", default=os.environ.get("REVIEWER_MODEL"), help="OpenRouter model")
    args = parser.parse_args()

    if not args.repo:
        raise RuntimeError("Pass --repo or set TEST_REPO_FULL_NAME in .env")

    res = run_review(repo_full_name=args.repo, pr_number=args.pr, model=args.model)
    print("Summary:", res.summary)
    print("Approve:", res.approve)
    print("Inline comments posted:", len(res.comments))