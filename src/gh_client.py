# src/gh_client.py
import os
from pathlib import Path
from github import Auth, Github
from .git_ops import run_git

import requests

GRAPHQL_URL = "https://api.github.com/graphql"

RESOLVE_REVIEW_THREAD_MUTATION = """
mutation ResolveReviewThread($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) {
    thread {
      id
      isResolved
    }
  }
}
"""


def resolve_review_thread(thread_id: str, token: str | None = None) -> bool:
    gh_token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not gh_token:
        raise RuntimeError("Missing GITHUB_TOKEN or GH_TOKEN for GraphQL resolveReviewThread.")

    response = requests.post(
        GRAPHQL_URL,
        headers={
            "Authorization": f"Bearer {gh_token}",
            "Content-Type": "application/json",
        },
        json={
            "query": RESOLVE_REVIEW_THREAD_MUTATION,
            "variables": {"threadId": thread_id},
        },
        timeout=30.0,
    )
    response.raise_for_status()
    payload = response.json()

    if payload.get("errors"):
        print(f"[fixer] Failed to resolve thread {thread_id}: {payload['errors']}")
        return False

    thread_data = (
        payload.get("data", {})
        .get("resolveReviewThread", {})
        .get("thread", {})
    )
    return bool(thread_data.get("isResolved"))


def _run_graphql(query: str, variables: dict) -> dict:
    resp = requests.post(
        GRAPHQL_URL,
        json={"query": query, "variables": variables},
        headers={
            "Authorization": f"Bearer {_get_github_token()}",
            "Content-Type": "application/json",
        },
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "errors" in payload:
        raise RuntimeError(f"GraphQL error: {payload['errors']}")
    return payload["data"]


def fetch_unresolved_threads(owner: str, repo: str, pr_number: int) -> list[dict]:
    query = """
    query($owner: String!, $repo: String!, $number: Int!) {
      repository(owner: $owner, name: $repo) {
        pullRequest(number: $number) {
          reviewThreads(first: 100) {
            nodes {
              id
              isResolved
              path
              line
              comments(first: 50) {
                nodes {
                  id
                  body
                  author { login }
                }
              }
            }
          }
        }
      }
    }
    """
    data = _run_graphql(query, {"owner": owner, "repo": repo, "number": pr_number})
    threads = data["repository"]["pullRequest"]["reviewThreads"]["nodes"]
    return [t for t in threads if not t["isResolved"]]


def reply_to_thread(thread_id: str, body: str) -> None:
    mutation = """
    mutation($threadId: ID!, $body: String!) {
      addPullRequestReviewThreadReply(input: {
        pullRequestReviewThreadId: $threadId,
        body: $body
      }) {
        comment { id }
      }
    }
    """
    _run_graphql(mutation, {"threadId": thread_id, "body": body})


def push_fix_and_reply(
    repo_path: Path,
    thread_id: str,
    commit_message: str,
    reply_text: str,
) -> str:
    run_git(["add", "."], repo_path)
    run_git(["commit", "-m", commit_message], repo_path)
    run_git(["push"], repo_path)
    sha = run_git(["rev-parse", "--short", "HEAD"], repo_path)
    reply_to_thread(thread_id, f"{reply_text} (fixed in `{sha}`)")
    return sha

def get_pr_diff_summary(repo_full_name: str, pr_number: int) -> tuple[str, list[dict]]:
    gh = Github(auth=Auth.Token(_get_github_token()))
    repo = gh.get_repo(repo_full_name)
    pr = repo.get_pull(pr_number)
    head_sha = pr.head.sha

    files_data = []
    for f in pr.get_files():
        files_data.append({
            "filename": f.filename,
            "status": f.status,
            "patch": f.patch or "",
        })
    return head_sha, files_data


def post_review_comments(
    repo_full_name: str,
    pr_number: int,
    commit_sha: str,
    summary_body: str,
    line_comments: list[dict],
) -> None:
    """
    line_comments items: {"path": str, "line": int, "body": str}
    """
    gh = Github(auth=Auth.Token(_get_github_token()))
    repo = gh.get_repo(repo_full_name)
    pr = repo.get_pull(pr_number)
    commit = repo.get_commit(commit_sha)

    formatted_comments = [
        {
            "path": c["path"],
            "line": c["line"],
            "side": "RIGHT",
            "body": c["body"],
        }
        for c in line_comments
    ]

    pr.create_review(
        commit=commit,
        body=summary_body,
        event="COMMENT",
        comments=formatted_comments,
    )

def _get_github_token() -> str:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is not set in environment or .env")
    return token


def raise_pr(
    repo_path: Path,
    repo_full_name: str,
    branch_name: str,
    title: str,
    body: str,
    base_branch: str = "main",
) -> int:
    run_git(["checkout", base_branch], repo_path)
    run_git(["pull", "origin", base_branch], repo_path)
    run_git(["checkout", "-B", branch_name], repo_path)

    target = repo_path / "hello_agent.py"
    target.write_text("def greet(name: str) -> str:\n    return f'Hello, {name}'\n")

    run_git(["add", "."], repo_path)
    run_git(["commit", "-m", title], repo_path)
    run_git(["push", "-u", "origin", branch_name], repo_path)

    gh = Github(auth=Auth.Token(_get_github_token()))
    repo = gh.get_repo(repo_full_name)
    pr = repo.create_pull(title=title, body=body, head=branch_name, base=base_branch)
    return pr.number


# if __name__ == "__main__":
#     from dotenv import load_dotenv
#
#     load_dotenv()
#     raw_path = os.environ.get("TEST_REPO_PATH")
#     repo_full_name = os.environ.get("TEST_REPO_FULL_NAME")
#     base_branch = os.environ.get("TEST_BASE_BRANCH", "main")
#
#     if not raw_path or not repo_full_name:
#         raise RuntimeError("Set TEST_REPO_PATH and TEST_REPO_FULL_NAME in .env")
#
#     repo_path = Path(raw_path).expanduser().resolve()
#     if not repo_path.is_dir():
#         raise FileNotFoundError(f"Local repo path does not exist: {repo_path}")
#
#     pr_num = raise_pr(
#         repo_path=repo_path,
#         repo_full_name=repo_full_name,
#         branch_name="feat/agent-pr-test",
#         title="Test automated PR from Python",
#         body="Verifying Stage 1 branch, push, and PR creation.",
#         base_branch=base_branch,
#     )
#     print(f"Created PR #{pr_num}")

# if __name__ == "__main__":
#     from dotenv import load_dotenv
#
#     load_dotenv()
#
#     repo_full_name = os.environ["TEST_REPO_FULL_NAME"]
#     pr_number = 1
#
#     head_sha, files = get_pr_diff_summary(repo_full_name, pr_number)
#     print("Head SHA:", head_sha)
#     for f in files:
#         print(f"--- {f['filename']} ({f['status']}) ---\n{f['patch']}")
#
#     post_review_comments(
#         repo_full_name=repo_full_name,
#         pr_number=pr_number,
#         commit_sha=head_sha,
#         summary_body="Initial automated review pass on PR #1.",
#         line_comments=[
#             {
#                 "path": "hello_agent.py",
#                 "line": 2,
#                 "body": "Consider handling empty or whitespace-only `name` values.",
#             }
#         ],
#     )
#     print(f"Posted review on PR #{pr_number}")


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    raw_path = os.environ["TEST_REPO_PATH"]
    repo_full_name = os.environ["TEST_REPO_FULL_NAME"]
    owner, repo_name = repo_full_name.split("/", 1)
    repo_path = Path(raw_path).expanduser().resolve()
    pr_number = 1

    threads = fetch_unresolved_threads(owner, repo_name, pr_number)
    print(f"Found {len(threads)} unresolved thread(s)")
    for t in threads:
        latest = t["comments"]["nodes"][-1]["body"] if t["comments"]["nodes"] else ""
        print(f"- {t['id']} on {t['path']}:{t['line']} -> {latest}")

    if threads:
        target_file = repo_path / "hello_agent.py"
        target_file.write_text(
            "def greet(name: str) -> str:\n"
            "    cleaned = name.strip()\n"
            "    return f'Hello, {cleaned or \"there\"}'\n"
        )
        sha = push_fix_and_reply(
            repo_path=repo_path,
            thread_id=threads[0]["id"],
            commit_message="Handle empty/whitespace names in greet()",
            reply_text="Trimmed whitespace and fell back to 'there' for blank names.",
        )
        print(f"Pushed fix and replied with commit {sha}")
