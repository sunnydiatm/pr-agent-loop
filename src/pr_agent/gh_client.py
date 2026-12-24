from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import requests
from github import Github, GithubException

from .repository_context import is_source_file

DEFAULT_API_URL = "https://api.github.com"

# Git's well-known object ID for a zero-byte file.
EMPTY_BLOB_SHA = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"

STATUS_CONTEXT = "pr-agent/review"

# Reviewed commits to check when looking for one that passed.
MAX_PASSED_LOOKUPS = 5


class RepositoryTreeTruncatedError(RuntimeError):
    """GitHub could not return the repository's complete file list."""


def _token() -> str:
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if not token:
        raise ValueError("Set GITHUB_TOKEN (or GH_TOKEN)")
    return token


def _api_url() -> str:
    """Return the REST address, which GitHub Actions sets by itself.

    The token is sent there, so refuse anything that is not clearly an API.
    """
    url = (os.getenv("GITHUB_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or not (
            parts.path == "/api/v3"
            or (parts.path == "" and parts.hostname.startswith("api."))
        )
    ):
        raise ValueError(
            "GITHUB_API_URL must look like https://github.example.com/api/v3 "
            f"for GitHub Enterprise Server, or be {DEFAULT_API_URL}"
        )
    return url


def _graphql_url() -> str:
    # Enterprise Server uses /api/v3 for REST but /api/graphql for GraphQL.
    return _api_url().removesuffix("/v3") + "/graphql"


def _github() -> Github:
    return Github(_token(), base_url=_api_url(), timeout=30)


def get_authenticated_user_login() -> str:
    """Return the login of the GitHub account used by this agent."""
    try:
        login = _github().get_user().login
    except GithubException as exc:
        # GitHub App and Actions tokens may not call the /user endpoint.
        if exc.status != 403:
            raise
        login = _graphql("query { viewer { login } }", {})["viewer"]["login"]
    if not login:
        raise RuntimeError("Unable to determine authenticated GitHub user")
    return login


def normalize_login(login: str) -> str:
    """GitHub reports the same app both as "name" and as "name[bot]"."""
    return login.casefold().removesuffix("[bot]")


def _graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(
        _graphql_url(),
        headers={"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json"},
        json={"query": query, "variables": variables},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise RuntimeError(f"GitHub GraphQL error: {payload['errors']}")
    return payload["data"]


def get_pr_diff_summary(
    owner: str,
    repo_name: str,
    pr_number: int,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Return PR head branch, head SHA, and files from a consistent PR state."""

    repository = _github().get_repo(f"{owner}/{repo_name}")
    pr = repository.get_pull(pr_number)

    head_branch = pr.head.ref
    head_sha = pr.head.sha
    base_sha = pr.base.sha

    files = []
    for item in pr.get_files():
        entry = {
            "filename": item.filename,
            "status": item.status,
            "patch": item.patch or "",
        }
        # An empty file has no patch because there is nothing to review,
        # unlike a binary or oversized file whose patch GitHub omits.
        if item.status in {"added", "removed"} and item.sha == EMPTY_BLOB_SHA:
            entry["empty"] = True
        if item.status == "renamed":
            entry["previous_filename"] = item.previous_filename
            entry["pure_rename"] = not item.patch and item.changes == 0
        files.append(entry)

    # Confirm the PR did not change while its file list was being retrieved.
    latest_pr = repository.get_pull(pr_number)

    if (
        latest_pr.head.sha != head_sha
        or latest_pr.base.sha != base_sha
    ):
        raise RuntimeError(
            "Pull request changed while retrieving its diff. "
            "Please run the review again."
        )

    return head_branch, head_sha, files


def get_file_contents(
    owner: str,
    repo_name: str,
    path: str,
    ref: str,
) -> str:
    """Return a text file's contents at a specific Git reference."""

    repository = _github().get_repo(
        f"{owner}/{repo_name}",
        lazy=True,  # Saves a request per file.
    )
    content = repository.get_contents(path, ref=ref)

    if isinstance(content, list):
        raise ValueError(f"Expected a file but found a directory: {path}")

    if content.encoding != "base64":
        raise ValueError(
            f"Unsupported encoding for GitHub file: {path}"
        )

    return content.decoded_content.decode("utf-8")


def get_source_file_paths(
    owner: str,
    repo_name: str,
    ref: str,
) -> list[str]:
    """Return Python, JavaScript and TypeScript paths from a commit's complete Git tree."""

    repository = _github().get_repo(f"{owner}/{repo_name}")
    tree = repository.get_git_tree(ref, recursive=True)

    if tree.truncated:
        raise RepositoryTreeTruncatedError(
            "GitHub returned a truncated repository tree. "
            "Cannot safely complete reverse-dependency discovery."
        )

    return [
        item.path
        for item in tree.tree
        if item.type == "blob"
        and is_source_file(item.path)
    ]


def get_pr_head(
    owner: str,
    repo_name: str,
    pr_number: int,
) -> tuple[str, str]:
    """Return the current PR head branch and commit SHA."""

    pr = _github().get_repo(
        f"{owner}/{repo_name}"
    ).get_pull(pr_number)

    if pr.state == "closed":
        raise RuntimeError(
            "The pull request has been closed or merged. Refusing to continue."
        )

    return pr.head.ref, pr.head.sha


def get_pr_details(
    owner: str, repo_name: str, pr_number: int
) -> dict[str, Any]:
    """Return what the PR says about itself, its state, and its base commit."""

    pr = _github().get_repo(f"{owner}/{repo_name}").get_pull(pr_number)

    return {
        "title": pr.title or "",
        "body": pr.body or "",
        "state": "merged" if pr.merged else pr.state,
        "draft": pr.draft,
        "base_sha": pr.base.sha,
    }


def set_commit_status(
    owner: str,
    repo_name: str,
    sha: str,
    *,
    passed: bool,
    description: str,
) -> None:
    """Show the review's result as a check on the PR."""

    _github().get_repo(f"{owner}/{repo_name}").get_commit(sha).create_status(
        state="success" if passed else "failure",
        description=description[:140],  # GitHub's limit
        context=STATUS_CONTEXT,
    )


def find_passed_commit(
    owner: str, repo_name: str, pr_number: int, marker: str
) -> str | None:
    """Return the latest commit that this account reviewed and passed.

    Its status must end with `marker`, which identifies the review's settings.
    """
    login = normalize_login(get_authenticated_user_login())

    def is_own(user: Any) -> bool:
        return user is not None and normalize_login(user.login) == login

    repository = _github().get_repo(f"{owner}/{repo_name}")
    reviews = repository.get_pull(pr_number).get_reviews()
    # Oldest first, so the last mention of a commit is the one that counts.
    commits = [
        review.commit_id
        for review in reviews
        if review.commit_id and is_own(review.user)
    ]

    for sha in list(dict.fromkeys(reversed(commits)))[:MAX_PASSED_LOOKUPS]:
        # Newest first. Only the current status of a commit matters.
        status = next(
            (
                item
                for item in repository.get_commit(sha).get_statuses()
                if item.context == STATUS_CONTEXT
            ),
            None,
        )
        if (
            status is not None
            and status.state == "success"
            and is_own(status.creator)
            and (status.description or "").endswith(marker)
        ):
            return sha

    return None


def get_patches_at(
    owner: str, repo_name: str, base_sha: str, head_sha: str
) -> dict[str, tuple[str, str]]:
    """Return the status and patch of each file changed by an earlier commit."""
    comparison = _github().get_repo(f"{owner}/{repo_name}").compare(
        base_sha, head_sha
    )
    return {
        item.filename: (item.status, item.patch or "")
        for item in comparison.files
    }


def is_fork_pr(owner: str, repo_name: str, pr_number: int) -> bool:
    """Return whether the PR's head branch lives outside the base repository."""

    pr = _github().get_repo(f"{owner}/{repo_name}").get_pull(pr_number)

    # GitHub returns no head repository once a fork has been deleted.
    if pr.head.repo is None:
        return True

    return pr.head.repo.full_name != pr.base.repo.full_name


def post_review_comments(
    owner: str,
    repo_name: str,
    pr_number: int,
    body: str,
    comments: list[dict[str, Any]],
    *,
    event: str = "COMMENT",
    commit_id: str | None = None,
):
    github = _github()
    repo = github.get_repo(f"{owner}/{repo_name}")
    pr = repo.get_pull(pr_number)

    commit = repo.get_commit(commit_id) if commit_id else None

    return pr.create_review(
        commit=commit,
        body=body,
        event=event,
        comments=comments,  # Always pass a list, including []
    )


def fetch_unresolved_threads(
    owner: str,
    repo_name: str,
    pr_number: int,
    *,
    include_outdated: bool = False,
) -> list[dict[str, Any]]:
    """Fetch unresolved PR review threads.

    By default, outdated threads are excluded to preserve the existing
    behaviour. Historical reconciliation can explicitly include them.
    """

    query = """
    query($owner:String!, $name:String!, $number:Int!, $cursor:String) {
      repository(owner:$owner, name:$name) {
        pullRequest(number:$number) {
          reviewThreads(first:100, after:$cursor) {
            pageInfo { hasNextPage endCursor }
            nodes {
              id isResolved isOutdated path line
              comments(first:100) {
                nodes {
                  id body createdAt author { login }
                }
              }
            }
          }
        }
      }
    }
    """

    cursor = None
    output: list[dict[str, Any]] = []

    while True:
        data = _graphql(
            query,
            {
                "owner": owner,
                "name": repo_name,
                "number": pr_number,
                "cursor": cursor,
            },
        )

        pr = data["repository"]["pullRequest"]

        if pr is None:
            raise ValueError(
                f"Pull request not found: {owner}/{repo_name}#{pr_number}"
            )

        connection = pr["reviewThreads"]

        output.extend(
            node
            for node in connection["nodes"]
            if not node["isResolved"]
            and (include_outdated or not node["isOutdated"])
        )

        page = connection["pageInfo"]

        if not page["hasNextPage"]:
            return output

        cursor = page["endCursor"]



def fetch_review_thread(thread_id: str) -> dict[str, Any] | None:
    """Fetch the latest state of one GitHub PR review thread."""

    query = """
    query($threadId: ID!) {
      node(id: $threadId) {
        ... on PullRequestReviewThread {
          id
          isResolved
          isOutdated
          path
          comments(first: 1) {
            nodes {
              id
              body
              author { login }
            }
          }
        }
      }
    }
    """

    data = _graphql(query, {"threadId": thread_id})
    return data.get("node")


def reply_to_thread(thread_id: str, body: str) -> str:
    mutation = """
    mutation($threadId:ID!, $body:String!) {
      addPullRequestReviewThreadReply(input:{pullRequestReviewThreadId:$threadId, body:$body}) {
        comment { id }
      }
    }
    """
    data = _graphql(mutation, {"threadId": thread_id, "body": body})
    return data["addPullRequestReviewThreadReply"]["comment"]["id"]


def resolve_review_thread(thread_id: str) -> bool:
    mutation = """
    mutation($threadId:ID!) {
      resolveReviewThread(input:{threadId:$threadId}) {
        thread { isResolved }
      }
    }
    """
    data = _graphql(mutation, {"threadId": thread_id})
    return bool(data["resolveReviewThread"]["thread"]["isResolved"])
