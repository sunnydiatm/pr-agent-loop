
from unittest.mock import Mock

import pytest

from src.pr_agent import gh_client


@pytest.fixture(autouse=True)
def default_api_url(monkeypatch):
    # GitHub Actions sets this, so tests must not depend on it.
    monkeypatch.delenv("GITHUB_API_URL", raising=False)


@pytest.mark.parametrize(
    ("api", "graphql"),
    [
        ("", "https://api.github.com/graphql"),
        ("https://api.github.com/", "https://api.github.com/graphql"),
        (
            "https://github.example.com/api/v3",
            "https://github.example.com/api/graphql",
        ),
        ("https://api.example.ghe.com", "https://api.example.ghe.com/graphql"),
    ],
)
def test_graphql_address_follows_the_api_address(monkeypatch, api, graphql):
    monkeypatch.setenv("GITHUB_API_URL", api)

    assert gh_client._graphql_url() == graphql


@pytest.mark.parametrize(
    "url",
    [
        "http://github.example.com/api/v3",
        "https://github.example.com",
        "https://user@github.example.com/api/v3",
        "https://github.example.com/api/v3?x=1",
        "github.example.com/api/v3",
    ],
)
def test_unusable_api_address_is_rejected(monkeypatch, url):
    monkeypatch.setenv("GITHUB_API_URL", url)

    with pytest.raises(ValueError, match="GITHUB_API_URL"):
        gh_client._api_url()


def test_token_uses_github_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "primary-token")
    monkeypatch.setenv("GH_TOKEN", "fallback-token")

    assert gh_client._token() == "primary-token"


def test_token_falls_back_to_gh_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GH_TOKEN", "fallback-token")

    assert gh_client._token() == "fallback-token"


def test_token_raises_when_missing(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    with pytest.raises(ValueError, match="GITHUB_TOKEN"):
        gh_client._token()


def test_github_client_uses_token_and_timeout(monkeypatch):
    captured = {}

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def fake_github(token, base_url, timeout):
        captured["token"] = token
        captured["base_url"] = base_url
        captured["timeout"] = timeout
        return "fake-github"

    monkeypatch.setattr(gh_client, "Github", fake_github)

    result = gh_client._github()

    assert result == "fake-github"
    assert captured == {
        "token": "test-token",
        "base_url": "https://api.github.com",
        "timeout": 30,
    }


def test_graphql_posts_expected_request(monkeypatch):
    captured = {}

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    response = Mock()
    response.json.return_value = {"data": {"result": "success"}}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return response

    monkeypatch.setattr(gh_client.requests, "post", fake_post)

    result = gh_client._graphql(
        "query { viewer { login } }",
        {"example": "value"},
    )

    assert result == {"result": "success"}
    assert captured["url"] == "https://api.github.com/graphql"
    assert captured["headers"] == {
        "Authorization": "Bearer test-token",
        "Accept": "application/vnd.github+json",
    }
    assert captured["json"] == {
        "query": "query { viewer { login } }",
        "variables": {"example": "value"},
    }
    assert captured["timeout"] == 30

    response.raise_for_status.assert_called_once()


def test_graphql_raises_when_github_returns_errors(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    response = Mock()
    response.json.return_value = {
        "errors": [{"message": "Permission denied"}],
    }

    monkeypatch.setattr(
        gh_client.requests,
        "post",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(RuntimeError, match="GitHub GraphQL error"):
        gh_client._graphql("query", {})


def test_graphql_propagates_http_errors(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    response = Mock()
    response.raise_for_status.side_effect = (
        gh_client.requests.HTTPError("HTTP 403")
    )

    monkeypatch.setattr(
        gh_client.requests,
        "post",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(gh_client.requests.HTTPError):
        gh_client._graphql("query", {})


def test_get_pr_diff_summary_returns_head_sha_and_files(monkeypatch):
    file_one = Mock()
    file_one.filename = "src/example.py"
    file_one.status = "modified"
    file_one.patch = "@@ -1 +1 @@\n-old\n+new"

    file_two = Mock()
    file_two.filename = "README.md"
    file_two.status = "added"
    file_two.patch = None

    pull_request = Mock()
    pull_request.base.ref = "main"
    pull_request.base.sha = "base123"
    pull_request.head.ref = "feat/agent-pr-test"
    pull_request.head.sha = "abc123"
    pull_request.get_files.return_value = [file_one, file_two]

    repository = Mock()
    repository.get_pull.return_value = pull_request

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    branch, sha, files = gh_client.get_pr_diff_summary(
        "owner",
        "repo",
        42,
    )

    assert sha == "abc123"
    assert files == [
        {
            "filename": "src/example.py",
            "status": "modified",
            "patch": "@@ -1 +1 @@\n-old\n+new",
        },
        {
            "filename": "README.md",
            "status": "added",
            "patch": "",
        },
    ]
    assert branch == "feat/agent-pr-test"
    assert sha == "abc123"

    github.get_repo.assert_called_once_with("owner/repo")
    assert repository.get_pull.call_count == 2
    repository.get_pull.assert_any_call(42)


def test_post_review_comments_with_commit(monkeypatch):
    commit = Mock()
    review = Mock()

    pull_request = Mock()
    pull_request.create_review.return_value = review

    repository = Mock()
    repository.get_pull.return_value = pull_request
    repository.get_commit.return_value = commit

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    comments = [
        {
            "path": "src/example.py",
            "line": 2,
            "side": "RIGHT",
            "body": "Potential issue",
        }
    ]

    result = gh_client.post_review_comments(
        "owner",
        "repo",
        42,
        "Review summary",
        comments,
        event="COMMENT",
        commit_id="abc123",
    )

    assert result is review

    repository.get_commit.assert_called_once_with("abc123")
    pull_request.create_review.assert_called_once_with(
        commit=commit,
        body="Review summary",
        event="COMMENT",
        comments=comments,
    )


def test_post_review_comments_without_commit(monkeypatch):
    pull_request = Mock()
    repository = Mock()
    repository.get_pull.return_value = pull_request

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    gh_client.post_review_comments(
        "owner",
        "repo",
        42,
        "No findings",
        [],
    )

    repository.get_commit.assert_not_called()

    pull_request.create_review.assert_called_once_with(
        commit=None,
        body="No findings",
        event="COMMENT",
        comments=[],
    )


def test_fetch_unresolved_threads_returns_unresolved_only(monkeypatch):
    unresolved = {
        "id": "thread-1",
        "isResolved": False,
        "path": "src/example.py",
        "line": 10,
        "comments": {"nodes": []},
        "isOutdated": False,
    }

    resolved = {
        "id": "thread-2",
        "isResolved": True,
        "path": "src/other.py",
        "line": 20,
        "comments": {"nodes": []},
        "isOutdated": False,
    }

    outdated = {
        "id": "thread-3",
        "isResolved": False,
        "isOutdated": True,
        "path": "src/old.py",
        "line": 30,
        "comments": {"nodes": []},
    }

    def fake_graphql(query, variables):
        assert variables == {
            "owner": "owner",
            "name": "repo",
            "number": 42,
            "cursor": None,
        }

        return {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [unresolved, resolved, outdated],
                        "pageInfo": {
                            "hasNextPage": False,
                            "endCursor": None,
                        },
                    }
                }
            }
        }

    monkeypatch.setattr(
        gh_client,
        "_graphql",
        fake_graphql,
    )

    result = gh_client.fetch_unresolved_threads(
        "owner",
        "repo",
        42,
    )

    assert result == [unresolved]


def test_fetch_unresolved_threads_handles_multiple_pages(monkeypatch):
    first_thread = {
        "id": "thread-1",
        "isResolved": False,
        "path": "src/one.py",
        "line": 5,
        "isOutdated": False,
    }

    second_thread = {
        "id": "thread-2",
        "isResolved": False,
        "path": "src/two.py",
        "line": 10,
        "isOutdated": False,
    }

    calls = []

    def fake_graphql(query, variables):
        calls.append(variables["cursor"])

        if variables["cursor"] is None:
            return {
                "repository": {
                    "pullRequest": {
                        "reviewThreads": {
                            "nodes": [first_thread],
                            "pageInfo": {
                                "hasNextPage": True,
                                "endCursor": "cursor-1",
                            },
                        }
                    }
                }
            }

        assert variables["cursor"] == "cursor-1"

        return {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [second_thread],
                        "pageInfo": {
                            "hasNextPage": False,
                            "endCursor": None,
                        },
                    }
                }
            }
        }

    monkeypatch.setattr(
        gh_client,
        "_graphql",
        fake_graphql,
    )

    result = gh_client.fetch_unresolved_threads(
        "owner",
        "repo",
        42,
    )

    assert result == [first_thread, second_thread]
    assert calls == [None, "cursor-1"]


def test_fetch_unresolved_threads_raises_when_pr_missing(monkeypatch):
    monkeypatch.setattr(
        gh_client,
        "_graphql",
        lambda *args: {
            "repository": {
                "pullRequest": None,
            }
        },
    )

    with pytest.raises(ValueError, match="Pull request not found"):
        gh_client.fetch_unresolved_threads(
            "owner",
            "repo",
            42,
        )


def test_reply_to_thread_returns_comment_id(monkeypatch):
    captured = {}

    def fake_graphql(query, variables):
        captured["query"] = query
        captured["variables"] = variables

        return {
            "addPullRequestReviewThreadReply": {
                "comment": {
                    "id": "comment-123",
                }
            }
        }

    monkeypatch.setattr(
        gh_client,
        "_graphql",
        fake_graphql,
    )

    result = gh_client.reply_to_thread(
        "thread-123",
        "Fixed this issue.",
    )

    assert result == "comment-123"
    assert captured["variables"] == {
        "threadId": "thread-123",
        "body": "Fixed this issue.",
    }
    assert "addPullRequestReviewThreadReply" in captured["query"]


def test_resolve_review_thread_returns_true(monkeypatch):
    captured = {}

    def fake_graphql(query, variables):
        captured["query"] = query
        captured["variables"] = variables

        return {
            "resolveReviewThread": {
                "thread": {
                    "isResolved": True,
                }
            }
        }

    monkeypatch.setattr(
        gh_client,
        "_graphql",
        fake_graphql,
    )

    result = gh_client.resolve_review_thread("thread-123")

    assert result is True
    assert captured["variables"] == {
        "threadId": "thread-123",
    }
    assert "resolveReviewThread" in captured["query"]


def test_resolve_review_thread_returns_false_when_not_resolved(
    monkeypatch,
):
    monkeypatch.setattr(
        gh_client,
        "_graphql",
        lambda *args: {
            "resolveReviewThread": {
                "thread": {
                    "isResolved": False,
                }
            }
        },
    )

    result = gh_client.resolve_review_thread("thread-123")

    assert result is False

def test_get_file_contents_returns_decoded_content(monkeypatch):
    file_content = Mock()
    file_content.encoding = "base64"
    file_content.decoded_content = b"def greet(name):\n    return name\n"

    repository = Mock()
    repository.get_contents.return_value = file_content

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    result = gh_client.get_file_contents(
        "owner",
        "repo",
        "src/example.py",
        "abc123",
    )

    assert result == "def greet(name):\n    return name\n"
    repository.get_contents.assert_called_once_with(
        "src/example.py",
        ref="abc123",
    )


def test_get_file_contents_rejects_directory(monkeypatch):
    repository = Mock()
    repository.get_contents.return_value = []

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    with pytest.raises(ValueError, match="directory"):
        gh_client.get_file_contents(
            "owner",
            "repo",
            "src",
            "abc123",
        )


def test_get_file_contents_rejects_unsupported_encoding(monkeypatch):
    file_content = Mock()
    file_content.encoding = "none"

    repository = Mock()
    repository.get_contents.return_value = file_content

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    with pytest.raises(ValueError, match="Unsupported encoding"):
        gh_client.get_file_contents(
            "owner",
            "repo",
            "src/example.py",
            "abc123",
        )


def test_get_pr_diff_summary_rejects_pr_change_during_file_retrieval(
    monkeypatch,
):
    first_pr = Mock()
    first_pr.head.ref = "feature"
    first_pr.head.sha = "head123"
    first_pr.base.sha = "base123"
    first_pr.get_files.return_value = []

    changed_pr = Mock()
    changed_pr.head.ref = "feature"
    changed_pr.head.sha = "head456"
    changed_pr.base.sha = "base123"

    repository = Mock()
    repository.get_pull.side_effect = [first_pr, changed_pr]

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: github,
    )

    with pytest.raises(RuntimeError, match="changed while retrieving"):
        gh_client.get_pr_diff_summary("owner", "repo", 42)



def test_fetch_unresolved_threads_can_include_outdated(monkeypatch):
    current = {
        "id": "thread-current",
        "isResolved": False,
        "isOutdated": False,
        "path": "src/current.py",
        "line": 10,
        "comments": {"nodes": []},
    }

    outdated = {
        "id": "thread-outdated",
        "isResolved": False,
        "isOutdated": True,
        "path": "src/old.py",
        "line": None,
        "comments": {
            "nodes": [
                {
                    "id": "comment-1",
                    "body": "**[MAJOR]** Old finding",
                    "createdAt": "2026-12-01T10:00:00Z",
                    "author": {"login": "review-bot"},
                }
            ]
        },
    }

    resolved = {
        "id": "thread-resolved",
        "isResolved": True,
        "isOutdated": True,
        "path": "src/resolved.py",
        "line": None,
        "comments": {"nodes": []},
    }

    monkeypatch.setattr(
        gh_client,
        "_graphql",
        lambda *args: {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [current, outdated, resolved],
                        "pageInfo": {
                            "hasNextPage": False,
                            "endCursor": None,
                        },
                    }
                }
            }
        },
    )

    result = gh_client.fetch_unresolved_threads(
        "owner",
        "repo",
        42,
        include_outdated=True,
    )

    assert result == [current, outdated]
    assert result[1]["comments"]["nodes"][0]["author"]["login"] == "review-bot"


def test_get_authenticated_user_login(monkeypatch):
    fake_user = Mock()
    fake_user.login = "review-bot"

    fake_github = Mock()
    fake_github.get_user.return_value = fake_user

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: fake_github,
    )

    assert gh_client.get_authenticated_user_login() == "review-bot"
    fake_github.get_user.assert_called_once_with()


def test_get_authenticated_user_login_rejects_empty_login(monkeypatch):
    fake_user = Mock()
    fake_user.login = ""

    fake_github = Mock()
    fake_github.get_user.return_value = fake_user

    monkeypatch.setattr(
        gh_client,
        "_github",
        lambda: fake_github,
    )

    with pytest.raises(
        RuntimeError,
        match="Unable to determine authenticated GitHub user",
    ):
        gh_client.get_authenticated_user_login()


def test_get_python_file_paths_returns_python_files(monkeypatch):
    tree = Mock()
    tree.truncated = False
    tree.tree = [
        Mock(path="src/app.py", type="blob"),
        Mock(path="tests/test_app.py", type="blob"),
        Mock(path="README.md", type="blob"),
        Mock(path="src/package", type="tree"),
        Mock(path=".hidden/module.py", type="blob"),
    ]

    repository = Mock()
    repository.get_git_tree.return_value = tree

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(gh_client, "_github", lambda: github)

    result = gh_client.get_python_file_paths(
        "owner",
        "repo",
        "abc123",
    )

    assert result == [
        "src/app.py",
        "tests/test_app.py",
    ]

    repository.get_git_tree.assert_called_once_with(
        "abc123",
        recursive=True,
    )


def test_get_python_file_paths_rejects_truncated_tree(monkeypatch):
    tree = Mock()
    tree.truncated = True
    tree.tree = []

    repository = Mock()
    repository.get_git_tree.return_value = tree

    github = Mock()
    github.get_repo.return_value = repository

    monkeypatch.setattr(gh_client, "_github", lambda: github)

    with pytest.raises(RuntimeError, match="truncated"):
        gh_client.get_python_file_paths(
            "owner",
            "repo",
            "abc123",
        )
