import pytest

from src.pr_agent.repository_context import build_repository_context


class FakeNotFoundError(Exception):
    status = 404

def test_discovers_relative_imports_and_related_tests():
    files = {
        "src/app/service.py": (
            "from .helpers import normalize\n"
            "def greet(name):\n"
            "    return normalize(name)\n"
        ),
        "src/app/helpers.py": (
            "def normalize(value):\n"
            "    return value.strip()\n"
        ),
        "tests/test_service.py": (
            "from src.app.service import greet\n"
            "def test_greet():\n"
            "    assert greet(' Bob ') == 'Bob'\n"
        ),
    }
    fetched = []

    def fake_fetch(owner, repo, path, ref):
        fetched.append((path, ref))
        if path not in files:
            raise FakeNotFoundError(f"File not found: {path}")
        return files[path]

    context = build_repository_context(
        "owner",
        "repo",
        [
            {
                "filename": "src/app/service.py",
                "status": "modified",
            }
        ],
        "abc123",
        fetch_file=fake_fetch,
    )

    assert "src/app/service.py" in context
    assert "src/app/helpers.py" in context
    assert "tests/test_service.py" in context

    assert all(ref == "abc123" for _, ref in fetched)


def test_context_respects_file_limit():
    files = {
        "src/example.py": "value = 1\n",
        "tests/test_example.py": "value = 2\n",
    }

    def fake_fetch(owner, repo, path, ref):
        if path not in files:
            raise ValueError("Not found")
        return files[path]

    context = build_repository_context(
        "owner",
        "repo",
        [
            {
                "filename": "src/example.py",
                "status": "modified",
            }
        ],
        "abc123",
        fetch_file=fake_fetch,
        max_files=1,
    )

    assert len(context) == 1


def test_context_respects_character_limit():
    def fake_fetch(owner, repo, path, ref):
        return "x" * 100

    context = build_repository_context(
        "owner",
        "repo",
        [
            {
                "filename": "src/example.py",
                "status": "modified",
            }
        ],
        "abc123",
        fetch_file=fake_fetch,
        max_chars=50,
    )

    assert context == {}


def test_discovers_reverse_dependencies_and_their_tests():
    files = {
        "src/app/service.py": (
            "def calculate_price(amount):\n"
            "    return amount * 2\n"
        ),
        "src/app/checkout.py": (
            "from src.app.service import calculate_price\n"
            "\n"
            "def checkout(amount):\n"
            "    return calculate_price(amount)\n"
        ),
        "tests/test_checkout.py": (
            "from src.app.checkout import checkout\n"
            "\n"
            "def test_checkout():\n"
            "    assert checkout(10) == 20\n"
        ),
    }

    fetched = []

    def fake_fetch(owner, repo, path, ref):
        assert ref == "abc123"
        fetched.append(path)

        if path not in files:
            raise FakeNotFoundError(f"Not found: {path}")

        return files[path]

    def fake_list_python_files(owner, repo, ref):
        assert ref == "abc123"
        return [
            "src/app/checkout.py",
            "src/app/service.py",
        ]

    context = build_repository_context(
        "owner",
        "repo",
        [
            {
                "filename": "src/app/service.py",
                "status": "modified",
            }
        ],
        "abc123",
        fetch_file=fake_fetch,
        list_python_files=fake_list_python_files,
    )

    assert "src/app/service.py" in context
    assert "src/app/checkout.py" in context
    assert "tests/test_checkout.py" in context
    assert "calculate_price" in context["src/app/checkout.py"]


def test_reverse_dependency_scan_respects_scan_limit():
    fetched = []

    def fake_fetch(owner, repo, path, ref):
        fetched.append(path)

        if path == "src/service.py":
            return "def run(): pass\n"

        return "import unrelated_module\n"

    def fake_list_python_files(owner, repo, ref):
        return [
            "src/first.py",
            "src/second.py",
            "src/third.py",
            "src/service.py",
        ]

    build_repository_context(
        "owner",
        "repo",
        [
            {
                "filename": "src/service.py",
                "status": "modified",
            }
        ],
        "abc123",
        fetch_file=fake_fetch,
        list_python_files=fake_list_python_files,
        reverse_scan_limit=2,
    )

    assert "src/first.py" in fetched
    assert "src/second.py" in fetched
    assert "src/third.py" not in fetched

def test_repository_context_does_not_swallow_value_errors():
    def fake_fetch(owner, repo, path, ref):
        raise ValueError("Unsupported encoding")

    with pytest.raises(ValueError, match="Unsupported encoding"):
        build_repository_context(
            "owner",
            "repo",
            [{"filename": "src/app/service.py", "status": "modified"}],
            "abc123",
            fetch_file=fake_fetch,
        )
