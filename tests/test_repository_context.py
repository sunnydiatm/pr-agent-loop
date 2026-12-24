import pytest

from src.pr_agent.repository_context import (
    build_repository_context,
    format_repository_context,
    is_source_file,
)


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

    def fake_list_source_files(owner, repo, ref):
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
        list_source_files=fake_list_source_files,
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

    def fake_list_source_files(owner, repo, ref):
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
        list_source_files=fake_list_source_files,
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


def js_context(files, changed, **options):
    """Build context from a dict of files, recording what was requested."""
    js_context.fetched = []

    def fetch(owner, repo, path, ref):
        js_context.fetched.append(path)
        if path not in files:
            raise FakeNotFoundError(path)
        return files[path]

    return build_repository_context(
        "owner",
        "repo",
        changed,
        "abc123",
        fetch_file=fetch,
        list_source_files=lambda *args: sorted(files),
        **options,
    )


def test_typescript_imports_callers_and_tests_are_found():
    files = {
        "src/price.ts": "import { tax } from './tax.js';\nexport * from \"./money\";",
        "src/tax.ts": "export const tax = 1;",
        "src/money/index.ts": "export const money = 1;",
        "src/price.test.ts": "import { price } from './price';",
        "src/cart.tsx": "const price = await import('./price');",
        "lib/old.js": "const { price } = require('../src/price');",
        "src/unrelated.ts": "import React from 'react';",
        "tool.py": "import price",
    }

    context = js_context(files, [{"filename": "src/price.ts", "status": "modified"}])

    assert set(context) == set(files) - {"src/unrelated.ts", "tool.py"}
    # Nothing that does not exist was requested, nor the other language.
    assert set(js_context.fetched) <= set(files) - {"tool.py"}


def test_importers_of_a_renamed_javascript_file_are_found():
    files = {
        "src/new.js": "export const a = 1;",
        "src/user.js": "import { a } from './old';",
    }
    renamed = {
        "filename": "src/new.js",
        "previous_filename": "src/old.js",
        "status": "renamed",
    }

    assert "src/user.js" in js_context(files, [renamed])


def test_javascript_paths_are_not_guessed_without_a_file_list():
    fetched = []

    def fetch(owner, repo, path, ref):
        fetched.append(path)
        return "import './b'"

    build_repository_context(
        "owner",
        "repo",
        [{"filename": "a.js", "status": "modified"}],
        "abc123",
        fetch_file=fetch,
        list_source_files=lambda *args: [],
    )

    assert fetched == ["a.js"]


def test_python_change_does_not_scan_javascript():
    files = {"app.py": "x = 1", "web/a.js": "import './b'", "main.py": "import app"}

    context = js_context(files, [{"filename": "app.py", "status": "modified"}])

    assert set(context) == {"app.py", "main.py"}
    assert "web/a.js" not in js_context.fetched


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("a.py", True),
        ("src/a.tsx", True),
        ("node_modules/x/a.js", False),
        ("dist/a.js", False),
        ("a.min.js", False),
        (".eslintrc.js", False),
        ("a.go", False),
    ],
)
def test_source_files_exclude_built_code(path, expected):
    assert is_source_file(path) is expected


def test_context_names_the_language_of_each_file():
    text = format_repository_context({"a.py": "1", "b.ts": "2", "c.js": "3"})

    assert "```python\n1" in text
    assert "```typescript\n2" in text
    assert "```javascript\n3" in text
