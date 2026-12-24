import json
from types import SimpleNamespace

import pytest

from src.pr_agent import llm_client
from src.pr_agent.schemas import FixResult, ReviewResult
from src.pr_agent.secret_filter import (
    hide_restorably,
    hide_secrets,
    restore_secrets,
)
from src.pr_agent.utils.diff_utils import annotate_patch

# Built at run time so that secret scanners do not flag this file.
GITHUB = "ghp_" + "a1B2" * 9
OPENAI = "sk-" + "proj-" + "a1B2" * 8
KEY_BODY = "\n".join(["MIIEow" + "Ab3/" * 14] * 5)
PRIVATE_KEY = (
    "-----BEGIN RSA " + f"PRIVATE KEY-----\n{KEY_BODY}\n-----END RSA " + "PRIVATE KEY-----"
)


@pytest.mark.parametrize(
    "secret",
    [
        GITHUB,
        "github_pat_" + "a1B2_" * 12,
        "AKIA" + "ABCD1234" * 2,
        "xoxb-" + "123456789012-" + "a1B2" * 6,
        "AIza" + "a1B2c" * 7,
        "sk_live_" + "a1B2" * 5,
        "gsk_" + "a1B2" * 12,
        OPENAI,
        "sk-ant-api03-" + "a1B2" * 8,
        "sk-or-v1-" + "a1b2" * 16,
        PRIVATE_KEY,
    ],
)
@pytest.mark.parametrize("wrap", [str, json.dumps])
def test_known_formats_are_hidden(secret, wrap):
    text = wrap(f'before\n{secret}\nafter = "x"')

    hidden, count = hide_secrets(text)

    assert count == 1
    assert secret not in hidden
    assert "before" in hidden and "after" in hidden


@pytest.mark.parametrize(
    "text",
    [
        "password = get_password()",
        "token = os.environ['GITHUB_TOKEN']",
        ".sk-loading-spinner-container-large { }",
        "risk-assessment-2024-final-version-long",
        "sha = '9d4e1e23bd5b727046a9e3b4b7db57bd8d6ee684'",
        "if '-----BEGIN PRIVATE KEY-----' in text:\n    return True",
    ],
)
def test_ordinary_code_is_left_alone(text):
    assert hide_secrets(text) == (text, 0)


@pytest.mark.parametrize("marker", ["+", "-", " "])
def test_private_key_in_a_diff_is_hidden(marker):
    lines = PRIVATE_KEY.split("\n")
    patch = f"@@ -1,{len(lines)} +1,{len(lines)} @@\n" + "\n".join(
        marker + line for line in lines
    )

    hidden, count = hide_secrets(annotate_patch(patch))

    assert count == 1
    assert "MIIEow" not in hidden


def test_private_key_cut_off_before_its_end_is_hidden():
    hidden, count = hide_secrets(PRIVATE_KEY.rsplit("\n", 1)[0])

    assert count == 1
    assert "MIIEow" not in hidden


def test_large_text_with_many_key_headers_is_fast():
    # Fails by hanging if the pattern backtracks badly.
    hide_secrets(("-----BEGIN PRIVATE KEY-----\n" + "a b " * 500) * 50)


def test_restoring_returns_the_original():
    text = f"a = '{GITHUB}'\nb = '{OPENAI}'\nc = '{GITHUB}'"

    hidden, secrets = hide_restorably(text)

    assert len(secrets) == 2
    assert GITHUB not in hidden and OPENAI not in hidden
    assert restore_secrets([{"x": hidden}], secrets) == [{"x": text}]


def test_restoring_rejects_an_invented_placeholder():
    _, secrets = hide_restorably(GITHUB)

    with pytest.raises(RuntimeError, match="unknown placeholder"):
        restore_secrets("[HIDDEN GitHub token 2]", secrets)


@pytest.fixture
def llm(monkeypatch):
    """Answer with a function of the prompt, and record what was sent."""
    sent = []

    def install(reply):
        def create(**kwargs):
            sent.append(kwargs["messages"][1]["content"])
            content = json.dumps(reply(sent[-1]))
            message = SimpleNamespace(message=SimpleNamespace(content=content))
            return SimpleNamespace(choices=[message])

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        monkeypatch.setattr(llm_client, "_client_for", lambda provider: client)
        return sent

    return install


def test_every_prompt_has_secrets_hidden(llm):
    sent = llm(lambda prompt: {"summary": "ok"})

    llm_client.generate_structured(
        provider="ollama",
        model="m",
        system_prompt="s",
        user_prompt=f"token = '{GITHUB}'",
        schema=ReviewResult,
    )

    assert sent == ["token = '[HIDDEN GitHub token]'"]


def test_fix_keeps_secrets_in_files_but_not_in_posted_text(llm):
    sent = llm(
        lambda prompt: {
            "commit_message": f"fix {prompt}",
            "reply_summary": f"fixed {prompt}",
            "file_patches": [{"path": "a.py", "new_content": prompt}],
        }
    )

    plan = llm_client.generate_structured(
        provider="ollama",
        model="m",
        system_prompt="s",
        user_prompt=GITHUB,
        schema=FixResult,
        restore_secrets_in="file_patches",
    )

    assert GITHUB not in sent[0]
    assert plan.file_patches[0].new_content == GITHUB
    assert GITHUB not in plan.commit_message + plan.reply_summary
