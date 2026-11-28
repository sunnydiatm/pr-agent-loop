import json
import os
import re
from typing import Literal, TypeVar
from openai import OpenAI
from pydantic import BaseModel

Provider = Literal["openrouter", "ollama"]
T = TypeVar("T", bound=BaseModel)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def _normalize_fix_payload(data: object) -> object:
    if not isinstance(data, dict):
        return data

    patches = data.get("file_patches")
    if isinstance(patches, list):
        normalized_patches = []
        for item in patches:
            if not isinstance(item, dict):
                normalized_patches.append(item)
                continue
            copy_item = dict(item)

            if "path" not in copy_item:
                for alias in ("file_path", "filename", "file"):
                    if alias in copy_item:
                        copy_item["path"] = copy_item.pop(alias)
                        break

            if "new_content" not in copy_item:
                for alias in ("content", "full_content", "updated_content"):
                    if alias in copy_item:
                        copy_item["new_content"] = copy_item.pop(alias)
                        break

            if "diff" not in copy_item:
                for alias in ("patch", "unified_diff"):
                    if alias in copy_item:
                        copy_item["diff"] = copy_item.pop(alias)
                        break

            normalized_patches.append(copy_item)
        data = {**data, "file_patches": normalized_patches}

    return data


def _example_for_schema(schema: type[T]) -> dict:
    # Build a small concrete example directly from Pydantic field types
    example: dict = {}
    for name, field in schema.model_fields.items():
        ann = field.annotation
        origin = getattr(ann, "__origin__", None)
        if origin is list:
            example[name] = []
        elif ann is bool:
            example[name] = False
        elif ann is int:
            example[name] = 1
        else:
            example[name] = f"<{name}>"
    return example

def _client_for(provider: Provider) -> OpenAI:
    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in .env")
        base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={
                "HTTP-Referer": "https://github.com/sunnydiatm/pr-bot-playground",
                "X-Title": "pr-agent-loop",
            },
        )

    if provider == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        api_key = os.environ.get("OLLAMA_API_KEY", "ollama")
        return OpenAI(api_key=api_key, base_url=base_url)

    raise ValueError(f"Unsupported provider: {provider}")


def generate_structured(
    *,
    provider: Provider,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
) -> T:
    client = _client_for(provider)
    example_json = json.dumps(_example_for_schema(schema), indent=2)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.1,
        timeout=90.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"{user_prompt}\n\n"
                    "Return ONLY a JSON object with actual values (NOT the JSON schema). "
                    f"Example structure:\n{example_json}"
                ),
            },
        ],
    )
    print(f"[llm_client] Received response from {provider} ({model}).")
    raw = _strip_code_fences(resp.choices[0].message.content or "{}")
    try:
        parsed = json.loads(raw)
        if schema.__name__ == "FixResult":
            parsed = _normalize_fix_payload(parsed)
        return schema.model_validate(parsed)
    except Exception:
        print(f"[llm_client] Failed to validate response for {schema.__name__}. Raw output:\n{raw}")
        raise

# def _client() -> OpenAI:
#     api_key = os.environ.get("OPENAI_API_KEY", "local-dev-key")
#     base_url = os.environ.get("OPENAI_BASE_URL")
#     return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
#
#
# def generate_structured(
#     model: str,
#     system_prompt: str,
#     user_prompt: str,
#     schema: type[T],
# ) -> T:
#     client = _client()
#     resp = client.chat.completions.create(
#         model=model,
#         temperature=0.1,
#         response_format={"type": "json_object"},
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {
#                 "role": "user",
#                 "content": (
#                     f"{user_prompt}\n\n"
#                     "Respond ONLY with valid JSON matching this schema:\n"
#                     f"{json.dumps(schema.model_json_schema(), indent=2)}"
#                 ),
#             },
#         ],
#     )
#     raw = resp.choices[0].message.content or "{}"
#     return schema.model_validate_json(raw)