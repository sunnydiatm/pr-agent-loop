# PR Agent Loop

A guarded, local-first GitHub PR review/fix loop using an OpenAI-compatible LLM endpoint.
It supports OpenRouter and Ollama.

## Important safety behavior

- Run against a local clone already checked out to the pull request branch.
- The fixer refuses dirty worktrees, detached HEADs, and `main`/`master` by default.
- The fixer can only update paths referenced by the selected unresolved review threads.
- It stages exact returned paths, validates Python syntax, checks the staged diff, commits, and pushes.
- It replies to relevant threads but **does not automatically resolve them**. A file being edited does not prove that a particular comment was addressed.
- The reviewer filters out inline comments whose path/line is not present on the new side of the supplied diff.

This is an automation starter, not a substitute for human code review. Test it on a disposable repository/branch first.

## Setup

```bash
git clone <your-repository>
cd <your-repository>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` and set:
- `GITHUB_TOKEN`: token with repository contents and pull-request read/write permissions.
- `TEST_REPO_PATH`: absolute path to a local clone checked out to the PR branch.
- `TEST_REPO_FULL_NAME`: `owner/repository`.
- `TEST_PR_NUMBER`: PR number.
- OpenRouter key/model and/or a running Ollama server/model.

For Ollama, for example:

```bash
ollama serve
ollama pull qwen2.5-coder:7b
```

## Run one review

```bash
python -m pr_agent.reviewer --repo owner/repository --pr 123
```

## Run one fix pass

```bash
python -m pr_agent.fixer --repo owner/repository --path /absolute/path/to/clone --pr 123
```

## Run the loop

```bash
python -m pr_agent.pipeline --repo owner/repository --path /absolute/path/to/clone --pr 123 --max-rounds 3
```

## Configuration

See `.env.example`. `REVIEWER_PROVIDER` and `FIXER_PROVIDER` can each be `openrouter` or `ollama`.
`TRUSTED_REVIEW_AUTHORS` is an optional comma-separated allow-list. If unset, all review-thread
authors are eligible for processing.

## Known limitations

- GitHub only returns text patches for some files; binary files and very large diffs may not be reviewable.
- The reviewer uses a compact line-diff validator; unusual/combined diff formats may cause comments to be dropped.
- The fixer currently asks for complete-file replacements, not partial patch hunks.
- The pipeline is sequential. Do not run multiple fixer instances against the same working tree.
- Add project-specific tests and policy checks before enabling unattended operation.
