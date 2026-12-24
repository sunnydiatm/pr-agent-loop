# Decisions

Why the tool behaves as it does, taken from commits and pull requests. Add new decisions at the end, with the reason
and the PR. If one is reversed, say so here instead of deleting it.

Entries cite a PR, or a commit where the PR has no description. Entries without either are inferred from the code.

## Safety

**Approval comes before tests, not after.** Tests run code from the PR and the LLM on the user's machine, so the user
sees the diff first. Variables that look like credentials are removed from the test environment. (`7e45711`)

**Only fully reviewed PRs pass.** Skipped, unreadable or malformed parts block a pass, so a pass does not hide
something unchecked. Ignored files are the exception, and are listed. (`7e45711`)

**Fork PRs are review-only.** Fixes are pushed to the base repository, so they would never reach the fork. (`7e45711`)

**Rules come from the base branch.** Otherwise a PR could change the rules it is reviewed against. (`a970483`)

**A fix is rejected if it relies on discarded edits.** Keeping half of a change could leave broken code. (`7e45711`)

**Secrets are hidden, not used to stop a review.** Only formats recognisable by themselves are hidden, because guessing
from names like `password` would hide ordinary code. A match does not fail the PR, since test data often looks like a
secret, but the summary names the file.

**Automatic reviews are an example workflow that never runs fixes.** Fixes need a person to type `YES`. The workflow uses
`pull_request`, not `pull_request_target`, and never checks out the PR, so a fork's code cannot reach the secrets.

## Review quality

**Findings are verified by a second LLM call.** The verifier treats each one as a claim to check against the code, and
only `VALID` findings are reported. Added in `675c4b0`; the reason is inferred from the prompt.

**The summary is built from verified findings.** The model's own summary is written before verification, so it could
describe a rejected problem beside a passing status. (#10)

**`NIT`s do not block by default.** `REVIEW_FAIL_ON=NIT` restores the stricter behaviour. Trade-off: the LLM chooses the
severity, so a real bug it labels `NIT` would pass. (#4)

**Test-file findings wait for source findings.** A test may fail only because of a source bug, and "fixing" the test
could hide it. (#3)

**Reviewing one file per request is optional.** On a five-file test PR, `openai/gpt-oss-120b` missed a serious bug in
all 8 runs that reviewed everything at once, but found it in 3 of 3 with smaller pieces. It is off by default because it
uses more requests. (#11)

**Findings near an open comment go in the summary.** Models rarely pick the same line twice for the same problem. The
text is kept because it might be a different one. (#7)

**Skipping unchanged files builds only on a pass.** After a failed review, nobody has checked whether its findings were
dealt with, so everything is reviewed again. A pass means that every file was reviewed, either now or in the commit it
builds on. It is off by default because a new change can break a file that is skipped.

## Fixing

**A fix may change the whole function.** Reviewers often comment a line or two from the bug, so limiting edits to the
commented statement rejected correct fixes. Other functions are still refused. (#3) New imports were
refused too, until the next entry.

**A fix may add an import, within limits.** Correct fixes were rejected for needing one, such as `import re`. It must be
from the standard library or a package the file already uses, so the LLM cannot bring in an unknown package. It must also
be used and not replace an existing name, so code outside the fix behaves as before.

**Each finding is attempted once per run.** One that returns after a fix goes to a human, to avoid an unproductive loop.

**The clone is checked before reviewing.** A wrong branch used to be noticed only after comments were posted. Trade-off:
the loop needs the PR's branch checked out even when the PR would pass. (#9)

## Providers

**Short rate limits are waited out, long ones are not.** Per-minute limits clear quickly. A longer wait usually means a
daily limit, where stopping with a clear message is more useful. (#12)

**Provider failures are not retried like bad replies.** Asking again will not fix a wrong key or a missing model, so
`LLMServiceError` is deliberately not a `RuntimeError`. (#3)
