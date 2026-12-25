---
name: vaft-code-review
description: Use for read-only review of a VAFT change against an exact base and candidate, including scientific regressions, API compatibility and test coverage.
---

# Review a VAFT change

In any client, explicitly ask it to read and follow
`contrib/skills/vaft-code-review/SKILL.md` from the repository root.
This path-based fallback needs no installation or automatic discovery.

Example request — “Compare <base SHA> with <candidate SHA> for IMAS
projection. Trace occurrence selection into plots and report regressions
and missing tests.”

Identify both revisions, intended behavior and any scope limits. Keep the
review read-only. Do not edit, post comments, approve or merge. Run local
checks only when authorized and isolated from the checkout.

Use [CONTRIBUTING.md](../../../CONTRIBUTING.md). Routing through AGENTS.md
and REVIEW.md is pending while #2663 is a draft.

1. **Compare the exact trees.** Resolve both commit IDs. Use
   `git diff --stat BASE CANDIDATE`, then `git diff BASE CANDIDATE -- path`.
   Without MCP, inspect context with `git show REV:path` and find consumers
   with `git grep -n 'symbol' REV --` on each side. Accept optional source
   evidence only at the corresponding revision. Report missing objects or
   context instead of substituting the current checkout.
2. **Follow the value to a consumer.** Trace imports, lazy exports, signatures,
   omitted defaults and explicit arguments through adapters to stored fields
   or plots. Check [namespace resolution](../../../test/architecture/test_data_code_namespace.py).
   For equilibrium data, follow [flux units and derivative scaling](../../../test/integration/test_psi_weber_convention.py),
   [COCOS signs](../../../test/packages/data/test_cocos_conventions.py), normalization,
   array orientation and time selection across the boundary.
3. **Check ownership and lifetime.** In [IMAS access](../../../vaft/imas/access.py),
   compare selected and default occurrences across lazy and full reads,
   preloaded inputs and cached projections. Could an ODS write mutate native
   arrays? Can a lazy read outlive its DBEntry? Check who closes handles and
   figures on errors and who owns supplied axes.
4. **Challenge the tests.** Identify a plausible wrong result and the
   assertion that distinguishes it from the control. Separate existing
   defects from introduced regressions. See the [two local replays](references/replay.md).

Lead with findings by severity. Give each a revision and `path:line`, trigger,
affected consumer, expected and actual result, evidence and impact. Prioritize
silent scientific errors or data loss over limited failures and minor gaps.
Label hypotheses and residual risks separately. If no defect is supported,
say so and name coverage gaps. Report manual commands, outcomes, skips and
unrun checks separately from observed CI for the exact revision. Check
[test selection](../../../test/core_selection.py) before claiming coverage.
