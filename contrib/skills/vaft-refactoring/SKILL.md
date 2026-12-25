---
name: vaft-refactoring
description: Use when asked to plan or implement a behavior-preserving move, rename, extraction or consolidation of VAFT code and its callers.
---

# Refactor VAFT code

In any client, explicitly ask it to read and follow
`contrib/skills/vaft-refactoring/SKILL.md` from the repository root.
This path-based fallback needs no installation or automatic discovery.

Example request — “At <base SHA>, extract the window search from
`detect_active_window` in `vaft/process/signal_processing.py`. Keep both
public call paths and limit edits to that module and its tests.”

Identify the starting revision, symbols, allowed paths, intended invariants
and requested output (plan or patch). A plan is read-only. Edit and run
checks only as authorized. Flag any required changes outside scope.
Scientific corrections, API retirement and publication are separate tasks.

Use [CONTRIBUTING.md](../../../CONTRIBUTING.md). Routing through AGENTS.md
and REVIEW.md is pending while #2663 is a draft. No MCP is needed. Use
`git grep -n 'symbol' REV --` and `git show REV:path` for repository evidence.
Use optional source evidence only if pinned to that same revision.

1. **Map the contract.** Trace direct calls, imported aliases, wrappers,
   registries, lazy `__getattr__` and `__all__` exports through workflows,
   tests and examples. Check the [ownership matrix](../../../docs/architecture/consolidation/api_ownership.json)
   and [caller checks](../../../test/architecture/test_api_ownership.py) where applicable.
   Record positional and keyword names, defaults, return shapes, exceptions
   and side effects for each public path.
2. **Characterize before editing.** Use small local fixtures to capture
   ordinary and boundary results, units, signs, tolerances and input mutation.
   For the [window search](../../../vaft/process/signal_processing.py), test
   disjoint peaks and a signal below threshold. Compare omitted and explicit
   thresholds. Record baseline failures and gaps before moving code.
3. **Move one responsibility at a time.** Keep arithmetic, operation order,
   normalization and defaults fixed. Isolate any numerical change for separate
   review. Preserve lazy loading and optional imports. Keep the `data` keyword
   of `vfit_signal_start_end` even though `detect_active_window` takes `signal`.
   Preserve existing deprecation warnings and replacements. Flag any new
   deprecation for a decision.
4. **Compare and prepare rollback.** Repeat the same cases through old and
   new paths. Check [lazy exports](../../../test/packages/process/test_process_lazy_namespace.py)
   and [aliases and layer boundaries](../../../test/architecture/test_api_layer_boundaries.py)
   in a fresh interpreter. On drift, identify the smallest move to undo,
   including its caller and export changes, and the check that proves recovery.

Return the revision, caller map, proposed or completed changes, before/after
evidence, unrun checks, compatibility risks and rollback steps.
