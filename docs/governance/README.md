# Governance — how to change this codebase without adding entropy

This directory is the operating manual for architecture work on Flotsam. It
exists because the code grew fast (250 commits in 7 weeks, 60+ "wave" hardening
passes) and accumulated parallel implementations. Agents and humans work here in
parallel; the rules below are what keeps that possible.

## The invariants (machine-enforced)

`tests/test_architecture_contracts.py` fails the build when any of these break:

| # | Invariant | Rationale |
|---|---|---|
| 1 | The internal import graph is acyclic | Cycles make locality of change impossible |
| 2 | `models.py` (both packages) imports nothing internal | The data contract is the bottom layer; everything may depend on it |
| 3 | Science packages never import `web_console` / `web_demo` / `scripts` / `tests` | Dependencies point downward |
| 4 | Each versioned JSON schema value is defined exactly once | One source of truth per contract |
| 5 | `flotsam_watershed` imports `flotsam_pipeline` through a frozen module surface | Cross-package coupling must be a decision, not an accident |
| 6 | Oversized modules may only shrink | Ratchet against god-module growth |
| 7 | No function body (>=8 lines, docstring-insensitive) is implemented in two files | Deletion over accumulation: one implementation per concept |

Plus, from `tests/test_cli.py::TestPackaging`: the drift kernel and the wind
providers exist exactly once in the repository (in `flotsam_pipeline`).

**Guards must not pass on an empty corpus.** Every repo-wide scan asserts it
inspected a plausible number of files before asserting the absence of
violations. This is not hypothetical: the packaging guard compared excluded
directories against absolute path components, so inside a `.worktrees/<name>`
checkout *every* file carried `.worktrees` and the scan matched nothing — it
advertised coverage it never had. A guard that quietly scans zero files is
worse than no guard.

If a rule must change, change it **deliberately**: edit the constant in the
test, and record why in an ADR under `adr/`. Never weaken an assertion to make
a red test green.

## The loop

1. **Scan** — find entropy: parallel implementations, duplicated rules, leaky
   abstractions, oversized modules, dead code, unowned state.
2. **Analyse callers** — `grep` before you refactor. Every claim of "this is
   unused" must be evidence, not intuition.
3. **Choose the lowest-total-complexity option** among the candidates. Deleting
   is usually cheaper than unifying.
4. **Establish the behavioural baseline** — name the tests that pin the
   behaviour you are about to touch; run them first.
5. **Migrate completely** — move every caller, then delete the old
   implementation in the *same* commit. No半 new/old coexistence.
6. **Independent review** — re-read the diff as an outsider: is any new
   abstraction a thin forwarder? Apply the deletion test: if this layer were
   removed, would complexity vanish or spread to callers?
7. **Verify** — `pytest -q -m "not opencl"` (the full portable suite, ~8 min).
8. **Add the guard** — encode the rule you just established so it cannot come
   back (test, ratchet entry, contract check).
9. **Record** — append to `PROGRESS.md`; update `BACKLOG.md`; ADR if the
   change redefined a boundary.

## Files here

| File | Contents |
|---|---|
| `ARCHITECTURE.md` | Layer model, module inventory, dependency rules, contract registry, state ownership |
| `BACKLOG.md` | The entropy task pool (`E-xx`), with evidence, risk and status |
| `PROGRESS.md` | Round-by-round log: what changed, what was verified, what was rejected |
| `adr/` | Architecture decision records — one file per boundary/contract decision |

## Working agreement

- One batch = one coherent change = one commit. The commit message states the
  entropy removed, the migration, and the verification.
- Product decisions (naming the package, deleting a shipped demo, changing an
  external contract) are **not** taken unilaterally: they go to `BACKLOG.md`
  under "Needs a product decision" and work continues elsewhere.
- No directory moves for their own sake. No abstraction without a caller. No
  reformatting mixed into a refactor.
