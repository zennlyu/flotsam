# Development guide

> How to set up, test, and land a change without breaking the machine-enforced
> guards. User-facing docs: [README.md](../README.md); usage:
> [USAGE.md](USAGE.md); docs map: [README.md](README.md).

## 1. Setup

```bash
make install-dev   # editable install + [web,test,dev] extras + git hooks
make sample        # deterministic synthetic current field for offline tests
```

Use a specific interpreter with `make install-dev PYTHON=.venv/bin/python`
(or `conda activate flotsam` first). Extras, all declared in `setup.cfg`:

| Extra | Adds | Needed for |
|---|---|---|
| `[test]` | pytest, setuptools, scikit-learn, pytest-xdist | the portable suite |
| `[web]` | fastapi, uvicorn, pydantic | Mission Console |
| `[verify]` | parcels (pinned `<4`) | oracle cross-validation only |
| `[gpu]` | pyopencl, dask, tqdm | upstream ADVECTOR OpenCL route |
| `[dev]` | pre-commit | git hooks |

CI installs `.[web,test]` plus `httpx fonttools pypdf` (test tooling only);
it never needs the `gpu` or `verify` extras for the main job.

## 2. Daily commands

```bash
make            # list targets
make lint       # black --check + docs links/anchors + font coverage (seconds)
make format     # black (pinned version in pyproject.toml)
make test       # portable suite, parallel via pytest-xdist (~2 min here)
make test-fast  # fast lane: skips E2E experiments + network tests (~1 min)
make test-serial# same suite in one process (for debugging order-dependent failures)
make test-verify# Parcels/OpenDrift oracle tests (needs `.[verify]`)
make coverage   # portable suite with the coverage gate (fail_under in pyproject)
make ci         # reproduce the whole GitHub Actions workflow locally
make figures    # regenerate README/VALIDATION figures from committed reports
make demo       # one-command offline Docker demo
```

`make ci` runs [`scripts/ci_local.sh`](../scripts/ci_local.sh), which mirrors
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) step by step. Flags:
`--no-verify` (skip the oracle suite), `--serial` (single-process pytest).

Release helpers: `make build` builds sdist+wheel and runs `twine check`;
`make release-check` runs the **strict** version gate (see §4 Releases).

## 3. Tests

- **Portable suite** (`tests/`): NumPy kernel, pipeline, console, docs guards.
  Runs offline. This is what `pytest` and `make test` run.
- **Upstream OpenCL suite** (`tests/src/`, `tests/integration_tests/`): only
  collected with `pytest --opencl`, because it compiles `.cl` sources at import
  time and needs a working OpenCL runtime. See [conftest.py](../conftest.py).
- **Verify suite**: the five oracle/OpenDrift files, run by the CI `verify` job
  with `parcels` installed. The `[verify]` extra intentionally pins Parcels
  `<4` — the oracle code targets the 3.x API and the coefficients in
  [VALIDATION.md](VALIDATION.md) were calibrated on 3.1.4.
- **Sample field**: several tests need an ECCO-shaped current field.
  `python -m flotsam_pipeline.sample_data` writes
  `simulation_output/sample_currents.nc` (gitignored); tests read it through
  `FLOTSAM_ECCO_NC`, which `make test` sets for you.

Parallel runs use `-n auto --dist loadfile`, i.e. tests from the same file stay
on one worker. If a test fails only in parallel, reproduce with
`make test-serial`.

Two opt-out markers keep the fast feedback loop short:

| Marker | Applied to | Meaning |
|---|---|---|
| `slow` | the end-to-end twin / residual-zone / swarm experiment modules, PDF render E2E, emulator fit | minutes of numeric simulation; not needed to know whether a change compiles |
| `network` | the live-ERDDAP seasonal validation and the live FVCOM/NOAA end-to-end test | needs the internet; may be slow or flaky offline |

`make test-fast` runs neither (`-m "not opencl and not slow and not network"`,
about a minute). The full suite is still the gate before a PR — the fast lane is
for iteration and for pre-push.

The suite also has a per-test timeout (`timeout = 600`, `pytest-timeout`), so a
dead URL or runaway loop fails a test instead of hanging CI.

## 4. CI structure and debugging

| Job | What it runs | Typical time |
|---|---|---|
| `lint` | black, docs consistency, bundled-font coverage | < 1 min |
| `verify` | oracle cross-validation with Parcels 3.x | ~ 1 min |
| `test` (3.11 + 3.12) | portable suite (parallel) + console JS tests | ~ 4 min |
| `coverage` (main pushes only) | portable suite with the coverage gate + XML artifact | ~ 6-7 min |

CI caches pip downloads, cancels superseded runs on the same ref, has explicit
timeouts, and fails both matrix legs independently. Dependabot opens one
grouped weekly PR for GitHub Actions; the CI jobs are the gate for it.

To debug a red run:

```bash
gh run view <run-id> --log-failed          # failed steps only
gh run view <run-id> --log > /tmp/ci.log   # everything (grep for "FAILED")
```

If `gh` complains that it cannot create its cache directory, point it at a
writable location: `XDG_CACHE_HOME=/tmp/ghcache gh run view …`.

To reproduce a job exactly, create a venv and run the same command:

```bash
python3 -m venv /tmp/ci && /tmp/ci/bin/pip install -e ".[web,test]" httpx fonttools pypdf
/tmp/ci/bin/python -m flotsam_pipeline.sample_data
FLOTSAM_ECCO_NC=simulation_output/sample_currents.nc \
  /tmp/ci/bin/python -m pytest -q -m "not opencl" -n 4 --dist loadfile
```

## 5. Architecture guards

These are tests, not conventions: changing the architecture means changing a
constant and the record on purpose, never deleting an assertion.

| Guard | Enforces |
|---|---|
| `tests/test_architecture_contracts.py` | acyclic import graph; `models.py` is a pure data contract; watershed may depend only on a frozen pipeline surface; oversized modules may only shrink (ratchet); no duplicated function bodies; one definition per versioned schema |
| `tests/test_contract_docs_sync.py`, `test_run_summary_docs.py` | `docs/contracts.md` examples stay byte-consistent with the production serializers |
| `tests/test_twin_pin_determinism.py` | deterministic twins stay bit-reproducible; the pinned digest has two documented environment variants (whose report numbers remain the reference one) |
| `tests/test_ci_dependency_guard.py`, `test_packaging_dependencies.py` | single-source dependency installs; extras stay complete; no hand-written main-table list in CI |
| `scripts/check_docs.py` | relative links, heading anchors, bilingual pairs |
| `flotsam_pipeline.font_subset --check` | bundled Noto subset covers every report label (new Chinese copy without a rebuild fails) |

When a guard fails because of a deliberate change, update the constant/pin in
the same commit and say why in `CHANGELOG.md`; when it fails unexpectedly,
treat that as the bug report it is.

### Coverage

`make coverage` runs the full portable suite under `pytest-cov` with the floor
from `pyproject.toml` (`[tool.coverage.report] fail_under`). The CI `coverage`
job runs the same on pushes to `main` only, and uploads `coverage.xml` as an
artifact; PR feedback stays fast. The floor was set to 86 against a measured
88 % baseline — raising it is welcome, lowering it needs a changelog entry.

### Releases

`.github/workflows/release.yml` builds sdist+wheel on a `v*` tag, runs
`twine check`, and uploads the artifacts. Before building it runs
`scripts/check_version.py --strict --tag <tag>`, which requires:

- `flotsam_pipeline/_version.py`, `CITATION.cff` and both READMEs' BibTeX
  entries to agree;
- a `## [<version>]` section in `CHANGELOG.md`;
- **no changelog heading for a version newer than the package version.**

As of `0.3.0` the surfaces agree, so `make release-check` passes and the
workflow can build on a tag. Version bumps are a deliberate action: change
`_version.py`, update CITATION/README metadata (the banner derives the version
automatically), date the new CHANGELOG section, then run `make release-check`.
Publishing to PyPI is intentionally not automated — enable trusted publishing
and uncomment the final step in the workflow.

### Repository settings

`main` is protected: the four PR jobs above are required status checks (with
"require branches to be up to date"), a pull request is required, force pushes
and branch deletion are disabled, and conversations must be resolved. The
`coverage` job runs on main only and is intentionally not a PR requirement.
`enforce_admins` is off, so the maintainer can still push directly; enable
"Do not allow bypassing the above settings" in Settings → Branches to require
a PR for everyone.

## 6. Landing a change

1. Open an issue for anything non-trivial; agree on the approach first.
2. Implement behind a versioned contract if it crosses a module or process
   boundary (see [contracts.md](contracts.md)).
3. Add tests at the level of the invariant, not the implementation detail.
4. If a reported number changes, regenerate the affected report and figures
   (`make figures`) and update [VALIDATION.md](VALIDATION.md).
5. `make lint && make test` locally; `make ci` if you touched CI, packaging,
   fonts, or docs.
6. One concern per commit; `CHANGELOG.md` gets an entry under `[Unreleased]`.
7. Docs: English is canonical, Chinese counterparts end in `_zh.md` and link
   back to the base document.

## 7. Artifacts and figures

Committed evidence lives in `pipeline_output/` (reports, figures, curated
run JSONs). NetCDF files and root run products are gitignored and regenerable.
Figures in the READMEs and [VALIDATION.md](VALIDATION.md) are generated by
[`scripts/make_figures.py`](../scripts/make_figures.py) from numbers in those
reports — do not hand-edit them. Hero/GIF assets come from
`scripts/make_hero.py` and `scripts/make_demo_gif.py`.

## 8. Troubleshooting

- **`black` version mismatch**: CI pins `26.1.0`. Install it in the same
  environment you use for `make format`; other versions reflow files.
- **Matplotlib cache unwritable**: set `MPLCONFIGDIR=/tmp/mplcache`.
  The bundled CJK font is registered at render time; no system font needed.
- **Missing sample field**: run `make sample` (or set `FLOTSAM_ECCO_NC`).
- **`parcels` import warnings/ABI issues**: use the pinned `<4` extra; Parcels
  4 is a rewrite with a different API (see CHANGELOG).
- **`node` missing locally**: `make ci` skips the console JS step; CI runs it.
