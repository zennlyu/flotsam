# Contributing to Flotsam

Thanks for your interest! Flotsam is a young project built on the shoulders
of [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR), and
there is plenty of meaningful work to do.

## Ways to contribute

- **Physics**: ERA5 wind integration, Stokes drift, river discharge sources
- **Numerics**: validation cases for the NumPy kernel, advection scheme tests
- **Data**: forcing-data adapters for public ocean datasets
- **Frontend**: trajectory animation, probability contours, time scrubbing
- **Docs**: translations (EN ⇄ ZH), tutorials, keeping VALIDATION.md honest

Flight control, onboard vision, detection models, and airspace procedures
are outside this repository. Please do not open pull requests that add them.
The forward route is [docs/TECHNICAL_ROUTE.md](docs/TECHNICAL_ROUTE.md).

Issues labeled `good first issue` are scoped for newcomers.

## Development setup

```bash
git clone <repo-url> && cd flotsam
conda create -n flotsam python=3.11 && conda activate flotsam
make install-dev     # editable install, test/web/dev extras, pre-commit hooks
make sample          # deterministic synthetic current field (offline tests)
```

Full walkthrough, targets and troubleshooting: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
`make ci` reproduces the GitHub Actions workflow locally.

## Running tests

```bash
make test          # portable suite, parallel (~3.5 min)
make test-serial   # same suite, one process (debugging)
make test-verify   # Parcels/OpenDrift oracle tests (needs extras [verify])
pytest --opencl    # upstream OpenCL kernels — needs a working OpenCL runtime
```

The OpenCL tests exercise the upstream GPU kernels. If you don't have an
OpenCL device, `make test` is the expected green baseline. The CI workflow in
`.github/workflows/ci.yml` is the authority on what must pass; `make ci`
mirrors it locally.

## Documentation and figures

- The documentation map is [docs/README.md](docs/README.md); the contributor
  walkthrough is [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
- `make docs-check` verifies links, heading anchors and bilingual pairs;
  `make lint` also runs it with the formatting and bundled-font gates.
- README and validation figures are generated, not hand-drawn:
  `make figures` (see `scripts/make_figures.py`).
- If you change a number in a report, regenerate the figure that plots it, and
  keep [docs/VALIDATION.md](docs/VALIDATION.md) in sync.
- English docs are canonical; Chinese counterparts end in `_zh.md` and link
  back to the English base (checked by `make docs-check`).

## Code style

- Python: [Black](https://black.readthedocs.io/) formatting (enforced in CI)
- Upstream code (`ADVECTOR/`, `INTEGRATOR/`, `tests/src/`) is in English —
  keep it that way for consistency with the original authors
- New Flotsam code (`web_demo/`, `docs/`): English preferred for code and
  docstrings; bilingual docs welcome

## Pull request process

1. Open an issue first for anything non-trivial — let's agree on the approach
2. Fork → branch → make your change with tests where applicable
3. Keep PRs focused: one concern per PR
4. CI must pass (lint + non-OpenCL tests)
5. Major architectural changes go through an RFC in `docs/rfcs/` (coming soon)

## Recognition

Contributors are acknowledged in `CONTRIBUTORS.md` (created with the first
external contribution). Substantial scientific contributions are eligible
for co-authorship on future papers — we mean it.

## Questions?

Open a discussion/issue, or reach out to the maintainers. We're a small
team; responses may take a few days, but they will come.
