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
pip install -e ".[test]"
pip install -r web_demo/requirements.txt   # for the web demo
```

## Running tests

```bash
# portable pipeline + console suite (NumPy kernel, offline)
python -m pytest tests/ -q --ignore=tests/src

pytest -m "not opencl"     # upstream ADVECT tests that run without a GPU
pytest                     # everything — needs a working OpenCL runtime
```

The OpenCL tests exercise the upstream GPU kernels. If you don't have an
OpenCL device, the `--ignore=tests/src` and `-m "not opencl"` subsets are the
expected green baseline. The CI workflow in `.github/workflows/ci.yml` is the
authority on what must pass.

## Documentation and figures

- The documentation map is [docs/README.md](docs/README.md).
- README and validation figures are generated, not hand-drawn:
  `python scripts/make_figures.py` (requires matplotlib, numpy, xarray).
- If you change a number in a report, regenerate the figure that plots it, and
  keep [docs/VALIDATION.md](docs/VALIDATION.md) in sync.
- Keep the English and Chinese READMEs structurally aligned.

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
