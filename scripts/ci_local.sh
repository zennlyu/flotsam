#!/usr/bin/env bash
# Local mirror of .github/workflows/ci.yml — run the same gates before pushing.
#
#   scripts/ci_local.sh              # full workflow (uses parcels if installed)
#   scripts/ci_local.sh --no-verify  # skip the Parcels/OpenDrift oracle suite
#   scripts/ci_local.sh --serial     # single-process pytest (debug failures)
#
# Requires the dev environment: make install-dev
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
SAMPLE="simulation_output/sample_currents.nc"
SKIP_VERIFY=0
SERIAL=0

for arg in "$@"; do
  case "$arg" in
    --no-verify) SKIP_VERIFY=1 ;;
    --serial) SERIAL=1 ;;
    -h|--help) sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) printf 'unknown option: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n\033[1;36m== %s ==\033[0m\n' "$1"; }
fail() { printf '\n\033[1;31m✗ %s\033[0m\n' "$1" >&2; exit 1; }

step "1/6 black format check (CI pins 26.1.0)"
"$PYTHON" -m black --version >/dev/null 2>&1 \
  || fail "black not installed — run: make install-dev"
"$PYTHON" -m black --check flotsam_pipeline flotsam_watershed web_demo \
  web_console scripts tests || fail "black --check failed — run: make format"

step "2/6 docs / version / bundled-font guards"
"$PYTHON" scripts/check_docs.py || fail "docs check failed"
"$PYTHON" scripts/check_version.py || fail "version surfaces inconsistent"
"$PYTHON" flotsam_pipeline/font_subset.py --check \
  || fail "bundled CJK font no longer covers report vocabulary"

step "3/6 synthetic sample current field"
"$PYTHON" -m flotsam_pipeline.sample_data || fail "sample_data failed"

step "4/6 portable pytest suite"
PYTEST_ARGS=(-q -m "not opencl")
if [[ $SERIAL -eq 0 ]] && "$PYTHON" -c "import xdist" >/dev/null 2>&1; then
  PYTEST_ARGS+=(-n auto --dist loadfile)
  printf '  (parallel workers: auto; use --serial to run one process)\n'
fi
FLOTSAM_ECCO_NC="$SAMPLE" "$PYTHON" -m pytest "${PYTEST_ARGS[@]}" \
  || fail "portable suite failed"

step "5/6 console frontend logic tests (node)"
if command -v node >/dev/null 2>&1; then
  node web_console/test_console_logic.mjs || fail "console logic tests failed"
  node web_console/test_watershed_logic.mjs || fail "watershed logic tests failed"
else
  printf '  node not found — skipping (CI runs these on the runner)\n'
fi

step "6/6 Parcels/OpenDrift oracle cross-validation"
if [[ $SKIP_VERIFY -eq 1 ]]; then
  printf '  skipped (--no-verify)\n'
elif "$PYTHON" -c "import parcels" >/dev/null 2>&1; then
  FLOTSAM_ECCO_NC="$SAMPLE" "$PYTHON" -m pytest -q -m "not opencl" \
    tests/test_forcing_stokes_wind_fallback.py \
    tests/test_oracle_masked_crossval.py tests/test_kernel_parcels_glorys.py \
    tests/test_opendrift_crossval.py tests/test_opendrift_masked_crossval.py \
    || fail "verify suite failed"
else
  printf '  parcels not installed — skipping (pip install -e ".[verify]")\n'
fi

printf '\n\033[1;32m✓ local CI passed\033[0m\n'
