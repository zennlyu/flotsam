"""Root pytest configuration.

The upstream test suite (tests/src/, tests/integration_tests/) exercises the
OpenCL kernels: it compiles .cl sources and creates an OpenCL context at
import time.  On machines without a compatible OpenCL runtime — or with a
runtime that rejects the upstream test kernels — those tests fail during
collection and would abort the whole run.

Therefore the upstream OpenCL tests are opt-in:

    pytest                 # portable suite only (NumPy kernel etc.)
    pytest --opencl        # also collect the upstream OpenCL kernel tests
    pytest -m "not opencl" # same as plain pytest, explicit form
"""

import pytest

OPENCL_TEST_DIRS = ("tests/src", "tests/integration_tests")


def pytest_addoption(parser):
    parser.addoption(
        "--opencl",
        action="store_true",
        default=False,
        help="collect upstream OpenCL kernel tests (requires a working OpenCL runtime)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "opencl: tests that require a working OpenCL runtime (GPU or CPU device)",
    )


def pytest_ignore_collect(collection_path, config):
    """Skip upstream OpenCL test trees unless --opencl is given."""
    if config.getoption("--opencl"):
        return False
    rel = str(collection_path)
    return any(d in rel for d in OPENCL_TEST_DIRS)


def pytest_collection_modifyitems(items):
    """Auto-tag upstream OpenCL tests so markers work when collected."""
    for item in items:
        path = str(item.fspath)
        if any(d in path for d in OPENCL_TEST_DIRS):
            item.add_marker(pytest.mark.opencl)
