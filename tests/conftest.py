import copy
from typing import Any

import jax
import pytest

# Precisions the current interpreter can test: double needs JAX's 64-bit switch, which
# CI turns on through JAX_ENABLE_X64=1 for the whole test run. The switch is read once,
# here, so no test may change it in the test process: tests of apply_precision("double")
# run in a subprocess.
PRECISIONS = ["single", "double"] if jax.config.jax_enable_x64 else ["single"]

MINIMAL_SETTINGS: dict[str, Any] = {
    "equations": {"name": "linear_acoustic_p_u"},
    "material": {"rho0": 1.204, "p0": 101325.0, "gamma": 1.4},
    "geometry": {"n": [16, 16, 16], "x_min": [0.0, 0.0, 0.0], "x_max": [1.0, 1.0, 1.0]},
    "discretisation": {
        "diff": "explicit_central_o6",
        "time": "rk4",
        "precision": "single",
    },
    "parallelism": {"name": "single"},
    "filter": {"name": "explicit_central_o6", "alpha": 0.0, "every": [1, 1, 1]},
    "time": {"steps": 100, "cfl": 0.5},
    "initial_condition": {"name": "gauss_pulse"},
    "io": {
        "format": "hdf5",
        "directory": "output",
        "snapshot_every": 20,
        "fields": ["pressure"],
        "overwrite": True,
    },
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if jax.config.jax_enable_x64:
        return
    skip = pytest.mark.skip(reason="needs JAX_ENABLE_X64=1")
    for item in items:
        if item.get_closest_marker("requires_x64"):
            item.add_marker(skip)


@pytest.fixture(params=PRECISIONS)
def precision(request: pytest.FixtureRequest) -> str:
    """Each precision the current interpreter can test."""
    return request.param


@pytest.fixture
def minimal_settings() -> dict[str, Any]:
    """A complete settings mapping for a small periodic case; a fresh copy per test."""
    return copy.deepcopy(MINIMAL_SETTINGS)
