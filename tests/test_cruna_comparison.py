"""A whole run against a solution of the Fortran toolkit CRUNA for the same case.

The author of crunja computed the reference on 2026-12-30 with a private build of CRUNA,
in double precision on 32 MPI processes. The files of its derivative, filter and time
stepper are the same in the public version (https://github.com/cruna-toolkit/public);
the equations differ only in terms that this case does not use.
"""

from pathlib import Path

import h5py
import numpy as np

import crunja

REFERENCE = Path(__file__).parent / "data" / "cruna_gauss_pulse.h5"

# Every direction has its own number of points, spacing and pulse position, so swapped
# directions would show. The spacings are 1.2, 1.1 and 1.0 cm.
CASE = {
    "equations": {"name": "linear_acoustic_p_u"},
    "material": {"rho0": 1.204, "p0": 101325.0, "gamma": 1.4},
    "geometry": {
        "n": [80, 100, 120],
        "x_min": [0.0, 0.0, 0.0],
        "x_max": [0.96, 1.1, 1.2],
    },
    "discretization": {"diff": "explicit_central_o6", "time": "rk4"},
    "filter": {"name": "explicit_central_o6", "every": 1},
    "time": {"steps": 100, "dt": 2e-5},
    "initial_condition": {
        "name": "gauss_pulse",
        "center": [0.4, 0.6, 0.5],
        "amplitude": 10.0,
        # sigma = 4 * 1.2 cm = 4.8 cm, from the largest spacing; CRUNA takes that of x1.
        "gauss_width": 4,
    },
}

# Largest difference allowed, divided by the amplitude A of the pulse for the pressure
# and by A / (rho0 c0) for the velocities; after 100 steps the largest values of the
# fields are 0.02 to 0.05 on this scale. Measured at all points of the grid: 1.5e-16 in
# double and 3.4e-8 in single precision.
TOLERANCE = {"double": 1e-13, "single": 1e-6}


def test_gauss_pulse_agrees_with_cruna(tmp_path, precision):
    # After 100 steps the pulse has traveled 0.69 m and crossed the periodic boundary.
    discretization = {**CASE["discretization"], "precision": precision}
    io = {"directory": str(tmp_path / "output")}
    folder = crunja.run({**CASE, "discretization": discretization, "io": io})
    data = crunja.read(folder, snapshots=-1)

    amplitude = data.settings["initial_condition"]["amplitude"]
    material = data.settings["material"]
    velocity_scale = amplitude / (material["rho0"] * material["c0"])
    with h5py.File(REFERENCE) as reference:
        assert data.step[0] == reference.attrs["step"]
        points = (slice(None, None, reference.attrs["every"]),) * 3
        for name in ("pressure", "velocity_1", "velocity_2", "velocity_3"):
            scale = amplitude if name == "pressure" else velocity_scale
            field = data.fields[name][0][points]
            difference = np.abs(field - reference[name][()]) / scale
            assert difference.max() < TOLERANCE[precision], name
