import copy
import logging
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers.exact import plane_wave

import crunja
from crunja import registry
from crunja.diff import central_coefficients
from crunja.diff.explicit_central import make_diff_o2, make_diff_o4, make_diff_o6
from crunja.filter.pade_central import make_explicit_filter_o6
from crunja.parallelism.single import make_fill_edge
from crunja.settings import SettingsError, apply_precision, resolve_material
from crunja.simulation import Simulation, advance, build
from crunja.state import zeros_state
from crunja.time.rk4 import rk4_step

MATERIAL = resolve_material(rho0=1.204, p0=101325.0, gamma=1.4)
C0 = MATERIAL.c0
NAMES = ("pressure", "velocity_1", "velocity_2", "velocity_3")
SIGMA_RK4 = 2 * math.sqrt(2)


def case(
    minimal_settings,
    *,
    n=(16, 16, 16),
    precision="single",
    diff="explicit_central_o6",
    filter_=None,
    every=(1, 1, 1),
    x_max=(1.0, 1.0, 1.0),
    steps=10,
    cfl=0.5,
    dt=None,
):
    """Settings for a small run: a pulse that fits the box, no filter by default."""
    s = copy.deepcopy(minimal_settings)
    s["geometry"].update(n=list(n), x_max=list(x_max))
    s["discretisation"].update(precision=precision, diff=diff)
    s["initial_condition"]["gauss_width"] = 1.5
    del s["filter"]
    if filter_ is not None:
        s["filter"] = {"name": filter_, "every": list(every)}
    s["time"] = (
        {"steps": steps, "cfl": cfl} if dt is None else {"steps": steps, "dt": dt}
    )
    return s


def along(axis, values, grid):
    """Broadcast values along one axis to a field of the grid's shape and type."""
    shape = [1, 1, 1]
    shape[axis] = grid.n[axis]
    return jnp.asarray(np.broadcast_to(np.reshape(values, shape), grid.n), grid.dtype)


def nodes(grid, axis):
    return grid.x_min[axis] + np.arange(grid.n[axis]) * grid.dx[axis]


def plane_wave_block(axis, k):
    """Initial condition: a plane wave of amplitude 1 travelling along one axis."""

    def block(grid, equations, params, options):
        p, u = plane_wave(
            nodes(grid, axis), 0.0, amplitude=1.0, k=k, rho0=MATERIAL.rho0, c0=C0
        )
        state = zeros_state(grid, equations.fields)
        state["pressure"] = along(axis, p, grid)
        state[f"velocity_{axis + 1}"] = along(axis, u, grid)
        return state

    return block


def plane_wave_error(settings, axis):
    """Largest pressure error after the run of a plane wave with one box length."""
    k = 2 * math.pi
    sim = build(settings, initial_condition=plane_wave_block(axis, k))
    steps = sim.settings.time.steps
    state = advance(sim.step, sim.initial_state, sim.params, 1, steps)
    exact, _ = plane_wave(
        nodes(sim.grid, axis),
        steps * sim.dt,
        amplitude=1.0,
        k=k,
        rho0=MATERIAL.rho0,
        c0=C0,
    )
    error = np.asarray(state["pressure"], np.float64) - np.asarray(
        along(axis, exact, sim.grid)
    )
    return float(np.abs(error).max())


def noise_block(seed):
    """Initial condition: random numbers in every field."""

    def block(grid, equations, params, options):
        rng = np.random.default_rng(seed)
        return {
            f.name: jnp.asarray(rng.standard_normal(grid.n), grid.dtype)
            for f in equations.fields
        }

    return block


def odd_even_block(axis, amplitude=1.0):
    """Initial condition: the pressure oscillation (-1)^i along one axis."""

    def block(grid, equations, params, options):
        state = zeros_state(grid, equations.fields)
        state["pressure"] = along(
            axis, amplitude * (-1.0) ** np.arange(grid.n[axis]), grid
        )
        return state

    return block


def stencil_limit(order, spacings):
    """Largest stable c0 dt of RK4 with a central stencil on the given spacings."""
    theta = np.linspace(0.0, math.pi, 200_001)
    c = central_coefficients(order)
    kappa = max(2 * sum(ck * np.sin(k * theta) for k, ck in enumerate(c, 1)))
    return SIGMA_RK4 / (kappa * math.sqrt(sum(1 / dx**2 for dx in spacings)))


# --- building -----------------------------------------------------------------------


def test_exports():
    assert crunja.build is build and crunja.advance is advance
    assert crunja.Simulation is Simulation


def test_import_registers_the_built_in_blocks():
    assert "explicit_central_o6" in registry.available("diff")
    assert "explicit_central_o10" in registry.available("filter")
    assert "linear_acoustic_p_u" in registry.available("equations")
    assert "rk4" in registry.available("time")
    assert "gauss_pulse" in registry.available("initial_condition")
    assert "single" in registry.available("parallelism")


def test_build_returns_a_simulation(minimal_settings, precision):
    sim = build(case(minimal_settings, precision=precision))
    dtype = apply_precision(precision)
    assert isinstance(sim, Simulation)
    assert sim.grid.n == (16, 16, 16) and sim.grid.dtype == dtype
    assert tuple(f.name for f in sim.fields) == NAMES
    assert set(sim.initial_state) == set(NAMES) and set(sim.params) == {"rho0", "c0"}
    assert all(
        v.shape == (16, 16, 16) and v.dtype == dtype for v in sim.initial_state.values()
    )
    assert float(sim.initial_state["pressure"].max()) == pytest.approx(10.0, rel=1e-6)
    assert isinstance(sim.dt, float) and isinstance(sim.cfl, float)
    assert sim.settings.time.steps == 10


def test_build_takes_loaded_settings_and_a_file(minimal_settings, tmp_path):
    s = case(minimal_settings)
    lines = []
    for section, table in s.items():
        lines.append(f"[{section}]")
        for key, value in table.items():
            text = str(value).lower() if isinstance(value, bool) else repr(value)
            lines.append(f"{key} = {text}".replace("'", '"'))
    path = tmp_path / "settings.toml"
    path.write_text("\n".join(lines))
    from_mapping = build(s)
    assert build(path).dt == from_mapping.dt
    assert build(str(path)).dt == from_mapping.dt
    assert build(crunja.load_settings(s)).dt == from_mapping.dt


def test_unknown_block_keyword_is_refused(minimal_settings):
    with pytest.raises(TypeError, match="initial_conditions"):
        build(case(minimal_settings), initial_conditions=noise_block(0))


def test_no_active_axis_is_an_error(minimal_settings):
    called = []

    def block(grid, equations, params, options):
        called.append(True)
        return zeros_state(grid, equations.fields)

    with pytest.raises(SettingsError, match=r"^geometry\.n: "):
        build(case(minimal_settings, n=(1, 1, 1)), initial_condition=block)
    assert not called  # refused before any block runs


def test_block_passed_directly_replaces_name(minimal_settings):
    s = case(minimal_settings)
    s["initial_condition"]["name"] = "no_such_block"
    sim = build(s, initial_condition=noise_block(3))
    expected = np.random.default_rng(3).standard_normal((16, 16, 16)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(sim.initial_state["pressure"]), expected)


def test_user_registered_block_by_name(minimal_settings):
    saved = dict(registry._REGISTRY["initial_condition"])
    try:
        registry.register("initial_condition", "my_noise")(noise_block(4))
        s = case(minimal_settings)
        s["initial_condition"] = {"name": "my_noise"}
        sim = build(s)
    finally:
        registry._REGISTRY["initial_condition"].clear()
        registry._REGISTRY["initial_condition"].update(saved)
    expected = np.random.default_rng(4).standard_normal((16, 16, 16)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(sim.initial_state["pressure"]), expected)


@pytest.mark.parametrize(
    ("section", "key", "kind"),
    [
        ("discretisation", "diff", "diff"),
        ("discretisation", "time", "time"),
        ("equations", "name", "equations"),
        ("initial_condition", "name", "initial_condition"),
        ("parallelism", "name", "parallelism"),
        ("filter", "name", "filter"),
    ],
)
def test_unknown_block_name_lists_available(minimal_settings, section, key, kind):
    s = case(minimal_settings, filter_="explicit_central_o6")
    s[section][key] = "explicit_o7"
    with pytest.raises(SettingsError) as err:
        build(s)
    message = str(err.value)
    assert message.startswith(f"{section}.{key}: no {kind} block named 'explicit_o7'")
    assert "available: " + ", ".join(registry.available(kind)) in message


def test_other_blocks_passed_directly(minimal_settings):
    from crunja.equations.linear_acoustic_p_u import LINEAR_ACOUSTIC_P_U
    from crunja.parallelism.single import make_fill_edge

    used = []

    def make_diff(grid, fill_edge):
        used.append("diff")
        return make_diff_o2(grid, fill_edge)

    def parallelism(grid):
        used.append("parallelism")
        return make_fill_edge(grid)

    s = case(minimal_settings)
    for section, key in (
        ("discretisation", "diff"),
        ("parallelism", "name"),
        ("equations", "name"),
    ):
        s[section][key] = "no_such_block"
    sim = build(
        s, diff=make_diff, parallelism=parallelism, equations=LINEAR_ACOUSTIC_P_U
    )
    assert used == ["parallelism", "diff"]
    assert tuple(f.name for f in sim.fields) == NAMES


@pytest.mark.parametrize("kind", ["filter", "time"])
def test_none_as_a_block_is_refused(minimal_settings, kind):
    with pytest.raises(TypeError, match=f"None for the block '{kind}'"):
        build(case(minimal_settings), **{kind: None})


def test_step_that_changes_a_field_type_is_refused(minimal_settings):
    def stepper(rhs, state, params, t, dt):
        return {name: value.astype(jnp.float16) for name, value in state.items()}

    with pytest.raises(
        ValueError, match="one step must keep the shape and type.*float16"
    ):
        build(case(minimal_settings), time=stepper)


def test_step_that_drops_a_field_is_refused(minimal_settings):
    def stepper(rhs, state, params, t, dt):
        return {"pressure": state["pressure"]}

    with pytest.raises(ValueError, match="one step must return the fields"):
        build(case(minimal_settings), time=stepper)


@pytest.mark.parametrize("speed", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_signal_speed_is_refused(minimal_settings, speed):
    from crunja.equations.linear_acoustic_p_u import LINEAR_ACOUSTIC_P_U

    equations = LINEAR_ACOUSTIC_P_U._replace(
        max_signal_speed=lambda state, params: jnp.asarray(speed)
    )
    with pytest.raises(ValueError, match="largest signal speed"):
        build(case(minimal_settings), equations=equations)


@pytest.mark.parametrize("limit", [0.0, -2.0, float("nan"), "2.8"])
def test_invalid_stability_data_is_refused(minimal_settings, limit):
    def stepper(rhs, state, params, t, dt):
        return rk4_step(rhs, state, params, t, dt)

    stepper.imaginary_stability_limit = limit
    with pytest.raises(ValueError, match="imaginary_stability_limit"):
        build(case(minimal_settings), time=stepper)


def test_stability_data_may_be_a_numpy_number_but_no_bool(minimal_settings, caplog):
    def stepper(rhs, state, params, t, dt):
        return rk4_step(rhs, state, params, t, dt)

    def stable_up_to(limit):
        """Return the numbers logged about the stability, with all their digits."""
        stepper.imaginary_stability_limit = limit
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="crunja"):
            build(case(minimal_settings), time=stepper)
        (record,) = (r for r in caplog.records if "stable up to" in r.msg)
        return [float(number) for number in record.args]

    # Converted first: the limit is computed in double precision in both cases.
    limit = np.float32(2.8)
    assert stable_up_to(limit) == stable_up_to(float(limit))
    stepper.imaginary_stability_limit = True
    with pytest.raises(ValueError, match="imaginary_stability_limit"):
        build(case(minimal_settings), time=stepper)


def test_initial_condition_with_wrong_fields_is_refused(minimal_settings):
    def block(grid, equations, params, options):
        state = zeros_state(grid, equations.fields)
        del state["velocity_2"]
        return state

    with pytest.raises(ValueError, match="initial condition.*velocity_2"):
        build(case(minimal_settings), initial_condition=block)


def test_initial_condition_with_wrong_shape_or_type_is_refused(minimal_settings):
    def wrong_shape(grid, equations, params, options):
        state = zeros_state(grid, equations.fields)
        state["pressure"] = jnp.zeros((16, 16, 8), grid.dtype)
        return state

    def wrong_type(grid, equations, params, options):
        state = zeros_state(grid, equations.fields)
        state["pressure"] = jnp.zeros(grid.n, jnp.int32)
        return state

    for block in (wrong_shape, wrong_type):
        with pytest.raises(ValueError, match="initial condition.*pressure"):
            build(case(minimal_settings), initial_condition=block)


# --- time step and CFL number -------------------------------------------------------


def test_dt_from_cfl(minimal_settings):
    sim = build(case(minimal_settings, n=(16, 24, 32), steps=1, cfl=0.25))
    assert sim.dt == pytest.approx(0.25 * (1 / 32) / C0, rel=1e-6)
    assert sim.cfl == pytest.approx(0.25, rel=1e-6)


def test_cfl_is_reported(minimal_settings, caplog):
    dt = 2.0e-5
    with caplog.at_level(logging.INFO, logger="crunja"):
        sim = build(case(minimal_settings, steps=1, dt=dt))
    assert sim.dt == dt
    assert sim.cfl == pytest.approx(C0 * dt * 16, rel=1e-6)
    assert any(f"{sim.cfl:.4g}" in record.getMessage() for record in caplog.records)


def test_dt_ignores_inactive_axes(minimal_settings):
    # A 2D run whose box is 1 mm long along x3: that spacing plays no part.
    s = case(minimal_settings, n=(32, 32, 1), x_max=(1.0, 1.0, 1e-3), steps=1, cfl=0.5)
    assert build(s).dt == pytest.approx(0.5 * (1 / 32) / C0, rel=1e-6)


@pytest.mark.parametrize(
    ("diff", "n", "limit"),
    [
        ("explicit_central_o6", (16, 16, 16), 1.030),
        ("explicit_central_o2", (16, 16, 16), 1.633),
        ("explicit_central_o6", (16, 16, 1), 1.261),
        ("explicit_central_o4", (16, 1, 1), 2.061),
    ],
)
def test_cfl_limits(minimal_settings, diff, n, limit):
    def at(factor):
        return build(
            case(minimal_settings, n=n, diff=diff, steps=1, cfl=factor * limit)
        )

    # More than 5 % above the limit: refused, naming the largest stable CFL number.
    with pytest.raises(SettingsError, match=r"^time\.cfl: ") as err:
        at(1.06)
    assert f"{limit:.3f}" in str(err.value)
    # From 90 % to 105 % of the limit: the run starts with a warning that points at
    # the call of build.
    for factor in (1.04, 0.91):
        with pytest.warns(UserWarning, match="stability limit") as caught:
            at(factor)
        assert caught[0].filename == __file__
    # Below 90 %: no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        at(0.89)


def test_dt_above_the_limit_names_time_dt(minimal_settings):
    limit = stencil_limit(6, (1 / 16,) * 3) / C0
    with pytest.raises(SettingsError, match=r"^time\.dt: "):
        build(case(minimal_settings, steps=1, dt=1.06 * limit))


def test_cfl_limit_on_unequal_spacings(minimal_settings):
    # n = (16, 24, 32) on the unit cube: the limit follows sqrt(Σ 1/dx_i²), which
    # allows a larger CFL number than three spacings of the smallest size (1.030).
    spacings = (1 / 16, 1 / 24, 1 / 32)
    limit = stencil_limit(6, spacings) / min(spacings)
    assert limit > 1.25
    with pytest.raises(SettingsError, match=r"^time\.cfl: "):
        build(case(minimal_settings, n=(16, 24, 32), steps=1, cfl=1.06 * limit))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build(case(minimal_settings, n=(16, 24, 32), steps=1, cfl=0.89 * limit))


def test_block_without_stability_data_is_only_reported(minimal_settings, caplog):
    def my_stepper(rhs, state, params, t, dt):
        return rk4_step(rhs, state, params, t, dt)

    with warnings.catch_warnings(), caplog.at_level(logging.INFO, logger="crunja"):
        warnings.simplefilter("error", UserWarning)
        sim = build(case(minimal_settings, steps=1, cfl=3.0), time=my_stepper)
    assert sim.cfl == pytest.approx(3.0, rel=1e-6)
    assert any("imaginary_stability_limit" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("make", "order", "expected"),
    [(make_diff_o2, 2, 1.0), (make_diff_o4, 4, 1.37222), (make_diff_o6, 6, 1.58598)],
)
def test_max_modified_wavenumber_of_the_central_stencils(make, order, expected):
    # The largest value of 2 Σ_k c_k sin(k θ), recomputed from the coefficients.
    theta = np.linspace(0.0, math.pi, 2_000_001)
    c = central_coefficients(order)
    recomputed = max(2 * sum(ck * np.sin(k * theta) for k, ck in enumerate(c, 1)))
    assert make.max_modified_wavenumber == pytest.approx(recomputed, abs=1e-10)
    assert make.max_modified_wavenumber == pytest.approx(expected, abs=1e-5)


@pytest.mark.slow
@pytest.mark.requires_x64
@pytest.mark.parametrize(
    ("diff", "limit"), [("explicit_central_o2", 1.633), ("explicit_central_o6", 1.030)]
)
def test_stability_limit_is_sharp(minimal_settings, diff, limit):
    # Noise on every wavenumber, no filter, 200 steps. The acoustic energy cannot
    # grow below the limit (RK4 only damps there); just above it, it grows by many
    # orders of magnitude.
    def energy(state):
        kinetic = sum(jnp.sum(state[name] ** 2) for name in NAMES[1:])
        potential = jnp.sum(state["pressure"] ** 2) / (MATERIAL.rho0 * C0) ** 2
        return float(kinetic + potential)

    def growth(factor):
        s = case(minimal_settings, diff=diff, precision="double", cfl=factor * limit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sim = build(s, initial_condition=noise_block(5))
        state = advance(sim.step, sim.initial_state, sim.params, 1, 200)
        return energy(state) / energy(sim.initial_state)

    assert growth(0.98) <= 1.0 + 1e-9
    assert growth(1.04) > 1e6


# --- the step and the time loop -----------------------------------------------------


def test_advance_matches_python_loop(minimal_settings, precision):
    s = case(
        minimal_settings,
        precision=precision,
        filter_="explicit_central_o6",
        every=(1, 2, 3),
    )
    sim = build(s)
    looped = sim.initial_state
    step = jax.jit(sim.step)
    for n in range(1, 6):
        looped = step(looped, sim.params, n)
    advanced = advance(sim.step, sim.initial_state, sim.params, 1, 5)
    for name in NAMES:
        scale = float(jnp.max(jnp.abs(looped[name]))) + 1e-30
        np.testing.assert_allclose(
            np.asarray(advanced[name]),
            np.asarray(looped[name]),
            rtol=0,
            atol=1e-5 * scale,
        )


def test_advance_in_two_parts_equals_one(minimal_settings):
    # As a run does between two snapshots: the step numbers go on, also for the filter.
    s = case(minimal_settings, filter_="explicit_central_o6", every=(2, 3, 1))
    sim = build(s)
    once = advance(sim.step, sim.initial_state, sim.params, 1, 6)
    half = advance(sim.step, sim.initial_state, sim.params, 1, 3)
    twice = advance(sim.step, half, sim.params, 4, 3)
    for name in NAMES:
        np.testing.assert_array_equal(np.asarray(once[name]), np.asarray(twice[name]))


def test_advance_of_zero_steps_returns_the_state(minimal_settings):
    sim = build(case(minimal_settings))
    same = advance(sim.step, sim.initial_state, sim.params, 1, 0)
    np.testing.assert_array_equal(
        np.asarray(same["pressure"]), np.asarray(sim.initial_state["pressure"])
    )


@pytest.mark.parametrize(
    ("first_step", "n_steps"), [(1, -1), (1, 1.5), (1, True), (1.0, 2)]
)
def test_advance_refuses_invalid_step_numbers(minimal_settings, first_step, n_steps):
    sim = build(case(minimal_settings))
    with pytest.raises(ValueError, match="n_steps"):
        advance(sim.step, sim.initial_state, sim.params, first_step, n_steps)


def test_advance_compiles_once_for_every_first_step(minimal_settings):
    # A run calls advance block by block: a new first step, state or parameters must
    # not compile the loop again. The stepper below runs in Python once per trace.
    traces = []

    def stepper(rhs, state, params, t, dt):
        traces.append(1)
        return rk4_step(rhs, state, params, t, dt)

    sim = build(case(minimal_settings), time=stepper)
    traces.clear()  # build traces the step once to check it
    state = advance(sim.step, sim.initial_state, sim.params, 1, 3)
    state = advance(sim.step, state, sim.params, 4, 3)
    state = advance(
        sim.step, state, {**sim.params, "c0": 2 * sim.params["c0"]}, np.int64(7), 3
    )
    advance(sim.step, state, sim.params, jnp.asarray(10), 3)
    assert len(traces) == 1


def test_compiled_loops_do_not_pile_up():
    # Only the most recent compiled loops are kept, so step functions of runs that
    # are no longer used can be freed, with their grids and blocks.
    import gc
    import weakref

    state = {"y": jnp.zeros(3, jnp.float32)}
    alive = []
    for _ in range(40):

        def step(state, params, n):
            return state

        advance(step, state, {}, 1, 1)
        alive.append(weakref.ref(step))
    del step
    gc.collect()
    assert sum(ref() is not None for ref in alive) <= 16


def test_step_passes_the_start_time_of_the_step(minimal_settings):
    seen = []

    def stepper(rhs, state, params, t, dt):
        seen.append((t, dt))
        return state

    sim = build(case(minimal_settings, steps=1, dt=1.0e-5), time=stepper)
    seen.clear()  # build traces the step once to check it
    sim.step(sim.initial_state, sim.params, 1)
    sim.step(sim.initial_state, sim.params, 4)
    (t1, dt1), (t4, _) = seen
    assert float(t1) == 0.0 and t1.dtype == np.float32 and dt1 == 1.0e-5
    assert float(t4) == pytest.approx(3.0e-5, rel=1e-6)


def test_filter_schedule(minimal_settings):
    # The grid-scale oscillation is not moved by central differences, so only the
    # filter removes it: with every = 2 it survives step 1 and is gone after step 2.
    s = case(minimal_settings, filter_="explicit_central_o6", every=(2, 2, 2))
    sim = build(s, initial_condition=odd_even_block(0))
    after_1 = advance(sim.step, sim.initial_state, sim.params, 1, 1)
    after_2 = advance(sim.step, sim.initial_state, sim.params, 1, 2)
    assert float(jnp.max(jnp.abs(after_1["pressure"]))) == pytest.approx(1.0, abs=1e-5)
    assert float(jnp.max(jnp.abs(after_2["pressure"]))) < 1e-5


def test_filter_interval_of_three(minimal_settings):
    s = case(minimal_settings, filter_="explicit_central_o6", every=(1, 1, 3))
    sim = build(s, initial_condition=odd_even_block(2))
    for n_steps, expected in ((1, 1.0), (2, 1.0), (3, 0.0), (5, 0.0)):
        state = advance(sim.step, sim.initial_state, sim.params, 1, n_steps)
        assert float(jnp.max(jnp.abs(state["pressure"]))) == pytest.approx(
            expected, abs=1e-5
        )


def test_filter_block_without_a_filter_section(minimal_settings):
    # Passed directly for settings without [filter]: no options, every step.
    from crunja.filter.pade_central import make_explicit_filter_o6

    seen = []

    def make_filter(options, grid, fill_edge):
        seen.append(dict(options))
        return make_explicit_filter_o6(options, grid, fill_edge)

    sim = build(
        case(minimal_settings), filter=make_filter, initial_condition=odd_even_block(1)
    )
    state = advance(sim.step, sim.initial_state, sim.params, 1, 1)
    assert seen == [{}]
    assert float(jnp.max(jnp.abs(state["pressure"]))) < 1e-5


def test_filter_off_in_one_direction(minimal_settings):
    s = case(minimal_settings, filter_="explicit_central_o6", every=(1, 0, 1))
    survives = build(s, initial_condition=odd_even_block(1))
    removed = build(s, initial_condition=odd_even_block(0))
    state = advance(survives.step, survives.initial_state, survives.params, 1, 3)
    assert float(jnp.max(jnp.abs(state["pressure"]))) == pytest.approx(1.0, abs=1e-5)
    state = advance(removed.step, removed.initial_state, removed.params, 1, 3)
    assert float(jnp.max(jnp.abs(state["pressure"]))) < 1e-5


def test_no_filter_section_means_no_filter(minimal_settings):
    sim = build(case(minimal_settings), initial_condition=odd_even_block(0))
    state = advance(sim.step, sim.initial_state, sim.params, 1, 3)
    assert float(jnp.max(jnp.abs(state["pressure"]))) == pytest.approx(1.0, abs=1e-5)


def test_single_precision_stays_single_with_x64_on(minimal_settings, precision):
    # A single-precision run stays single also when JAX's 64-bit switch is on.
    dtype = apply_precision(precision)
    s = case(
        minimal_settings,
        precision=precision,
        filter_="explicit_central_o6",
        every=(1, 2, 1),
    )
    sim = build(s)
    state = advance(sim.step, sim.initial_state, sim.params, 1, 4)
    assert all(v.dtype == dtype for v in state.values())
    assert all(v.dtype == dtype for v in sim.params.values())


@pytest.mark.requires_x64
def test_gradient_through_advance_is_finite_and_nonzero(minimal_settings):
    # Guards that the time loop stays differentiable, also through the filter schedule.
    s = case(
        minimal_settings,
        precision="double",
        filter_="explicit_central_o6",
        every=(1, 2, 1),
    )
    sim = build(s)

    def energy(c0):
        state = advance(sim.step, sim.initial_state, {**sim.params, "c0": c0}, 1, 5)
        return jnp.sum(state["pressure"] ** 2)

    g = jax.grad(energy)(sim.params["c0"])
    assert jnp.isfinite(g) and g != 0
    # against a central finite difference
    h = 1e-3
    c0 = sim.params["c0"]
    assert float(g) == pytest.approx(
        float((energy(c0 + h) - energy(c0 - h)) / (2 * h)), rel=1e-5
    )


# --- verification against exact solutions --------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_x64
@pytest.mark.parametrize("n_other", [(8, 8), (8, 1)])
def test_plane_wave_fourth_order_overall(minimal_settings, n_other):
    # explicit_central_o6 with RK4 at CFL 1, where the error of the time stepping
    # dominates that of the sixth-order stencil: a wave along x1, run over a quarter
    # of the box, converges with fourth order. The second case is the same run in 2D.
    errors = [
        plane_wave_error(
            case(
                minimal_settings,
                n=(n, *n_other),
                precision="double",
                steps=n // 4,
                cfl=1.0,
            ),
            0,
        )
        for n in (16, 32)
    ]
    assert 3.7 < math.log2(errors[0] / errors[1]) < 4.6


@pytest.mark.slow
@pytest.mark.requires_x64
def test_plane_wave_second_order_in_space(minimal_settings):
    # explicit_central_o2 at CFL 0.05, so the spatial error dominates.
    errors = [
        plane_wave_error(
            case(
                minimal_settings,
                n=(n, 8, 8),
                diff="explicit_central_o2",
                precision="double",
                steps=5 * n,
                cfl=0.05,
            ),
            0,
        )
        for n in (16, 32)
    ]
    assert 1.8 < math.log2(errors[0] / errors[1]) < 2.2


@pytest.mark.requires_x64
def test_plane_wave_on_unequal_grid(minimal_settings):
    # A wave along x2 with 24 points per wavelength: the error is the same on a grid
    # with other sizes and spacings along x1 and x3.
    dt = 0.25 * (1 / 32) / C0
    unequal = plane_wave_error(
        case(minimal_settings, n=(16, 24, 32), precision="double", steps=20, dt=dt), 1
    )
    equal = plane_wave_error(
        case(minimal_settings, n=(24, 24, 24), precision="double", steps=20, dt=dt), 1
    )
    assert 0 < unequal < 1e-3
    assert unequal == pytest.approx(equal, rel=1e-6)


@pytest.mark.requires_x64
def test_2d_run_equals_3d_run_constant_along_x3(minimal_settings):
    # A 2D run equals every x3-plane of a 3D run whose initial state does not depend
    # on x3; the x3-derivative and the filter along x3 change nothing there.
    def block(grid, equations, params, options):
        x1 = 2 * math.pi * nodes(grid, 0)[:, None, None]
        x2 = 2 * math.pi * nodes(grid, 1)[None, :, None]
        state = zeros_state(grid, equations.fields)
        p = np.sin(x1) * np.cos(2 * x2) + 0.5 * np.cos(3 * x1 + x2)
        state["pressure"] = jnp.asarray(np.broadcast_to(p, grid.n), grid.dtype)
        state["velocity_2"] = jnp.asarray(
            np.broadcast_to(1e-3 * np.sin(x1 - x2), grid.n), grid.dtype
        )
        return state

    dt = 0.3 * (1 / 32) / C0
    kwargs = dict(precision="double", filter_="explicit_central_o10", steps=10, dt=dt)
    flat = build(
        case(minimal_settings, n=(32, 32, 1), **kwargs), initial_condition=block
    )
    full = build(
        case(minimal_settings, n=(32, 32, 12), **kwargs), initial_condition=block
    )
    state_2d = advance(flat.step, flat.initial_state, flat.params, 1, 10)
    state_3d = advance(full.step, full.initial_state, full.params, 1, 10)
    for name in NAMES:
        scale = float(jnp.max(jnp.abs(state_2d[name]))) or 1.0
        np.testing.assert_allclose(
            np.asarray(state_3d[name]),
            np.broadcast_to(np.asarray(state_2d[name]), (32, 32, 12)),
            rtol=0,
            atol=1e-12 * scale,
        )
    assert not np.asarray(state_2d["velocity_3"]).any()
    assert not np.asarray(state_3d["velocity_3"]).any()


def test_stepper_call_is_the_step_without_the_filter(minimal_settings):
    sim = build(case(minimal_settings, filter_="explicit_central_o6"))
    unfiltered = build(case(minimal_settings))
    state, n = sim.initial_state, jnp.asarray(3, jnp.int32)
    stepped = sim.stepper_call(state, sim.params, n)
    expected = unfiltered.step(state, sim.params, n)
    filtered = sim.step(state, sim.params, n)
    for name in state:
        np.testing.assert_array_equal(stepped[name], expected[name])
    assert any(not np.array_equal(filtered[name], stepped[name]) for name in state)


def step_equations(sim):
    """The operations of one step, in the order in which JAX traces them."""
    return jax.make_jaxpr(sim.step)(
        sim.initial_state, sim.params, jnp.asarray(1, jnp.int32)
    ).eqns


@pytest.mark.parametrize("every", [(1, 1, 1), (0, 1, 0), (2, 2, 2)])
def test_filter_is_kept_apart_from_the_time_stepper(minimal_settings, every):
    # Stand-ins that are easy to find in the traced step: cos is the time stepper,
    # sin the filter. All fields pass one barrier between the two.
    def stepper(rhs, state, params, t, dt):
        return {name: jnp.cos(value) for name, value in state.items()}

    def make_filter(options, grid, fill_edge):
        return lambda field, axis: jnp.sin(field)

    s = case(minimal_settings, filter_="explicit_central_o6", every=every)
    equations = step_equations(build(s, time=stepper, filter=make_filter))
    names = [e.primitive.name for e in equations]
    assert names.count("optimization_barrier") == 1
    barrier = equations[names.index("optimization_barrier")]
    stepped = [e.outvars[0] for e in equations if e.primitive.name == "cos"]
    assert len(stepped) == len(NAMES)
    assert set(barrier.invars) == set(stepped)
    # The filter gets what leaves the barrier, never the fields before it.
    filtering = [e for e in equations if e.primitive.name in ("sin", "cond")]
    read = {v for e in filtering for v in e.invars if not hasattr(v, "val")}
    assert set(barrier.outvars) <= read
    assert not read & set(stepped)


@pytest.mark.parametrize(
    ("n", "filter_", "every"),
    [
        ((16, 16, 16), None, (1, 1, 1)),
        ((16, 16, 16), "explicit_central_o6", (0, 0, 0)),
        ((16, 16, 1), "explicit_central_o6", (0, 0, 1)),
    ],
)
def test_step_without_a_filter_has_no_barrier(minimal_settings, n, filter_, every):
    sim = build(case(minimal_settings, n=n, filter_=filter_, every=every))
    names = [e.primitive.name for e in step_equations(sim)]
    assert "optimization_barrier" not in names


def test_barrier_changes_results_and_gradients_only_by_rounding(
    minimal_settings, precision
):
    # The same step put together here without a barrier, in the same compiled loop.
    s = case(minimal_settings, precision=precision, filter_="explicit_central_o6")
    sim = build(s)
    filter_ = make_explicit_filter_o6({}, sim.grid, make_fill_edge(sim.grid))

    def step_without_barrier(state, params, n):
        state = sim.stepper_call(state, params, n)
        for axis in range(3):
            state = {name: filter_(value, axis) for name, value in state.items()}
        return state

    def energy(c0, step):
        state = advance(step, sim.initial_state, {**sim.params, "c0": c0}, 1, 5)
        return jnp.sum(state["pressure"] ** 2), state

    run = jax.value_and_grad(energy, has_aux=True)
    (_, state), gradient = run(sim.params["c0"], sim.step)
    (_, expected), expected_gradient = run(sim.params["c0"], step_without_barrier)
    eps = float(jnp.finfo(sim.grid.dtype).eps)
    for name in NAMES:
        scale = float(jnp.max(jnp.abs(expected[name])))
        np.testing.assert_allclose(
            state[name], expected[name], rtol=0, atol=20 * eps * scale
        )
    assert float(gradient) != 0
    assert float(gradient) == pytest.approx(float(expected_gradient), rel=1e3 * eps)


def test_block_that_is_no_equation_set(minimal_settings, monkeypatch):
    monkeypatch.setitem(registry._REGISTRY["equations"], "plain", lambda: None)
    s = case(minimal_settings)
    with pytest.raises(TypeError, match="'equations'.*EquationSet.*function"):
        build(s, equations=lambda: None)
    s["equations"]["name"] = "plain"
    with pytest.raises(
        SettingsError, match=r"^equations\.name: .*'plain'.*EquationSet.*function"
    ):
        build(s)


@pytest.mark.requires_x64
@pytest.mark.parametrize("n", [(8, 9, 10), (9, 8, 1)])
@pytest.mark.parametrize("wrt", ["state", "rho0", "c0 as a field"])
def test_gradient_through_advance_against_finite_differences(minimal_settings, n, wrt):
    # Gradients with respect to the state are what checkpointing and an adjoint run
    # need; a parameter may also differ from point to point.
    s = case(
        minimal_settings,
        n=n,
        precision="double",
        filter_="explicit_central_o6",
        every=(1, 2, 1),
    )
    sim = build(s, initial_condition=noise_block(1))
    z0 = MATERIAL.rho0 * C0
    rng = np.random.default_rng(2)

    def energy(state, params):
        after = advance(sim.step, state, params, 1, 4)
        u2 = sum(jnp.sum(after[f"velocity_{i}"] ** 2) for i in (1, 2, 3))
        return jnp.sum(after["pressure"] ** 2) + z0**2 * u2

    if wrt == "state":
        x = sim.initial_state
        direction = {k: jnp.asarray(rng.standard_normal(n)) for k in NAMES}
        h = 1e-3

        def function(x):
            return energy(x, sim.params)

    else:
        key = wrt.split()[0]
        shape = n if wrt.endswith("field") else ()
        x = jnp.broadcast_to(sim.params[key], shape)
        direction = x * jnp.asarray(1 + 0.1 * rng.standard_normal(shape))
        h = 1e-5

        def function(x):
            return energy(sim.initial_state, {**sim.params, key: x})

    def moved(scale):
        return function(jax.tree.map(lambda a, d: a + scale * d, x, direction))

    gradient = jax.grad(function)(x)
    along_direction = sum(
        float(jnp.sum(g * d))
        for g, d in zip(
            jax.tree.leaves(gradient), jax.tree.leaves(direction), strict=True
        )
    )
    expected = float((moved(h) - moved(-h)) / (2 * h))
    assert expected != 0
    assert along_direction == pytest.approx(expected, rel=1e-6)
