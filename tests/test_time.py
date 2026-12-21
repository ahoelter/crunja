import math

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from crunja import registry
from crunja.settings import apply_precision
from crunja.time import Stepper
from crunja.time.rk4 import rk4_step


def scalar_state(value, dtype):
    return {"y": jnp.asarray(value, dtype=dtype)}


def test_is_registered():
    assert registry.get("time", "rk4") is rk4_step
    stepper: Stepper = rk4_step
    assert callable(stepper)


@pytest.mark.requires_x64
def test_exact_for_cubic_in_time():
    # RK4 integrates a right-hand side that is a cubic in t exactly (Simpson's rule):
    # dy/dt = t³, y(0) = 0, one step dt = 1 gives y(1) = 1/4.
    def rhs(state, params, t):
        return {"y": jnp.ones_like(state["y"]) * t**3}

    y = rk4_step(rhs, scalar_state(0.0, np.float64), {}, jnp.asarray(0.0), 1.0)
    assert abs(float(y["y"]) - 0.25) < 1e-14


@pytest.mark.requires_x64
def test_fourth_order():
    # dy/dt = -y, y(0) = 1, to t = 1: error of exp(-1) falls by 2⁴ per halving of dt.
    def rhs(state, params, t):
        return {"y": -state["y"]}

    errors = []
    for steps in (10, 20):
        dt = 1.0 / steps
        state = scalar_state(1.0, np.float64)
        for n in range(steps):
            state = rk4_step(rhs, state, {}, jnp.asarray(n * dt), dt)
        errors.append(abs(float(state["y"]) - math.exp(-1.0)))
    assert 3.8 < math.log2(errors[0] / errors[1]) < 4.2


def test_stage_times():
    # Stage times t, t + dt/2, t + dt/2, t + dt (CRUNA rk_o4_e).
    seen = []

    def rhs(state, params, t):
        seen.append(float(t))
        return {"y": jnp.zeros_like(state["y"])}

    rk4_step(rhs, scalar_state(0.0, np.float32), {}, jnp.asarray(2.0, np.float32), 0.5)
    assert seen == [2.0, 2.25, 2.25, 2.5]


def test_matches_cruna_formula(precision):
    # CRUNA: k2 = rhs(q0 + dth*k1), k3 = rhs(q0 + dth*k2), k4 = rhs(q0 + dt*k3),
    # q1 = q0 + dt/6 * (k1 + 2*k2 + 2*k3 + k4), dth = dt * 0.5; per field.
    dtype = apply_precision(precision)
    rng = np.random.default_rng(0)
    a = jnp.asarray(rng.standard_normal((5, 6, 7)), dtype)

    def rhs(state, params, t):
        return {"p": params["k"] * state["v"] + t, "v": -a * state["p"]}

    state = {n: jnp.asarray(rng.standard_normal((5, 6, 7)), dtype) for n in ("p", "v")}
    params = {"k": jnp.asarray(1.5, dtype)}
    t, dt = jnp.asarray(0.25, dtype), 0.1
    dth = dt * 0.5
    k1 = rhs(state, params, t)
    k2 = rhs({n: state[n] + dth * k1[n] for n in state}, params, t + dth)
    k3 = rhs({n: state[n] + dth * k2[n] for n in state}, params, t + dth)
    k4 = rhs({n: state[n] + dt * k3[n] for n in state}, params, t + dt)
    new = rk4_step(rhs, state, params, t, dt)
    for n in state:
        expected = state[n] + dt / 6.0 * (k1[n] + 2 * k2[n] + 2 * k3[n] + k4[n])
        np.testing.assert_array_equal(np.asarray(new[n]), np.asarray(expected))


def test_all_fields_advance_and_dtype_kept(precision):
    dtype = apply_precision(precision)

    def rhs(state, params, t):
        return {name: jnp.ones_like(value) for name, value in state.items()}

    state = {n: jnp.zeros((4, 5, 6), dtype) for n in ("pressure", "velocity_1")}
    new = rk4_step(rhs, state, {}, jnp.zeros((), dtype), 0.5)
    assert set(new) == set(state)
    for value in new.values():
        assert value.shape == (4, 5, 6) and value.dtype == dtype
        np.testing.assert_allclose(np.asarray(value), 0.5)  # y' = 1 over dt = 0.5


def test_params_reach_the_rhs():
    def rhs(state, params, t):
        return {"y": params["rate"] * state["y"]}

    one = scalar_state(1.0, np.float32)
    slow = rk4_step(
        rhs, one, {"rate": jnp.asarray(0.0, np.float32)}, jnp.zeros(()), 0.1
    )
    fast = rk4_step(
        rhs, one, {"rate": jnp.asarray(1.0, np.float32)}, jnp.zeros(()), 0.1
    )
    assert float(slow["y"]) == 1.0 and float(fast["y"]) > 1.0


def rotation_step(dt, dtype):
    """Return the energy u² + v² after one RK4 step of size ``dt`` from (1, 0).

    The system du/dt = -v, dv/dt = u has the eigenvalues ±i, so ``dt`` is |λ| dt.
    """

    def rhs(state, params, t):
        return {"u": -state["v"], "v": state["u"]}

    state = {"u": jnp.asarray(1.0, dtype), "v": jnp.asarray(0.0, dtype)}
    new = rk4_step(rhs, state, {}, jnp.zeros((), dtype), dt)
    return float(new["u"] ** 2 + new["v"] ** 2)


def test_imaginary_stability_limit_is_two_sqrt_two():
    limit = rk4_step.imaginary_stability_limit
    assert limit == 2 * math.sqrt(2)
    # |R(iy)|² = 1 - y⁶/72 + y⁸/576 <= 1 exactly for y <= 2√2.
    y = np.linspace(0.0, 4.0, 400_001)
    z = 1j * y
    r = np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
    assert y[r <= 1 + 1e-12].max() == pytest.approx(limit, abs=1e-4)


@pytest.mark.requires_x64
def test_rk4_step_is_stable_up_to_its_limit():
    # The stepper itself: the energy of a rotation does not grow just below the
    # limit and grows just above it.
    limit = rk4_step.imaginary_stability_limit
    assert rotation_step(0.999 * limit, np.float64) <= 1.0
    assert rotation_step(1.001 * limit, np.float64) > 1.0


def test_works_under_jit(precision):
    dtype = apply_precision(precision)

    def rhs(state, params, t):
        return {"u": -state["v"], "v": state["u"] + t}

    state = {"u": jnp.ones((3, 4, 5), dtype), "v": jnp.zeros((3, 4, 5), dtype)}
    step = jax.jit(lambda s, t: rk4_step(rhs, s, {}, t, 0.1))
    new = step(state, jnp.asarray(0.5, dtype))
    eager = rk4_step(rhs, state, {}, jnp.asarray(0.5, dtype), 0.1)
    for n in state:
        assert new[n].dtype == dtype
        np.testing.assert_allclose(np.asarray(new[n]), np.asarray(eager[n]), rtol=1e-6)


@pytest.mark.requires_x64
def test_gradient():
    def rhs(state, params, t):
        return {"u": -params["c"] * state["v"], "v": params["c"] * state["u"]}

    def energy(state, params):
        new = rk4_step(rhs, state, params, jnp.asarray(0.0), 0.3)
        return new["u"] ** 2 + 3 * new["v"]

    state = {"u": jnp.asarray(0.7), "v": jnp.asarray(-0.2)}
    jax.test_util.check_grads(
        energy, (state, {"c": jnp.asarray(1.3)}), order=1, modes=["rev"]
    )


def test_weak_time_keeps_a_float32_state_single():
    def rhs(state, params, t):
        return {"y": state["y"] * t}

    state = scalar_state(1.0, np.float32)
    for t in (0.5, jnp.asarray(0.5)):  # Python number, weakly typed array
        assert rk4_step(rhs, state, {}, t, 0.1)["y"].dtype == np.float32


def test_scan_jit_and_gradient_as_in_a_run(precision):
    # As the time loop of a run: several steps in lax.scan under jit, and the
    # gradient with respect to a parameter. y' = -c y gives y(T) = exp(-c T).
    dtype = apply_precision(precision)
    dt, steps = 0.05, 20

    def rhs(state, params, t):
        return {"y": -params["c"] * state["y"]}

    def final(c):
        def body(state, n):
            t = jnp.asarray(n, dtype) * dt
            return rk4_step(rhs, state, {"c": c}, t, dt), None

        state, _ = jax.lax.scan(body, scalar_state(1.0, dtype), jnp.arange(steps))
        return state["y"]

    c = jnp.asarray(0.7, dtype)
    y = jax.jit(final)(c)
    grad = jax.jit(jax.grad(final))(c)
    time = dt * steps
    assert y.dtype == dtype and grad.dtype == dtype
    np.testing.assert_allclose(float(y), math.exp(-0.7 * time), rtol=1e-5)
    # d/dc exp(-c T) = -T exp(-c T)
    np.testing.assert_allclose(float(grad), -time * math.exp(-0.7 * time), rtol=1e-4)


def test_rk4_states_its_evaluations_of_the_right_hand_side():
    # The number the progress lines divide by: as many calls as the step makes.
    calls = []

    def rhs(state, params, t):
        calls.append(t)
        return state

    rk4_step(rhs, {"q": jnp.ones(3)}, {}, jnp.zeros(()), 0.1)
    assert rk4_step.rhs_evaluations == len(calls) == 4
