"""The options of the building blocks: recorded, completed and stored with a run."""

import copy
import json
import pickle
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import crunja
from crunja import registry
from crunja.diff.explicit_central import make_diff_o2
from crunja.equations.linear_acoustic_p_u import LINEAR_ACOUSTIC_P_U
from crunja.filter.pade_central import make_explicit_filter_o6
from crunja.initial_condition.gauss_pulse import gauss_pulse
from crunja.parallelism.single import make_fill_edge
from crunja.settings import SettingsError, load_settings
from crunja.simulation import build, run
from crunja.state import zeros_state
from crunja.time.rk4 import rk4_step

DIRECT = "passed directly: "


@pytest.fixture
def case(minimal_settings, tmp_path):
    """Settings of a short run; only the pulse width is given, so that it fits."""
    s = minimal_settings
    s["discretisation"]["diff"] = "explicit_central_o2"
    s["filter"] = {"name": "explicit_central_o2"}
    s["initial_condition"] = {"name": "gauss_pulse", "gauss_width": 1.5}
    s["time"] = {"steps": 2, "cfl": 0.5}
    s["io"] = {"directory": str(tmp_path / "out")}
    return s


def uniform(default=1.0, key="level"):
    """Initial condition: the same pressure everywhere, set by one option."""

    def block(grid, equations, params, options):
        state = zeros_state(grid, equations.fields)
        state["pressure"] = state["pressure"] + options.get(key, default)
        return state

    return block


def use(monkeypatch, case, kind, block, **options):
    """Register ``block`` as ``mine`` for one test and name it in the settings."""
    monkeypatch.setitem(registry._REGISTRY[kind], "mine", block)
    case[kind] = {"name": "mine", **options}


# --- a block named in the settings ----------------------------------------------------


def test_settings_of_a_run_hold_the_defaults(case):
    case["filter"]["every"] = [1, 0, 2]
    case["geometry"].update(x_min=[0.0, -1.0, 2.0], x_max=[1.0, 0.0, 3.0])
    settings = build(case).settings
    expected = {"amplitude": 10.0, "gauss_width": 1.5, "center": (0.5, -0.5, 2.5)}
    assert settings.initial_condition.name == "gauss_pulse"
    assert dict(settings.initial_condition.options) == expected
    assert dict(settings.filter.options) == {"alpha": 0.0}
    assert settings.resolved["initial_condition"] == {"name": "gauss_pulse", **expected}
    assert settings.resolved["filter"] == {
        "name": "explicit_central_o2",
        "alpha": 0.0,
        "every": (1, 0, 2),
    }


def test_only_the_options_of_the_blocks_are_completed(case):
    given, completed = (
        dict(load_settings(case).resolved),
        dict(build(case).settings.resolved),
    )
    for section in ("initial_condition", "filter"):
        del given[section], completed[section]
    assert completed == given


def test_loaded_settings_are_not_changed(case):
    settings = load_settings(case)
    build(settings)
    assert dict(settings.initial_condition.options) == {"gauss_width": 1.5}


def test_stored_settings_give_the_same_run(case):
    data = crunja.read(run(case))
    assert data.settings["initial_condition"]["amplitude"] == 10.0
    again = build(data.settings)
    assert json.loads(json.dumps(again.settings.resolved)) == data.settings
    assert again.settings == build(case).settings
    for name, field in again.initial_state.items():
        np.testing.assert_array_equal(np.asarray(field), data.fields[name][0])


def test_rerun_from_the_output_ignores_a_changed_default(case, monkeypatch):
    use(monkeypatch, case, "initial_condition", uniform(default=3.0))
    stored = crunja.read(run(case)).settings
    # A later version with another default: the settings file gives another run, the
    # stored settings give the old one.
    monkeypatch.setitem(
        registry._REGISTRY["initial_condition"], "mine", uniform(default=5.0)
    )
    assert float(build(case).initial_state["pressure"][0, 0, 0]) == 5.0
    assert float(build(stored).initial_state["pressure"][0, 0, 0]) == 3.0


def test_given_options_are_passed_unchanged(case, monkeypatch):
    seen = {}

    def block(grid, equations, params, options):
        seen.update(options)
        seen["by key"] = options["level"]
        seen["by get"] = options.get("list", None)
        seen["missing"] = options.get("missing")
        with pytest.raises(KeyError):
            options["other"]
        return zeros_state(grid, equations.fields)

    use(monkeypatch, case, "initial_condition", block, level=2, list=[1, 2.5])
    settings = build(case).settings
    assert seen == {
        "level": 2,
        "list": (1, 2.5),
        "by key": 2,
        "by get": (1, 2.5),
        "missing": None,
    }
    assert dict(settings.initial_condition.options) == {
        "level": 2,
        "list": (1, 2.5),
        "missing": None,
    }


@pytest.mark.parametrize("kind", ["initial_condition", "filter"])
def test_option_that_a_named_block_does_not_ask_for(case, monkeypatch, kind):
    def my_filter(options, grid, fill_edge):
        options.get("level", 0.0)
        return lambda f, axis: f

    block = {"initial_condition": uniform(), "filter": my_filter}[kind]
    use(monkeypatch, case, kind, block, levl=2.0)
    with pytest.raises(SettingsError, match=rf"^{kind}\.levl: .*'mine'.*: level$"):
        build(case)


def test_looking_at_the_options_is_not_asking(case, monkeypatch):
    def block(grid, equations, params, options):
        assert "levl" in options and len(options) == 1 and dict(options) == {"levl": 2}
        return zeros_state(grid, equations.fields)

    use(monkeypatch, case, "initial_condition", block, levl=2)
    with pytest.raises(SettingsError, match=r"^initial_condition\.levl: .*none$"):
        build(case)


def test_options_can_be_copied(case, monkeypatch):
    def block(grid, equations, params, options):
        assert copy.deepcopy(options) == {"level": 2}
        assert pickle.loads(pickle.dumps(options)) == {"level": 2}
        return uniform()(grid, equations, params, options)

    use(monkeypatch, case, "initial_condition", block, level=2)
    assert dict(build(case).settings.initial_condition.options) == {"level": 2}


def test_equations_take_no_options(case):
    case["equations"]["viscosity"] = 1.8e-5
    with pytest.raises(SettingsError, match=r"^equations\.viscosity: "):
        build(case)


# --- a block passed directly ----------------------------------------------------------


def test_block_passed_directly_replaces_the_name(case):
    def my_filter(options, grid, fill_edge):
        options.get("strength", 0.5)
        return lambda f, axis: f

    blocks = {
        "equations": LINEAR_ACOUSTIC_P_U._replace(),
        "diff": lambda grid, fill_edge: make_diff_o2(grid, fill_edge),
        "filter": my_filter,
        "time": lambda *args: rk4_step(*args),
        "initial_condition": uniform(key="gauss_width"),
        "parallelism": lambda grid: make_fill_edge(grid),
    }
    r = build(case, **blocks).settings.resolved
    here = f"{DIRECT}{__name__}.test_block_passed_directly_replaces_the_name.<locals>."
    assert r["equations"]["name"] == f"{DIRECT}crunja.equations.base.EquationSet"
    assert r["discretisation"]["diff"] == here + "<lambda>"
    assert r["discretisation"]["time"] == here + "<lambda>"
    assert r["parallelism"]["name"] == here + "<lambda>"
    assert r["filter"] == {
        "name": here + "my_filter",
        "strength": 0.5,
        "every": (1, 1, 1),
    }
    assert r["initial_condition"] == {
        "name": f"{DIRECT}{__name__}.uniform.<locals>.block",
        "gauss_width": 1.5,
    }


def test_registered_block_passed_directly_keeps_its_name(case):
    sim = build(
        case,
        equations=LINEAR_ACOUSTIC_P_U,
        diff=make_diff_o2,
        time=rk4_step,
        initial_condition=gauss_pulse,
        parallelism=make_fill_edge,
    )
    assert sim.settings == build(case).settings


def test_leftover_option_of_a_block_passed_directly(case):
    with pytest.warns(UserWarning, match=r"initial_condition\.gauss_width.*") as caught:
        sim = build(case, initial_condition=uniform())
    assert [w.filename for w in caught] == [__file__]
    assert f"{__name__}.uniform" in str(caught[0].message)
    assert dict(sim.settings.initial_condition.options) == {"level": 1.0}

    case["equations"]["viscosity"] = 1.8e-5
    with pytest.warns(UserWarning, match=r"equations\.viscosity"):
        sim = build(case, equations=LINEAR_ACOUSTIC_P_U._replace())
    assert dict(sim.settings.equations.options) == {}

    del case["equations"]["viscosity"]
    case["filter"]["strength"] = 0.5
    with pytest.warns(UserWarning, match=r"filter\.strength"):
        sim = build(case, filter=lambda *args: lambda f, axis: f)
    assert dict(sim.settings.filter.options) == {}


def test_no_warning_without_a_leftover_option(case):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build(case, initial_condition=uniform(key="gauss_width"))


def test_rerun_needs_the_block_passed_again(case):
    block = uniform(key="gauss_width")
    stored = crunja.read(run(case, initial_condition=block, time=rk4_step)).settings
    with pytest.raises(
        SettingsError,
        match=r"^initial_condition\.name: .*uniform.*initial_condition=.* again",
    ):
        build(stored)
    again = build(stored, initial_condition=block)
    assert json.loads(json.dumps(again.settings.resolved)) == stored


def test_filter_passed_without_a_filter_section(case):
    del case["filter"]
    r = build(case, filter=lambda *args: make_explicit_filter_o6(*args)).settings
    assert r.filter.name.startswith(DIRECT) and r.filter_every == (1, 1, 1)
    assert dict(r.filter.options) == {"alpha": 0.0}
    assert build(case).settings.filter is None


# --- what a default may be ------------------------------------------------------------


@pytest.mark.parametrize("default", [float("nan"), object(), jnp.ones(2), {1: 2}])
def test_default_that_cannot_be_stored(case, default):
    def block(grid, equations, params, options):
        options.get("phase", default)
        return zeros_state(grid, equations.fields)

    with pytest.raises(SettingsError, match=r"^initial_condition\.phase.*default"):
        build(case, initial_condition=block)


def test_default_is_stored_as_a_python_value(case):
    got = []

    def block(grid, equations, params, options):
        options.get("gauss_width", 0.0)
        got.append(options.get("weights", np.array([1.0, 2.0])))
        options.get("count", np.int64(3))
        return zeros_state(grid, equations.fields)

    options = build(case, initial_condition=block).settings.initial_condition.options
    assert isinstance(got[0], np.ndarray)  # the block gets its own default
    assert options["weights"] == (1.0, 2.0) and type(options["count"]) is int


def test_two_defaults_for_one_option(case):
    def block(grid, equations, params, options):
        assert options.get("level", 1.0) == options.get("level", 1.0)
        options.get("level", 2.0)

    with pytest.raises(ValueError, match=r"initial_condition\.level.*1\.0.*2\.0"):
        build(case, initial_condition=block)


@pytest.mark.parametrize("key", ["name", "every"])
def test_key_that_is_not_an_option(case, key):
    def my_filter(options, grid, fill_edge):
        options.get(key, "x")
        return lambda f, axis: f

    with pytest.raises(ValueError, match=rf"filter\.{key} .*not an option"):
        build(case, filter=my_filter)


def test_option_asked_for_while_the_step_is_compiled(case):
    asks = ["strength"]

    def my_filter(options, grid, fill_edge):
        def filter_(f, axis):
            for key in asks:
                f = f * options.get(key, 1.0)
            return f

        return filter_

    sim = build(case, filter=my_filter)
    assert dict(sim.settings.filter.options) == {"strength": 1.0}
    n = jnp.asarray(1, jnp.int32)
    sim.step(sim.initial_state, sim.params, n)  # the same option again is fine
    asks.append("late")
    with pytest.raises(ValueError, match=r"filter\.late.*after the run was built"):
        sim.step(sim.initial_state, sim.params, n)
    with pytest.raises(ValueError, match=r"filter\.late.*after the run was built"):
        crunja.advance(sim.step, sim.initial_state, sim.params, 1, 2)


# --- a required option, and built-in blocks passed directly ---------------------------


def test_missing_required_option_is_named(case, monkeypatch):
    def block(grid, equations, params, options):
        options["radius"]

    use(monkeypatch, case, "initial_condition", block)
    with pytest.raises(SettingsError) as caught:
        build(case)
    assert str(caught.value) == "initial_condition.radius: required key is missing"
    assert isinstance(caught.value, KeyError)  # what options[key] raises for a dict


@pytest.mark.parametrize("key", ["name", "every"])
def test_key_that_is_not_an_option_is_not_called_missing(case, key):
    def my_filter(options, grid, fill_edge):
        options[key]

    with pytest.raises(ValueError, match=rf"filter\.{key} .*not an option"):
        build(case, filter=my_filter)


def test_leftover_option_of_a_built_in_block_passed_directly(case):
    # The same warning as for any other block passed directly.
    case["initial_condition"] = {"name": "mine", "gauss_width": 1.5, "radius": 0.1}
    with pytest.warns(UserWarning, match=r"initial_condition\.radius is not used"):
        sim = build(case, initial_condition=gauss_pulse)
    assert "radius" not in sim.settings.initial_condition.options

    case["initial_condition"] = {"name": "gauss_pulse", "gauss_width": 1.5}
    case["filter"]["strength"] = 0.5
    with pytest.warns(UserWarning, match=r"filter\.strength is not used"):
        sim = build(case, filter=make_explicit_filter_o6)
    assert dict(sim.settings.filter.options) == {"alpha": 0.0}


@pytest.mark.parametrize(
    ("section", "known"),
    [
        ("initial_condition", ["amplitude", "center", "gauss_width"]),
        ("filter", ["alpha"]),
    ],
)
def test_unknown_option_of_a_built_in_block_is_an_error(case, section, known):
    case[section]["radius"] = 0.1
    with pytest.raises(SettingsError, match=rf"^{section}\.radius: unknown") as caught:
        build(case)
    assert all(key in str(caught.value) for key in known)
