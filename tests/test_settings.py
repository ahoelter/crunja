import copy
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tomllib

import jax
import numpy as np
import pytest

import crunja
from crunja.settings import (
    SettingsError,
    apply_precision,
    load_settings,
    resolve_material,
)

TOML = """
[equations]
name = "linear_acoustic_p_u"

[material]
rho0 = 1.204
p0 = 101325.0
gamma = 1.4

[geometry]
n = [16, 16, 16]
x_min = [0.0, 0.0, 0.0]
x_max = [1.0, 1.0, 1.0]

[discretisation]
diff = "explicit_central_o6"
time = "rk4"
precision = "single"

[parallelism]
name = "single"

[filter]
name = "explicit_central_o6"
alpha = 0.0
every = [1, 1, 1]

[time]
steps = 100
cfl = 0.5

[initial_condition]
name = "gauss_pulse"

[io]
format = "hdf5"
directory = "output"
snapshot_every = 20
fields = ["pressure"]
overwrite = true
"""


def without_optional_keys(settings):
    """Keep only what a settings file must contain."""
    for section in ("material", "parallelism", "filter", "io"):
        del settings[section]
    del settings["discretisation"]["precision"]
    return settings


# --- loading


def test_loads_file_and_mapping_alike(tmp_path, minimal_settings):
    path = tmp_path / "settings.toml"
    path.write_text(TOML)
    assert load_settings(path) == load_settings(minimal_settings)
    assert load_settings(str(path)) == load_settings(minimal_settings)


def test_load_settings_is_exported():
    assert crunja.load_settings is load_settings


def test_defaults(minimal_settings):
    s = load_settings(without_optional_keys(minimal_settings))
    assert (s.precision, s.parallelism, s.io.format, s.io.directory) == (
        "single",
        "single",
        "hdf5",
        "output",
    )
    assert s.io.snapshot_every == s.time.steps and s.io.fields is None
    assert s.filter is None and s.filter_every == (1, 1, 1)
    assert s.io.overwrite is True
    assert (s.material.rho0, s.material.p0, s.material.gamma) == (1.204, 101325.0, 1.4)


def test_values_are_read(minimal_settings):
    s = load_settings(minimal_settings)
    assert s.equations.name == "linear_acoustic_p_u"
    assert (s.geometry.n, s.geometry.x_min, s.geometry.x_max) == (
        (16, 16, 16),
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
    )
    assert (s.diff, s.time_stepper) == ("explicit_central_o6", "rk4")
    assert (s.time.steps, s.time.cfl, s.time.dt) == (100, 0.5, None)
    assert s.io.snapshot_every == 20 and s.io.fields == ("pressure",)


def test_invalid_toml_names_the_file(tmp_path):
    path = tmp_path / "broken.toml"
    path.write_text("[time\nsteps = 1\n")
    with pytest.raises(SettingsError, match="broken.toml"):
        load_settings(path)


def test_unreadable_sources(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.toml")
    with pytest.raises(TypeError, match="path or a mapping"):
        load_settings(3)
    path = tmp_path / "latin1.toml"
    path.write_bytes(b'[equations]\nname = "\xe9"\n')
    with pytest.raises(SettingsError, match="latin1.toml"):
        load_settings(path)


def test_numpy_values_are_converted(minimal_settings):
    minimal_settings["geometry"]["n"] = np.array([16, 16, 16])
    minimal_settings["time"]["steps"] = np.int64(100)
    minimal_settings["time"]["cfl"] = np.float32(0.5)
    minimal_settings["initial_condition"]["width"] = np.float32(0.25)
    s = load_settings(minimal_settings)
    assert s.geometry.n == (16, 16, 16) and type(s.geometry.n[0]) is int
    assert s.time.steps == 100 and type(s.time.steps) is int
    assert s.time.cfl == 0.5 and s.initial_condition.options["width"] == 0.25
    json.dumps(s.resolved)


def test_none_counts_as_absent_outside_block_options(minimal_settings):
    minimal_settings["material"] = {"rho0": None, "c0": None, "gamma": None}
    minimal_settings["filter"]["every"] = None
    minimal_settings["io"]["snapshot_every"] = None
    minimal_settings["io"]["fields"] = None
    minimal_settings["initial_condition"]["seed"] = None
    s = load_settings(minimal_settings)
    assert (s.material.rho0, s.material.p0) == (1.204, 101325.0)
    assert s.material.gamma == 1.4 and s.io.snapshot_every == s.time.steps
    assert s.filter_every == (1, 1, 1) and s.io.fields is None
    assert s.initial_condition.options["seed"] is None


def test_mapping_is_not_changed(minimal_settings):
    before = json.dumps(minimal_settings, sort_keys=True)
    load_settings(minimal_settings)
    assert json.dumps(minimal_settings, sort_keys=True) == before


# --- background state


def test_material_from_rho0_p0():
    m = resolve_material(rho0=1.204, p0=101325.0)
    assert m.c0 == pytest.approx(math.sqrt(1.4 * 101325.0 / 1.204))


def test_material_from_c0_p0():
    m = resolve_material(c0=343.0, p0=101325.0)
    assert m.rho0 == pytest.approx(1.4 * 101325.0 / 343.0**2)


def test_material_from_rho0_c0():
    m = resolve_material(rho0=1.2, c0=340.0)
    assert m.p0 == pytest.approx(1.2 * 340.0**2 / 1.4)


def test_material_gamma_changeable():
    assert resolve_material(rho0=1.2, p0=1e5, gamma=1.3).c0 == pytest.approx(
        math.sqrt(1.3e5 / 1.2)
    )


def test_material_defaults():
    m = resolve_material()
    assert (m.rho0, m.p0) == (1.204, 101325.0)
    assert m.c0 == pytest.approx(math.sqrt(1.4 * 101325.0 / 1.204))


def test_material_one_value_is_completed_from_defaults():
    assert resolve_material(rho0=1.0).p0 == 101325.0
    assert resolve_material(p0=1e5).rho0 == 1.204
    m = resolve_material(c0=340.0)
    assert m.rho0 == 1.204 and m.p0 == pytest.approx(1.204 * 340.0**2 / 1.4)


def test_material_three_values_that_agree():
    c0 = math.sqrt(1.4 * 1e5 / 1.2)
    assert resolve_material(rho0=1.2, p0=1e5, c0=c0 * (1 + 1e-8)).c0 == c0 * (1 + 1e-8)


@pytest.mark.parametrize(
    ("kw", "key"),
    [
        (dict(rho0=1.2, p0=1e5, c0=300.0), "c0"),
        (dict(rho0=1.2, p0=1e5, c0=math.sqrt(1.4e5 / 1.2) * (1 + 1e-5)), "c0"),
        (dict(rho0=True), "rho0"),
        (dict(rho0=10**400), "rho0"),
        (dict(c0=1e200), "p0"),
        (dict(c0=1e-200), "p0"),
        (dict(rho0=1e-300, p0=1e300), "c0"),
        (dict(p0=1e-300, c0=1e200), "rho0"),
        (dict(rho0=-1.0, p0=1e5), "rho0"),
        (dict(p0=0.0), "p0"),
        (dict(c0=-340.0), "c0"),
        (dict(gamma=0.0), "gamma"),
    ],
)
def test_material_errors(kw, key):
    with pytest.raises(SettingsError, match=key):
        resolve_material(**kw)


def test_material_takes_numpy_numbers():
    m = resolve_material(rho0=np.float32(1.5), p0=np.int64(100000))
    assert (m.rho0, m.p0) == (1.5, 100000.0)
    assert type(m.rho0) is float and type(m.p0) is float


def test_material_error_names_the_key_of_the_settings():
    with pytest.raises(SettingsError, match=r"^material\.rho0: "):
        resolve_material(rho0=-1.0)


def test_material_section_reaches_settings(minimal_settings):
    minimal_settings["material"] = {"c0": 340.0}
    m = load_settings(minimal_settings).material
    assert m.c0 == 340.0 and m.rho0 == 1.204


def test_every_key_of_the_material_section_is_used(minimal_settings):
    minimal_settings["material"] = {"rho0": 1.2, "p0": 1e5, "gamma": 1.3}
    m = load_settings(minimal_settings).material
    assert (m.rho0, m.p0, m.gamma) == (1.2, 1e5, 1.3)
    assert m.c0 == pytest.approx(math.sqrt(1.3e5 / 1.2))


# --- errors name the key


def test_unknown_key_is_named(minimal_settings):
    minimal_settings["geometry"]["nn"] = [8, 8, 8]
    with pytest.raises(SettingsError, match="nn"):
        load_settings(minimal_settings)


@pytest.mark.parametrize(
    "section", ["material", "geometry", "discretisation", "parallelism", "time", "io"]
)
def test_unknown_key_is_named_in_every_typed_section(minimal_settings, section):
    minimal_settings[section]["typo"] = 1
    with pytest.raises(SettingsError, match=re.escape(f"{section}.typo: unknown key")):
        load_settings(minimal_settings)


def test_misspelt_key_is_reported_as_unknown_not_as_missing(minimal_settings):
    minimal_settings["geometry"]["nn"] = minimal_settings["geometry"].pop("n")
    with pytest.raises(SettingsError, match=re.escape("geometry.nn: unknown key")):
        load_settings(minimal_settings)


@pytest.mark.parametrize("section", ["equations", "time", "filter", "io"])
def test_section_must_be_a_table(minimal_settings, section):
    minimal_settings[section] = 3
    with pytest.raises(SettingsError, match=f"^{section}: must be a table"):
        load_settings(minimal_settings)


def test_keys_must_be_strings(minimal_settings):
    minimal_settings[1] = {}
    with pytest.raises(SettingsError, match="^settings: keys must be strings"):
        load_settings(minimal_settings)
    del minimal_settings[1]
    minimal_settings["initial_condition"][2] = 0
    with pytest.raises(SettingsError, match="^initial_condition: keys must be strings"):
        load_settings(minimal_settings)


@pytest.mark.parametrize(("old", "new"), [("x0", "x_min"), ("x1", "x_max")])
def test_old_corner_keys_are_unknown(minimal_settings, old, new):
    minimal_settings["geometry"][old] = minimal_settings["geometry"].pop(new)
    with pytest.raises(
        SettingsError,
        match=rf"^geometry\.{old}: unknown key; known keys: n, x_min, x_max$",
    ):
        load_settings(minimal_settings)


def test_geometry_error_names_the_direction(minimal_settings):
    minimal_settings["geometry"]["x_max"] = [1.0, 0.0, 1.0]
    with pytest.raises(SettingsError, match=r"geometry\.x_max: .* in x2"):
        load_settings(minimal_settings)


def test_unknown_section_is_named(minimal_settings):
    minimal_settings["geometri"] = {}
    with pytest.raises(SettingsError, match="geometri"):
        load_settings(minimal_settings)


@pytest.mark.parametrize("section", ["equations", "geometry", "discretisation", "time"])
def test_missing_section_is_named(minimal_settings, section):
    del minimal_settings[section]
    with pytest.raises(SettingsError, match=section):
        load_settings(minimal_settings)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("geometry", "n"),
        ("geometry", "x_max"),
        ("discretisation", "diff"),
        ("time", "steps"),
        ("equations", "name"),
        ("initial_condition", "name"),
        ("filter", "name"),
    ],
)
def test_missing_key_is_named(minimal_settings, section, key):
    del minimal_settings[section][key]
    with pytest.raises(SettingsError, match=re.escape(f"{section}.{key}")):
        load_settings(minimal_settings)


@pytest.mark.parametrize(
    "patch",
    [
        ("time", "cfl", -0.5),
        ("time", "dt", 0.0),
        ("time", "steps", 0),
        ("time", "steps", 10.0),
        ("geometry", "n", [0, 8, 8]),
        ("geometry", "n", [8, 8]),
        ("geometry", "n", [8.0, 8, 8]),
        ("geometry", "n", [True, 8, 8]),
        ("geometry", "x_max", [1.0, 0.0, 1.0]),
        ("geometry", "x_min", "zero"),
        ("discretisation", "precision", "half"),
        ("discretisation", "diff", ""),
        ("filter", "every", [1, -1, 1]),
        ("io", "overwrite", "yes"),
        ("io", "snapshot_every", 0),
        ("io", "fields", []),
        ("io", "fields", "pressure"),
        ("io", "fields", ["pressure", "pressure"]),
        ("geometry", "x_min", [float("nan"), 0.0, 0.0]),
        ("geometry", "x_max", [10**400, 1.0, 1.0]),
        ("material", "rho0", 10**400),
        ("time", "cfl", float("inf")),
        ("filter", "every", [1, 1]),
        ("filter", "every", -1),
        ("filter", "every", 1.0),
        ("filter", "every", True),
        ("material", "rho0", "1.2"),
        ("equations", "name", 3),
    ],
)
def test_invalid_values(minimal_settings, patch):
    section, key, value = patch
    if section == "time" and key == "dt":
        del minimal_settings["time"]["cfl"]
    minimal_settings[section][key] = value
    with pytest.raises(SettingsError, match=re.escape(f"{section}.{key}")):
        load_settings(minimal_settings)


def test_cfl_and_dt_are_exclusive(minimal_settings):
    minimal_settings["time"]["dt"] = 1e-5
    with pytest.raises(SettingsError, match="cfl"):
        load_settings(minimal_settings)
    del minimal_settings["time"]["dt"], minimal_settings["time"]["cfl"]
    with pytest.raises(SettingsError, match="cfl"):
        load_settings(minimal_settings)


def test_dt_instead_of_cfl(minimal_settings):
    del minimal_settings["time"]["cfl"]
    minimal_settings["time"]["dt"] = 1e-5
    t = load_settings(minimal_settings).time
    assert (t.dt, t.cfl) == (1e-5, None)


# --- block sections


def test_block_sections_keep_free_options(minimal_settings):
    minimal_settings["initial_condition"]["my_key"] = 3
    assert load_settings(minimal_settings).initial_condition.options["my_key"] == 3


def test_every_is_an_option_outside_the_filter(minimal_settings):
    minimal_settings["initial_condition"]["every"] = 2
    assert load_settings(minimal_settings).initial_condition.options["every"] == 2


def test_dates_are_refused_as_options(minimal_settings):
    date = tomllib.loads("d = 2026-12-07")["d"]
    minimal_settings["initial_condition"]["d"] = date
    with pytest.raises(SettingsError, match=re.escape("initial_condition.d")):
        load_settings(minimal_settings)


def test_filter_every_is_taken_out_of_the_options(minimal_settings):
    minimal_settings["filter"]["every"] = [2, 0, 1]
    s = load_settings(minimal_settings)
    assert s.filter_every == (2, 0, 1)
    assert s.filter is not None and "every" not in s.filter.options
    assert "name" not in s.filter.options and s.filter.options["alpha"] == 0.0


@pytest.mark.parametrize(("every", "expected"), [(2, (2, 2, 2)), (0, (0, 0, 0))])
def test_filter_every_as_one_value_applies_to_all_directions(
    minimal_settings, every, expected
):
    minimal_settings["filter"]["every"] = every
    s = load_settings(minimal_settings)
    assert s.filter_every == expected
    assert s.resolved["filter"]["every"] == expected


# --- immutable and serialisable


def test_settings_are_immutable(minimal_settings):
    minimal_settings["initial_condition"]["center"] = [0.5, 0.5, 0.5]
    s = load_settings(minimal_settings)
    with pytest.raises(AttributeError):
        s.precision = "double"
    with pytest.raises(TypeError):
        s.initial_condition.options["center"] = 1
    with pytest.raises(TypeError):
        s.resolved["time"]["steps"] = 1
    assert s.initial_condition.options["center"] == (0.5, 0.5, 0.5)


def test_settings_can_be_hashed_copied_and_pickled(minimal_settings):
    minimal_settings["initial_condition"]["width"] = {"x": 0.1}
    s = load_settings(minimal_settings)
    assert hash(s) == hash(load_settings(minimal_settings))
    assert copy.deepcopy(s) == s
    assert pickle.loads(pickle.dumps(s)) == s
    minimal_settings["geometry"]["n"] = [8, 16, 16]
    assert hash(load_settings(minimal_settings)) != hash(s)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object()])
def test_options_must_be_json_values(minimal_settings, value):
    minimal_settings["initial_condition"]["my_key"] = value
    with pytest.raises(SettingsError, match=re.escape("initial_condition.my_key")):
        load_settings(minimal_settings)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.__setitem__("k", 1),
        lambda d: d.__delitem__("center"),
        lambda d: d.clear(),
        lambda d: d.pop("center"),
        lambda d: d.popitem(),
        lambda d: d.setdefault("k", 1),
        lambda d: d.update(k=1),
        lambda d: d.__ior__({"k": 1}),
    ],
)
def test_options_refuse_every_change(minimal_settings, change):
    minimal_settings["initial_condition"]["center"] = [0.5, 0.5, 0.5]
    options = load_settings(minimal_settings).initial_condition.options
    with pytest.raises(TypeError):
        change(options)
    assert dict(options) == {"center": (0.5, 0.5, 0.5)}


def test_resolved_is_json_serialisable(minimal_settings):
    json.dumps(load_settings(minimal_settings).resolved)


def test_resolved_holds_the_defaults(minimal_settings):
    r = load_settings(without_optional_keys(minimal_settings)).resolved
    assert r["discretisation"]["precision"] == "single"
    assert r["io"] == {
        "format": "hdf5",
        "directory": "output",
        "snapshot_every": 100,
        "overwrite": True,
        "progress_every": 100,
    }
    assert r["material"]["c0"] == pytest.approx(math.sqrt(1.4 * 101325.0 / 1.204))


@pytest.mark.parametrize(
    "material", [None, {}, {"c0": 340.0}, {"p0": 1e5}, {"rho0": 1.2, "c0": 340.0}]
)
@pytest.mark.parametrize("optional", [True, False])
def test_resolved_loads_to_the_same_settings(minimal_settings, optional, material):
    if not optional:
        without_optional_keys(minimal_settings)
    if material is not None:
        minimal_settings["material"] = material
    s = load_settings(minimal_settings)
    assert load_settings(json.loads(json.dumps(s.resolved))) == s


# --- progress


@pytest.mark.parametrize("value", ["left out", None])
def test_progress_every_is_100_by_default(minimal_settings, value):
    minimal_settings["time"]["steps"] = 30  # the default does not depend on the steps
    if value is None:
        minimal_settings["io"]["progress_every"] = None
    assert load_settings(minimal_settings).io.progress_every == 100


def test_progress_every_is_read_and_stored(minimal_settings):
    minimal_settings["io"]["progress_every"] = 7
    s = load_settings(minimal_settings)
    assert s.io.progress_every == 7 and s.resolved["io"]["progress_every"] == 7
    assert load_settings(json.loads(json.dumps(s.resolved))) == s


@pytest.mark.parametrize("value", [0, -1, 2.0, True, "often"])
def test_progress_every_must_be_a_positive_integer(minimal_settings, value):
    minimal_settings["io"]["progress_every"] = value
    with pytest.raises(SettingsError, match=r"io\.progress_every: must"):
        load_settings(minimal_settings)


# --- precision


def test_apply_precision_double_enables_x64_in_fresh_interpreter():
    code = (
        "import jax; from crunja.settings import apply_precision; "
        "before = jax.config.jax_enable_x64; dtype = apply_precision('double'); "
        "print(before, jax.config.jax_enable_x64, dtype, "
        "jax.numpy.zeros(1, dtype).dtype)"
    )
    env = {**os.environ, "JAX_ENABLE_X64": "0"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["False", "True", "float64", "float64"]


def test_apply_precision_single_keeps_switch():
    before = jax.config.jax_enable_x64
    assert apply_precision("single") == np.dtype(np.float32)
    assert jax.config.jax_enable_x64 == before


@pytest.mark.parametrize("name", ["half", "Double", ["single"], None])
def test_apply_precision_refuses_unknown_names(name):
    with pytest.raises(SettingsError, match="^precision: must be one of"):
        apply_precision(name)


# --- test helpers


@pytest.mark.requires_x64
def test_requires_x64_marker_runs_only_with_the_switch():
    assert jax.config.jax_enable_x64


def test_precision_fixture_follows_the_switch(precision):
    assert precision == "single" or jax.config.jax_enable_x64
