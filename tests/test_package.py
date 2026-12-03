import os
import subprocess
import sys


def test_version_is_a_string():
    import crunja

    assert isinstance(crunja.__version__, str) and crunja.__version__


def test_import_does_not_enable_x64():
    # run in a fresh interpreter so other tests cannot interfere; crunja is imported
    # first so that it cannot set the switch before JAX reads it
    code = "import crunja, jax; print(jax.config.jax_enable_x64)"
    env = {**os.environ, "JAX_ENABLE_X64": "0"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False"
