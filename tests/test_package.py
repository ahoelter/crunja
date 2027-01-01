import os
import re
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).parents[1]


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


def test_citation_names_the_newest_release_of_the_changelog():
    changelog = (REPOSITORY / "CHANGELOG.md").read_text(encoding="utf-8")
    citation = (REPOSITORY / "CITATION.cff").read_text(encoding="utf-8")
    newest = re.search(r"^## \[(\d[^]]*)\] - (\S+)$", changelog, flags=re.M)
    assert newest is not None
    version, date = newest.groups()
    assert f"\nversion: {version}\ndate-released: {date}\n" in citation
