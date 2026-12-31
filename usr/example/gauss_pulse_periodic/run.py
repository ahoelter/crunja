"""Run the Gaussian pulse and save a plane through the last snapshot.

The output folder is made in the folder the script is started from; the picture
``pressure.png`` is saved in it.
"""

import logging
from pathlib import Path

import crunja

if __name__ == "__main__":
    # Show the summary of the run and its progress, as the command crunja run does.
    logging.basicConfig(format="%(message)s")
    logging.getLogger("crunja").setLevel(logging.INFO)
    folder = crunja.run(Path(__file__).with_name("settings.toml"))
    ax = crunja.plot.plot_slice(folder)
    picture = folder / "pressure.png"
    ax.figure.savefig(picture, dpi=200, bbox_inches="tight", pad_inches=0.01)
    print(f"saved: {picture}")
