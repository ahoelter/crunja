"""The picture the command shows when a run starts.

The ninja and the sound waves of the crunja logo above the name, whose letters have the
shapes of the start banner of CRUNA (``helper/display.f90``).
"""

import crunja

__all__ = ["banner"]

_PICTURE = r"""
      ▄▄█████▄▄      ▄▄▄▄
       ▀▀▀██████▄▄ ▄████████▄
        ▄▄   ▀▀▀▀    ▀▀███████               ██▄
      █████████▀▀███▄▄▄▄██████            █▄  ▀██
     ▀▀ ▀▀▀▀▀    ▀██████████▀    ▄▄    █▄  ██  ███
            ▄▄████████████▄▄▄▄▄▄███▀   ██  ██   ██
           ██████████████████████▀▀   ▄█▀  ██  ███
              ▄█████████▀                ▄██  ▄██
          ▄▄██████████████▄                  ██▀
       ▄█████▀▀▀▀   ▀▀██████
     ▄█████         ▄█████▀
    ███▀▀▀          ▀▀▀

            ________  __  ___  __    _____
           / ___/ _ \/ / / / |/ /__ / / _ |
          / /__/ , _/ /_/ /    // // / __ |
          \___/_/|_|\____/_/|_/ \___/_/ |_|
"""
_WIDTH = 54

# The same picture for an output that has no block characters.
_PLAIN = str.maketrans("█▀▄", "#'.")


def banner(encoding: str | None) -> str:
    """Return the start banner for an output of the given encoding.

    Parameters
    ----------
    encoding : str or None
        The encoding of the output, such as ``sys.stdout.encoding``.

    Returns
    -------
    str
        The banner, in plain ASCII if the encoding is unknown or has no block
        characters, as in some log files of clusters.
    """
    picture = _PICTURE
    try:
        picture.encode(encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        picture = picture.translate(_PLAIN)
    version = f"version {crunja.__version__}"
    return f"{picture}\n{version:^{_WIDTH}}".rstrip() + "\n"
