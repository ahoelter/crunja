"""What the commands share."""

import sys

__all__ = ["error"]


def error(message: object) -> None:
    """Print an error as one line ``error: ...`` to the error output."""
    print(f"error: {message}", file=sys.stderr, flush=True)
