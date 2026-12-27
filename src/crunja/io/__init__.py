"""Output formats: the snapshots of a run, written to its folder and read back.

An ``io`` block is an :class:`OutputFormat`. Built-in blocks:

- ``hdf5``: one file ``snapshots.h5`` per run (:mod:`crunja.io.hdf5`).

:func:`read` reads the output of a run folder in whichever format it was written.
"""

from crunja.io import hdf5
from crunja.io.base import OutputFormat, RunData, Snapshots, read, stored_field_names

__all__ = ["OutputFormat", "RunData", "Snapshots", "hdf5", "read", "stored_field_names"]
