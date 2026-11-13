"""Open a recording folder: Intan files or an Open Ephys recording."""
from __future__ import annotations

import glob
import os

from .intan import EphysReadError, read_intan
from .openephys import is_openephys, read_openephys, reopen_openephys


def read_folder(folder: str, choose=None, progress=None):
    intan = sorted(glob.glob(os.path.join(folder, "*.rhd")) + glob.glob(os.path.join(folder, "*.rhs")))
    if intan:
        return read_intan(intan, progress=progress)
    if is_openephys(folder):
        return read_openephys(folder, choose) if choose else read_openephys(folder)
    raise EphysReadError(f"No Intan files or Open Ephys recording in {folder}")


def reopen(spec: dict, progress=None):
    """Read a recording again from its spec (Recording.spec)."""
    kind = spec.get("kind")
    if kind == "intan":
        missing = [f for f in spec["files"] if not os.path.exists(f)]
        if missing:
            raise EphysReadError(f"Recording files not found: {missing[0]}")
        return read_intan(spec["files"], progress=progress)
    if kind == "openephys":
        return reopen_openephys(spec)
    raise EphysReadError("Unknown recording type.")
