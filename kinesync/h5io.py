"""Save nested Python data (dicts, lists of dicts, numpy arrays, numbers,
strings, None) in an HDF5 file and read it back.

Arrays become datasets (compressed when large); dicts become groups; lists
of dicts become groups of numbered groups; everything else is stored as a
JSON attribute. Every KineSync file has root attributes fileFormat and
formatVersion.
"""
from __future__ import annotations

import json

import h5py
import numpy as np


class FileFormatError(ValueError):
    """Not the expected KineSync file, or a newer version."""


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _is_dict_list(v):
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(e, dict) for e in v)


def _write(group: h5py.Group, obj: dict):
    for key, v in obj.items():
        key = str(key)
        if isinstance(v, dict):
            g = group.create_group(key)
            g.attrs["__type__"] = "dict"
            _write(g, v)
        elif _is_dict_list(v):
            g = group.create_group(key)
            g.attrs["__type__"] = "list"
            for i, e in enumerate(v):
                sub = g.create_group(str(i))
                sub.attrs["__type__"] = "dict"
                _write(sub, e)
        elif isinstance(v, np.ndarray) and v.dtype.kind in "biuf":
            big = v.size > 4096
            group.create_dataset(key, data=v, compression="gzip" if big else None,
                                 compression_opts=1 if big else None,
                                 chunks=_chunks(v) if big else None)
        else:
            group.attrs[key] = json.dumps(v, default=_json_default)


def _chunks(v):
    if v.ndim == 2:                       # samples x channels: one column fast to read
        return (min(v.shape[0], 1 << 16), 1)
    return True


def _read(group: h5py.Group, lazy: bool = False) -> dict:
    out = {}
    for key, v in group.attrs.items():
        if key in ("__type__", "fileFormat", "formatVersion"):
            continue
        out[key] = json.loads(v)
    for key, item in group.items():
        if isinstance(item, h5py.Dataset):
            out[key] = item if lazy and item.ndim == 2 else item[()]
        elif item.attrs.get("__type__") == "list":
            out[key] = [_read(item[str(i)], lazy) for i in range(len(item))]
        else:
            out[key] = _read(item, lazy)
    return out


def save(filename: str, file_format: str, version: int, obj: dict):
    with h5py.File(filename, "w") as f:
        f.attrs["fileFormat"] = file_format
        f.attrs["formatVersion"] = version
        _write(f, obj)


def load(filename: str, file_format: str, version: int, lazy: bool = False):
    """The saved dict. lazy: 2-D datasets stay on disk (h5py datasets; the
    file stays open as long as they are referenced)."""
    f = h5py.File(filename, "r")
    try:
        fmt = f.attrs.get("fileFormat")
        if fmt != file_format:
            raise FileFormatError(f"{filename} is not a {file_format} file.")
        if int(f.attrs.get("formatVersion", 0)) > version:
            raise FileFormatError(f"{filename} was saved by a newer KineSync "
                                  f"(format {f.attrs['formatVersion']}; this version reads {version}).")
        obj = _read(f, lazy)
    except Exception:
        f.close()
        raise
    if not lazy:
        f.close()
    return obj


def file_format(filename: str) -> str:
    try:
        with h5py.File(filename, "r") as f:
            return str(f.attrs.get("fileFormat", ""))
    except OSError:
        return ""
