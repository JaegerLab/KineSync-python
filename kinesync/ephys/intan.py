"""Intan .rhd / .rhs files, read through neo (memory-mapped). Several files of
one recording (e.g. one per minute) are joined in the given order."""
from __future__ import annotations

import os
import re
import warnings

import numpy as np

from .recording import DigitalChannel, Recording, ttl_channels


class EphysReadError(Exception):
    """A problem to show to the user (not a bug)."""


def _stream_index(reader, word: str):
    for k, s in enumerate(reader.header["signal_streams"]):
        if word in s["name"].lower():
            return k
    return None


def _timestamps(reader, n: int) -> np.ndarray:
    """Intan sample counter of every sample (keeps the time between files).
    Falls back to 0..n-1 when neo does not expose it."""
    try:
        ts = np.asarray(reader._raw_data["timestamp"]).ravel()
        if ts.size == n:
            return ts.astype(np.int64)
    except Exception:
        pass
    return np.arange(n, dtype=np.int64)


def read_intan(files, progress=None) -> Recording:
    """files: list of .rhd/.rhs paths, in time order.
    progress(fraction, text) is called while reading, if given."""
    from neo.rawio import IntanRawIO

    files = [f for f in files if f.lower().endswith((".rhd", ".rhs"))]
    if not files:
        raise EphysReadError("No RHD or RHS files were selected.")

    readers, amp_idx, t_parts, digital_parts = [], [], [], []
    fs = names = dig_names = None
    prev_last = None
    for k, f in enumerate(files):
        if progress:
            progress(k / len(files), f"Reading {os.path.basename(f)} ({k + 1}/{len(files)})")
        r = IntanRawIO(filename=f)
        r.parse_header()
        ai = _stream_index(r, "amplifier")
        if ai is None:
            raise EphysReadError(f"File has no amplifier data: {f}")
        chans = r.header["signal_channels"]
        stream_id = r.header["signal_streams"][ai]["id"]
        amp = chans[chans["stream_id"] == stream_id]
        n = r.get_signal_size(0, 0, ai)
        rate = float(amp["sampling_rate"][0])
        if fs is None:
            fs, names = rate, [str(x) for x in amp["name"]]
        elif rate != fs or [str(x) for x in amp["name"]] != names:
            raise EphysReadError("Sample rate or amplifier channels changed between files.")

        ts = _timestamps(r, n)
        t = ts / fs
        if t_parts and abs(t[0] - t_parts[-1][-1]) > 1.1 / fs:
            warnings.warn(f"Time is not continuous at {os.path.basename(f)}")
        t_parts.append(t)

        di = _stream_index(r, "digital input")
        if di is not None:
            d_id = r.header["signal_streams"][di]["id"]
            dn = [re.sub(r"^DIGITAL-IN-", "DIN-", str(x)) for x in chans[chans["stream_id"] == d_id]["name"]]
            if dig_names is None:
                dig_names = dn
            elif dn != dig_names:
                raise EphysReadError("Digital input channels changed between files.")
            d = np.asarray(r.get_analogsignal_chunk(0, 0, None, None, stream_index=di)) > 0
            if prev_last is not None:      # catch edges across the file boundary
                d = np.vstack([prev_last, d])
                t_d = np.concatenate([[t_parts[-2][-1]], t])
            else:
                t_d = t
            digital_parts.append(ttl_channels(t_d, d, dig_names))
            prev_last = d[-1:]
        elif dig_names is not None:
            raise EphysReadError("Digital input channels changed between files.")
        readers.append(r)
        amp_idx.append(ai)

    digital = []
    if dig_names:
        for c, name in enumerate(dig_names):
            digital.append(DigitalChannel(
                name,
                np.concatenate([p[c].rise for p in digital_parts]),
                np.concatenate([p[c].fall for p in digital_parts])))

    def loader(i: int) -> np.ndarray:
        parts = []
        for r, ai in zip(readers, amp_idx):
            raw = r.get_analogsignal_chunk(0, 0, None, None, stream_index=ai, channel_indexes=[i])
            parts.append(r.rescale_signal_raw_to_float(raw, dtype="float32", stream_index=ai,
                                                       channel_indexes=[i])[:, 0])
        return np.concatenate(parts)

    if progress:
        progress(1.0, "Done")
    display = files[0] if len(files) == 1 else os.path.dirname(files[0])
    return Recording(files, display, fs, names, "uV", np.concatenate(t_parts), loader, digital,
                     spec={"kind": "intan", "files": list(files)})
