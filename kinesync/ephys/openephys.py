"""Open Ephys recordings in the Binary format (the default since GUI 0.6):

    <folder>/Record Node 101/experiment1/recording1/structure.oebin
        continuous/<stream>/continuous.dat   int16, samples x channels
        continuous/<stream>/timestamps.npy   seconds
        events/<stream>/TTL/states.npy       +line rising, -line falling
        events/<stream>/TTL/timestamps.npy

Read directly with numpy (memory-mapped). Several recordings of one record
node are joined in time order; gaps between them are kept.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .intan import EphysReadError
from .recording import DigitalChannel, Recording

# choose(labels, prompt, multiple) -> list of selected indices ([] = cancelled)
Chooser = Callable[[list[str], str, bool], list[int]]


def _default_choose(labels, prompt, multiple):
    return list(range(len(labels))) if multiple else [0]


def _number(name: str) -> int:
    m = re.search(r"(\d+)$", name.rstrip("/\\"))
    return int(m.group(1)) if m else 0


_UNIT_SCALE = {"v": 1.0, "mv": 1e-3, "uv": 1e-6, "µv": 1e-6, "μv": 1e-6, "nv": 1e-9}


def _to_uv(unit: str) -> float:
    u = unit.strip().lower()
    if u not in _UNIT_SCALE:
        raise EphysReadError(f"Unsupported Open Ephys voltage unit: {unit}")
    return _UNIT_SCALE[u] / 1e-6


@dataclass
class _Rec:
    directory: str
    name: str          # experiment1/recording1
    info: dict
    seconds: float
    empty: bool

    def stream(self, stream_name):
        for s in self.info["continuous"]:
            if s["stream_name"] == stream_name:
                return s
        return None

    def stream_dir(self, s):
        return os.path.join(self.directory, "continuous", s["folder_name"].rstrip("/\\"))


def is_openephys(folder: str) -> bool:
    return bool(glob.glob(os.path.join(folder, "Record Node*")))


def list_recordings(node_dir: str) -> list[_Rec]:
    recs = []
    for oebin in glob.glob(os.path.join(node_dir, "experiment*", "recording*", "structure.oebin")):
        directory = os.path.dirname(oebin)
        with open(oebin, encoding="utf-8") as fh:
            info = json.load(fh)
        experiment = os.path.basename(os.path.dirname(directory))
        empty = not info.get("continuous")
        seconds = np.nan
        for k, s in enumerate(info.get("continuous", [])):
            dat = os.path.join(directory, "continuous", s["folder_name"].rstrip("/\\"), "continuous.dat")
            size = os.path.getsize(dat) if os.path.exists(dat) else 0
            if size == 0:
                empty = True
            elif k == 0:
                seconds = size / (2 * s["num_channels"]) / s["sample_rate"]
        recs.append(_Rec(directory, f"{experiment}/{os.path.basename(directory)}", info, seconds, empty))
    recs.sort(key=lambda r: (_number(os.path.dirname(r.directory)), _number(r.directory)))
    return recs


def read_openephys(folder: str, choose: Chooser = _default_choose) -> Recording:
    nodes = sorted(d for d in glob.glob(os.path.join(folder, "Record Node*")) if os.path.isdir(d))
    if not nodes:
        raise EphysReadError(f"No Open Ephys record node in {folder}")
    sel = choose([os.path.basename(n) for n in nodes], "Select record node:", False)
    if not sel:
        raise EphysReadError("cancelled")
    node = nodes[sel[0]]

    recs = list_recordings(node)
    if not recs:
        raise EphysReadError(f"No Binary-format recording in {node}. Only the Binary format is supported.")
    listed = [r for r in recs if not r.empty]
    if not listed:
        raise EphysReadError(f"All recordings in {node} are empty.")
    prompt = "Select recordings (joined in time order, gaps kept):"
    if len(listed) < len(recs):
        prompt += f"\n{len(recs) - len(listed)} empty recording(s) not listed."
    sel = choose([f"{r.name} ({r.seconds:.1f} s)" for r in listed], prompt, True)
    if not sel:
        raise EphysReadError("cancelled")
    chosen = [listed[k] for k in sel]

    streams = [s["stream_name"] for s in chosen[0].info["continuous"]]
    labels = [f"{s['stream_name']} ({s['num_channels']} ch, {s['sample_rate']:g} Hz)"
              for s in chosen[0].info["continuous"]]
    sel = choose(labels, "Select continuous stream:", False)
    if not sel:
        raise EphysReadError("cancelled")
    return _join(chosen, streams[sel[0]])


def _join(recs: list[_Rec], stream_name: str) -> Recording:
    first = recs[0].stream(stream_name)
    fs = float(first["sample_rate"])
    names = [c["channel_name"] for c in first["channels"]]
    nch = first["num_channels"]

    mmaps, t_parts = [], []
    prev_end = None
    for r in recs:
        s = r.stream(stream_name)
        if s is None:
            raise EphysReadError(f"Recording {r.name} has no stream {stream_name}.")
        if float(s["sample_rate"]) != fs:
            raise EphysReadError(f"Sample rate changes at recording {r.name}.")
        if [c["channel_name"] for c in s["channels"]] != names:
            raise EphysReadError(f"Channels change at recording {r.name}.")
        sdir = r.stream_dir(s)
        mm = np.memmap(os.path.join(sdir, "continuous.dat"), dtype=np.int16, mode="r")
        mm = mm.reshape(-1, nch)
        ts = np.load(os.path.join(sdir, "timestamps.npy")).astype(float)
        if ts.size != mm.shape[0]:
            raise EphysReadError(f"Timestamps and samples differ in length in {r.name}.")
        if prev_end is not None and ts[0] - prev_end < 0.9 / fs:
            raise EphysReadError(f"Recording {r.name} starts before the previous one ends. Recordings "
                                 "from different experiments restart the clock and cannot be joined.")
        prev_end = ts[-1]
        mmaps.append(mm)
        t_parts.append(ts)
    start = t_parts[0][0]
    t = np.concatenate(t_parts) - start

    # analog = CH channels (headstage), else all channels
    analog = [k for k, n in enumerate(names) if n.startswith("CH")] or list(range(nch))
    scale = []
    for k in analog:
        c = first["channels"][k]
        scale.append(float(c["bit_volts"]) * _to_uv(c.get("units", "uV")))
    units = "uV"

    def loader(i: int) -> np.ndarray:
        col = analog[i]
        return np.concatenate([np.asarray(mm[:, col], dtype=np.float32) for mm in mmaps]) * np.float32(scale[i])

    # TTL lines of this stream from every recording
    lines, times, states = [], [], []
    for r in recs:
        for ev in r.info.get("events", []):
            if ev.get("stream_name") != stream_name or "TTL" not in ev.get("folder_name", ""):
                continue
            edir = os.path.join(r.directory, "events", ev["folder_name"].rstrip("/\\"))
            st = np.load(os.path.join(edir, "states.npy")).astype(int)
            ts = np.load(os.path.join(edir, "timestamps.npy")).astype(float) - start
            lines.append(np.abs(st))
            states.append(st > 0)
            times.append(ts)
    digital = []
    if lines:
        lines, times, states = np.concatenate(lines), np.concatenate(times), np.concatenate(states)
        for line in np.unique(lines):
            on = lines == line
            digital.append(DigitalChannel(f"TTL-{line:02d}", np.sort(times[on & states]),
                                          np.sort(times[on & ~states])))

    node = os.path.dirname(os.path.dirname(recs[0].directory))
    spec = {"kind": "openephys", "folder": os.path.dirname(node), "node": os.path.basename(node),
            "recordings": [r.name for r in recs], "stream": stream_name}
    return Recording([r.directory for r in recs], os.path.dirname(node), fs,
                     [names[k] for k in analog], units, t, loader, digital, spec=spec)


def reopen_openephys(spec: dict) -> Recording:
    """Read the same recordings and stream again (session loading)."""
    node = os.path.join(spec["folder"], spec["node"])
    recs = {r.name: r for r in list_recordings(node)}
    missing = [n for n in spec["recordings"] if n not in recs]
    if missing:
        raise EphysReadError(f"Recordings not found in {node}: {', '.join(missing)}")
    return _join([recs[n] for n in spec["recordings"]], spec["stream"])
