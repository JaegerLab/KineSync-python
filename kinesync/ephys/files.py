"""KineSync Ephys files (.h5): selected data types of a recording with its
metadata (channels, digital channels, channel map, synchronization).

    attrs fileFormat='KineSync Ephys', formatVersion=1
    /ephys       metadata, incl. time_range ([] = full length) and sync
    /raw         data (samples x channels), t, sample_rate
    /processed1  data, t, sample_rate, parameters   (2, 3, ... in order)
"""
from __future__ import annotations

import h5py
import numpy as np

from .. import h5io
from ..session import Sync
from .recording import DigitalChannel, Recording

FORMAT, VERSION = "KineSync Ephys", 1


def sync_to_dict(s: Sync | None):
    if s is None:
        return None
    return dict(method=s.method, frames=s.frames, sync_video_time=np.asarray(s.sync_video_time, float),
                video_anchor=np.asarray(s.video_anchor, float), ephys_anchor=np.asarray(s.ephys_anchor, float),
                digital_channel_name=s.digital_channel_name, edge=s.edge)


def sync_from_dict(d) -> Sync | None:
    if not d:
        return None
    return Sync(method=d["method"], frames=d["frames"], sync_video_time=np.asarray(d["sync_video_time"], float),
                video_anchor=np.asarray(d["video_anchor"]).astype(int), ephys_anchor=np.asarray(d["ephys_anchor"], float),
                digital_channel_name=d["digital_channel_name"], edge=d["edge"])


def metadata(rec: Recording, sync: Sync | None) -> dict:
    return dict(display_name=rec.display_name, files=rec.files, sample_rate=rec.sample_rate,
                channel_names=rec.channel_names, units=rec.units, spec=rec.spec,
                digital=[dict(name=d.name, rise=np.asarray(d.rise, float), fall=np.asarray(d.fall, float))
                         for d in rec.digital],
                channel_map=rec.channel_map, sort_by=rec.sort_by,
                selected_type=rec.selected_type, selected_channel=rec.selected_channel,
                sync=sync_to_dict(sync))


def _write_source(f: h5py.File, name: str, src, keep, parameters=None):
    g = f.create_group(name)
    g.attrs["__type__"] = "dict"
    t = np.asarray(src.t)[keep]
    g.create_dataset("t", data=t)
    g.attrs["sample_rate"] = repr(float(src.sample_rate))
    if parameters is not None:
        h5io._write(g, {"parameters": parameters})
    ds = g.create_dataset("data", shape=(t.size, src.n_channels), dtype="float32",
                          chunks=(min(max(t.size, 1), 1 << 16), 1), compression="gzip", compression_opts=1)
    for i in range(src.n_channels):
        ds[:, i] = np.asarray(src.channel(i), dtype=np.float32)[keep]


def save_ephys(filename: str, rec: Recording, sync: Sync | None, labels: list[str], time_range=None):
    """Write the data types in labels; time_range (t1, t2) keeps only samples
    t1 <= t <= t2 (times unchanged, so they stay aligned with the sync)."""
    meta = metadata(rec, sync)
    meta["time_range"] = list(time_range) if time_range else []
    h5io.save(filename, FORMAT, VERSION, {"ephys": meta})
    with h5py.File(filename, "a") as f:
        n = 0
        for label in labels:
            src = rec.source(label)
            t = np.asarray(src.t)
            keep = np.ones(t.size, bool) if not time_range else (t >= time_range[0]) & (t <= time_range[1])
            if label == "Raw":
                _write_source(f, "raw", src, keep)
            else:
                n += 1
                _write_source(f, f"processed{n}", src, keep, src.parameters)


def file_contents(filename: str):
    """[(name, label, megabytes)] of the data types in a KineSync Ephys file."""
    if h5io.file_format(filename) != FORMAT:
        raise h5io.FileFormatError(f"{filename} is not a KineSync Ephys file.")
    out = []
    with h5py.File(filename, "r") as f:
        if int(f.attrs["formatVersion"]) > VERSION:
            raise h5io.FileFormatError(f"{filename} was saved by a newer KineSync.")
        names = (["raw"] if "raw" in f else []) + sorted(
            [k for k in f if k.startswith("processed")], key=lambda k: int(k[9:]))
        for k in names:
            ds = f[k]["data"]
            label = "Raw" if k == "raw" else f"Processed {int(k[9:])}"
            out.append((k, label, ds.size * 4 / 2 ** 20))
    return out


def open_ephys(filename: str, names: list[str]):
    """(Recording, Sync) from a KineSync Ephys file, with the data types in
    names. The data stay on disk and are read one channel at a time."""
    obj = h5io.load(filename, FORMAT, VERSION, lazy=True)
    m = obj["ephys"]
    digital = [DigitalChannel(d["name"], np.asarray(d["rise"], float), np.asarray(d["fall"], float))
               for d in m.get("digital", [])]
    raw = obj.get("raw") if "raw" in names else None
    if raw is not None:
        ds = raw["data"]
        loader = lambda i, ds=ds: ds[:, i]              # noqa: E731
        t, fs = np.asarray(raw["t"], float), raw["sample_rate"]
    else:
        loader, t, fs = None, np.zeros(0), m["sample_rate"]
    rec = Recording(m.get("files", []), m["display_name"], fs, m["channel_names"], m["units"], t,
                    loader, digital, spec=m.get("spec") or {})
    for k in names:
        if k.startswith("processed") and k in obj:
            p = obj[k]
            rec.processed.append(dict(data=p["data"], t=np.asarray(p["t"], float),
                                      sample_rate=float(p["sample_rate"]), parameters=p.get("parameters", {})))
    rec.channel_map = m.get("channel_map")
    rec.sort_by = m.get("sort_by", "")
    rec.selected_channel = int(m.get("selected_channel", 0))
    rec.source_file = filename
    rec.display_name = filename
    return rec, sync_from_dict(m.get("sync"))
