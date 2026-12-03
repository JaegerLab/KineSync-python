"""An ephys recording, whatever system it came from (Intan, Open Ephys)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class DigitalChannel:
    """A digital input as edge times (s)."""
    name: str
    rise: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fall: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def events(self, edge: str) -> np.ndarray:
        """Event times of 'rising', 'falling' or 'both' edges, in time order."""
        if edge == "rising":
            return self.rise
        if edge == "falling":
            return self.fall
        return np.sort(np.concatenate([self.rise, self.fall]))


def ttl_channels(t, digital, names=None) -> list[DigitalChannel]:
    """Rising and falling edge times of sampled digital inputs.
    t: (n,) sample times; digital: (n, m) 0/1 samples; names: m names
    (default DIN-00, DIN-01, ...)."""
    t = np.asarray(t, dtype=float)
    digital = np.asarray(digital)
    if digital.ndim == 1:
        digital = digital[:, None]
    m = digital.shape[1]
    if not names:
        names = [f"DIN-{k:02d}" for k in range(m)]
    out = []
    for k in range(m):
        edges = np.diff(digital[:, k].astype(np.int8))
        out.append(DigitalChannel(names[k], t[1 + np.flatnonzero(edges > 0)],
                                  t[1 + np.flatnonzero(edges < 0)]))
    return out


def ttl_stats(channel: DigitalChannel):
    """(label, stats): pulse count, median width, rate.
    label e.g. 'DIN-00: 30900 TTL, 10 ms, 100 Hz' ('-' when unknown)."""
    rise = np.asarray(channel.rise, dtype=float)
    fall = np.asarray(channel.fall, dtype=float)
    width = np.nan
    if rise.size and fall.size:
        nxt = np.searchsorted(fall, rise, side="right")   # first fall after each rise
        ended = nxt < fall.size
        if ended.any():
            width = float(np.median(fall[nxt[ended]] - rise[ended]))
    intervals = np.diff(rise)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    freq = float(1 / np.median(intervals)) if intervals.size else np.nan

    if np.isnan(width):
        w = "-"
    elif width < 1:
        w = f"{1000 * width:.3g} ms"
    else:
        w = f"{width:.3g} s"
    f = "-" if np.isnan(freq) else f"{freq:.4g}"
    label = f"{channel.name}: {rise.size} TTL, {w}, {f} Hz"
    return label, {"number": rise.size, "width": width, "freq": freq}


class Source:
    """One data type of a recording ('Raw' or 'Processed k'): channel(i) gives
    channel i on times t."""

    def __init__(self, label, t, sample_rate, loader, n_channels, parameters=None):
        self.label = label
        self.t = t
        self.sample_rate = float(sample_rate)
        self._loader = loader
        self.n_channels = n_channels
        self.parameters = parameters

    def channel(self, i: int) -> np.ndarray:
        return self._loader(i)

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0


class Recording:
    """An ephys recording and the data derived from it.

    Raw analog channels are read on demand (one at a time) through `loader`,
    so long recordings do not have to fit in memory. loader(i) -> 1-D array
    of channel i over the whole recording, in `units`; t: sample times (s).

    processed: list of dicts {data (samples x channels), t, sample_rate,
    parameters} made by pre-processing, shown as 'Processed 1', 2, ...
    spec: how to read the recording again (sessions), e.g.
    {'kind': 'intan', 'files': [...]}.
    """

    CACHE = 4   # raw channels kept in memory

    def __init__(self, files, display_name: str, sample_rate: float,
                 channel_names: list[str], units: str, t: np.ndarray,
                 loader: Callable[[int], np.ndarray] | None, digital: list[DigitalChannel],
                 spec: dict | None = None):
        self.files = list(files)
        self.display_name = display_name
        self.sample_rate = float(sample_rate)
        self.channel_names = list(channel_names)
        self.units = units
        self.t = np.asarray(t, dtype=float)
        self.digital = digital
        self.spec = spec or {}
        self.source_file = ""             # a KineSync ephys file it was opened from
        self.processed: list[dict] = []
        self.temp: dict | None = None     # pre-process preview {t, data}
        self.channel_map: dict | None = None   # {'columns': [...], 'rows': [[...], ...]}
        self.sort_by = ""
        self.selected_type = "Raw"
        self.selected_channel = 0
        self._loader = loader
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    @property
    def n_samples(self) -> int:
        return self.t.size

    @property
    def duration(self) -> float:
        src = self.current_source()
        if src is not None:
            return src.duration
        return float(self.t[-1]) if self.t.size else 0.0

    @property
    def has_raw(self) -> bool:
        return self._loader is not None and self.t.size > 0

    def has_data(self) -> bool:
        return bool(self.types())

    def channel(self, i: int) -> np.ndarray:
        """Raw channel i."""
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        data = np.asarray(self._loader(i), dtype=np.float32)
        self._cache[i] = data
        while len(self._cache) > self.CACHE:
            self._cache.popitem(last=False)
        return data

    # ---- data types ----------------------------------------------------------
    def types(self) -> list[str]:
        labels = ["Raw"] if self.has_raw else []
        return labels + [f"Processed {k + 1}" for k in range(len(self.processed))]

    def source(self, label: str) -> Source:
        if label not in self.types():
            raise KeyError(f'No ephys data of type "{label}".')
        n = len(self.channel_names)
        if label == "Raw":
            return Source("Raw", self.t, self.sample_rate, self.channel, n)
        p = self.processed[int(label.split()[1]) - 1]
        data = p["data"]
        return Source(label, p["t"], p["sample_rate"],
                      lambda i: np.asarray(data[:, i], dtype=np.float32), n, p["parameters"])

    def current_source(self) -> Source | None:
        types = self.types()
        if not types:
            return None
        if self.selected_type not in types:
            self.selected_type = types[0]
        return self.source(self.selected_type)

    def delete_type(self, label: str):
        """Remove 'Raw' or 'Processed k'; the remaining processed types are
        renumbered. Metadata (channels, digital, sync) is kept."""
        if label not in self.types():
            raise KeyError(label)
        if label == "Raw":
            self._loader = None
            self._cache.clear()
        else:
            del self.processed[int(label.split()[1]) - 1]
        self.temp = None

    # ---- channel names and map -------------------------------------------------
    def channel_labels(self) -> list[str]:
        """Names shown in the channel list: the channel map row joined, if loaded."""
        if not self.channel_map:
            return list(self.channel_names)
        return [", ".join([self.channel_names[i]] + [str(v) for v in row])
                for i, row in enumerate(self.channel_map["rows"])]

    def channel_order(self) -> list[int]:
        """Channel indices in list order: sorted by the channel map column
        sort_by, or the analog channel order when sort_by is empty."""
        n = len(self.channel_names)
        if not self.channel_map or self.sort_by not in self.channel_map["columns"]:
            return list(range(n))
        col = self.channel_map["columns"].index(self.sort_by)
        keys = [row[col] for row in self.channel_map["rows"]]
        return sorted(range(n), key=lambda i: (str(type(keys[i])), keys[i]))


def read_channel_map(filename: str, n_channels: int) -> dict:
    """Channel map csv with a header row: one row per channel, or two per
    channel for differential recordings (every other row is used)."""
    import csv
    with open(filename, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("The channel map is empty.")
    header, body = rows[0], rows[1:]
    if len(body) == 2 * n_channels:
        body = body[::2]
    elif len(body) != n_channels:
        raise ValueError(f"The channel map has {len(body)} rows; the recording has {n_channels} channels.")

    def value(s):
        try:
            v = float(s)
            return int(v) if v.is_integer() else v
        except ValueError:
            return s.strip()
    return {"columns": [h.strip() for h in header], "rows": [[value(c) for c in r] for r in body]}
