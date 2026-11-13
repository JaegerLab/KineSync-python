"""Behavior data: body parts imported from pose, their speed and events, the
analysis mask and the ETA results; saving and reading behavior files."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import h5io
from ..mathutil import mround
from .events import EVENT_TYPES, auto_rest_threshold, detect_events, smooth_speed

TRACES = ("x", "y", "speed")
FORMAT, VERSION = "KineSync behav", 1


def event_options(trace: str) -> list[str]:
    if trace == "speed":
        return list(EVENT_TYPES)
    return ["rising", "falling", "peak", "valley"]


@dataclass
class Bodypart:
    name: str
    raw_x: np.ndarray            # pixels, per frame
    raw_y: np.ndarray
    thresh: dict = field(default_factory=lambda: dict(x=np.nan, y=np.nan, speed=np.nan, near_zero=np.nan))
    x: np.ndarray | None = None  # cm
    y: np.ndarray | None = None
    speed: np.ndarray | None = None   # cm/s
    events: dict = field(default_factory=dict)
    near_zero_threshold: float = np.nan
    near_zero_status: str = ""

    def trace(self, kind: str) -> np.ndarray:
        return {"x": self.x, "y": self.y, "speed": self.speed}[kind]


class BehavData:
    def __init__(self, bodyparts: list[Bodypart], source: str = "", filename: str = ""):
        self.bodyparts = bodyparts
        n = self.n_frames
        self.source = source            # 'pose_module' (follows the Pose viewer) or a file
        self.filename = filename        # the pose file the body parts came from
        self.display_name = ""          # behavior file last opened or saved
        self.source_file = ""           # behavior file opened (Save may not overwrite it)
        self.mask = np.ones(n, bool)
        self.mask_temp: np.ndarray | None = None
        self.mask_temp_trace: dict | None = None
        self.mask_param: dict | None = None
        self.eta: list[dict] = []
        self.selection = dict(bodypart=0, trace="x", event="rising", show=True)
        self.resolution = 30.0          # px / cm
        self.min_interval = 0.2         # s
        self.t = np.zeros(n)
        self.speed_factor = 1.0
        self.events_valid = False
        self.events_bodypart = -1
        self.events_trace = ""

    @property
    def n_frames(self) -> int:
        return self.bodyparts[0].raw_x.size if self.bodyparts else 0

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.bodyparts]

    @property
    def selected(self) -> Bodypart:
        return self.bodyparts[self.selection["bodypart"]]

    # ---- calculations ------------------------------------------------------------------
    def compute_speeds(self, frame_rate: float, t: np.ndarray):
        """x, y in cm and speed in cm/s for every body part; the frame times."""
        self.speed_factor = frame_rate / self.resolution
        for b in self.bodyparts:
            b.x = b.raw_x / self.resolution
            b.y = b.raw_y / self.resolution
            b.speed = smooth_speed(b.raw_x, b.raw_y, 3) * self.speed_factor
        self.t = np.asarray(t, float)

    def threshold(self, idx: int | None = None, trace: str | None = None) -> float:
        """The threshold of a body part / trace: set by hand, else the mean."""
        idx = self.selection["bodypart"] if idx is None else idx
        trace = self.selection["trace"] if trace is None else trace
        th = self.bodyparts[idx].thresh[trace]
        if np.isnan(th):
            v = self.bodyparts[idx].trace(trace)
            th = float(np.nanmean(v)) if np.any(np.isfinite(v)) else 0.0
            if not np.isfinite(th):
                th = 0.0
        return th

    def compute_events(self, frame_rate: float):
        """Events of the selected body part and trace (getEvents)."""
        self.events_valid = False
        idx, trace = self.selection["bodypart"], self.selection["trace"]
        b = self.bodyparts[idx]
        v = b.trace(trace)
        th = self.threshold(idx, trace)
        if self.selection["event"] not in event_options(trace):
            self.selection["event"] = "rising"
        near_zero = np.nan
        if trace == "speed":
            near_zero = b.thresh.get("near_zero", np.nan)
            if np.isfinite(near_zero):
                b.near_zero_status = "Set by hand. Clear the field to estimate it automatically."
            else:
                near_zero, status = auto_rest_threshold(v, frame_rate)
                b.near_zero_status = f"Automatic: {status}. Type a value to override."
        b.near_zero_threshold = near_zero
        interval = max(1, mround(self.min_interval * frame_rate))
        mask = self.mask & np.isfinite(self.t)
        b.events = detect_events(v, mask, th, interval, near_zero)
        self.events_bodypart, self.events_trace = idx, trace
        self.events_valid = True

    def events_current(self) -> bool:
        return (self.events_valid and self.events_bodypart == self.selection["bodypart"]
                and self.events_trace == self.selection["trace"])

    def current_events(self) -> dict | None:
        """Events to draw in every viewer: idx, t (s), x, y (pixels), or None."""
        if not self.events_current() or not self.selection["show"]:
            return None
        b = self.selected
        idx = b.events.get(self.selection["event"])
        if idx is None:
            return None
        idx = np.asarray(idx, int)
        return dict(idx=idx, t=self.t[idx], x=b.raw_x[idx], y=b.raw_y[idx])

    def current_mask(self) -> np.ndarray:
        return self.mask_temp if self.mask_temp is not None else self.mask


# ==========================================================================
# files
# ==========================================================================
def save_behav(filename: str, g: BehavData, frame_rate: float, time_range=None):
    """Body parts (raw pixels, thresholds), selection, mask, mask settings,
    ETA results and settings. time_range (t1, t2): frames outside become NaN
    and are masked out; the length stays the same."""
    mask = g.mask.copy()
    parts = []
    outside = np.zeros(g.n_frames, bool)
    if time_range:
        outside = ~((g.t >= time_range[0]) & (g.t <= time_range[1]))
        mask[outside] = False
    for b in g.bodyparts:
        x, y = b.raw_x.copy(), b.raw_y.copy()
        x[outside] = np.nan
        y[outside] = np.nan
        parts.append(dict(name=b.name, raw_x=x, raw_y=y, thresh=dict(b.thresh)))
    obj = dict(bodypart=parts, selection=dict(g.selection), mask=mask.astype(np.uint8),
               mask_param=g.mask_param, eta=g.eta, source=g.source, filename=g.filename,
               resolution=g.resolution, min_interval=g.min_interval, frame_rate=frame_rate,
               time_range=list(time_range) if time_range else [])
    h5io.save(filename, FORMAT, VERSION, {"behav": obj})


def behav_from_dict(d: dict) -> BehavData:
    parts = []
    for p in d["bodypart"]:
        th = dict(x=np.nan, y=np.nan, speed=np.nan, near_zero=np.nan)
        th.update({k: (np.nan if v is None else float(v)) for k, v in (p.get("thresh") or {}).items()})
        parts.append(Bodypart(p["name"], np.asarray(p["raw_x"], float), np.asarray(p["raw_y"], float), th))
    if not parts:
        raise h5io.FileFormatError("The behavior file has no body parts.")
    n = parts[0].raw_x.size
    if any(p.raw_x.size != n or p.raw_y.size != n for p in parts) or np.asarray(d["mask"]).size != n:
        raise h5io.FileFormatError("Body parts and mask differ in length.")
    g = BehavData(parts, d.get("source", ""), d.get("filename", "") or "")
    g.mask = np.asarray(d["mask"]).astype(bool)
    g.mask_param = d.get("mask_param")
    g.eta = list(d.get("eta") or [])
    sel = dict(g.selection)
    sel.update(d.get("selection") or {})
    if not (0 <= int(sel["bodypart"]) < len(parts)):
        sel["bodypart"] = 0
    sel["bodypart"] = int(sel["bodypart"])
    g.selection = sel
    g.resolution = float(d.get("resolution", 30))
    g.min_interval = float(d.get("min_interval", 0.2))
    return g


def read_behav(filename: str):
    """(BehavData, frame rate it was saved at)."""
    obj = h5io.load(filename, FORMAT, VERSION)
    d = obj["behav"]
    return behav_from_dict(d), float(d.get("frame_rate", 0))
