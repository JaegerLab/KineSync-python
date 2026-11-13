"""The shared state of all KineSync windows: one clock, one zoom window, the
open data, and the synchronization of frames to the ephys clock.

Viewers never talk to each other; they change the Session and listen to its
signals (Qt signals play the role of MATLAB's notify/addlistener).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, Signal

from .timing import convert_time, time_to_frame

MODULES = ("ephys", "video", "pose", "behav")
MODULE_NAMES = {"video": "Video", "ephys": "Ephys", "pose": "Pose", "behav": "Behavior"}


@dataclass
class Sync:
    """Frames (0-based) placed on the ephys clock, made by the Synchronize dialog."""
    method: str                 # 'All frames' | 'Start and stop' | 'Manual selection'
    frames: str                 # the frame list as typed
    sync_video_time: np.ndarray  # ephys time (s) of every frame of the timeline
    video_anchor: np.ndarray    # anchor frame indices
    ephys_anchor: np.ndarray    # anchor ephys times (s)
    digital_channel_name: str
    edge: str                   # 'rising' | 'falling' | 'both'


class Session(QObject):
    time_changed = Signal(float)
    zoom_changed = Signal(float, float)
    info_changed = Signal()       # time base changed: frame rate, sync, frame count
    ephys_changed = Signal()      # ephys data opened or changed (types, preview, channel)
    windows_changed = Signal()    # a window or sub-window opened or closed
    # pose data or selection changed; kind: 'open', 'edit', 'preview', 'selection',
    # 'commit', 'delete', 'close', 'load'
    pose_changed = Signal(str)
    behav_changed = Signal()      # behavior events, selection or visibility changed
    mask_changed = Signal()       # a behavior mask was committed: recalculate events
    mask_preview_changed = Signal()  # a mask preview: redraw the trace colors only

    _instance: "Session | None" = None

    @classmethod
    def instance(cls) -> "Session":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        super().__init__()
        self.current_time = 0.0
        self.zoom = (0.0, 10.0)
        self.typed_frame_rate = 0.0     # 0 = automatic
        self.default_path = ""
        self.video = None               # kinesync.video.reader.VideoReader or None
        self.ephys = None               # kinesync.ephys.recording.Recording or None
        self.pose = None                # kinesync.pose.data.PoseData or None
        self.behav = None               # kinesync.behav.data.BehavData or None
        self.sync: Sync | None = None   # belongs to the ephys recording
        self.windows: dict[str, object] = {}
        self.closing_all = False        # Exit all / Load session: no questions

    def reset(self):
        """A fresh session (all module windows closed), keeping the start folder."""
        self.current_time = 0.0
        self.zoom = (0.0, 10.0)
        self.typed_frame_rate = 0.0
        self.video = self.ephys = self.pose = self.behav = None
        self.sync = None

    def has(self, module: str) -> bool:
        if module == "video":
            return self.video is not None
        if module == "ephys":
            return self.ephys is not None and self.ephys.has_data()
        if module == "pose":
            return self.pose is not None and bool(self.pose.parts)
        if module == "behav":
            return self.behav is not None and bool(self.behav.bodyparts)
        return False

    # ---- clock and zoom -------------------------------------------------
    def set_time(self, t: float):
        t = float(t)
        if t != self.current_time:
            self.current_time = t
            self.time_changed.emit(t)

    def set_zoom(self, a: float, b: float):
        if not (b > a):
            return
        if (a, b) != self.zoom:
            self.zoom = (float(a), float(b))
            self.zoom_changed.emit(*self.zoom)

    # ---- frame rate and frame times --------------------------------------
    def set_frame_rate(self, value: float | None):
        """A typed-in rate overrides the automatic one; None or 0 returns to automatic."""
        value = float(value or 0)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Frame rate must be a non-negative number")
        self.typed_frame_rate = value
        self.info_changed.emit()
        self.time_changed.emit(self.current_time)

    def frame_rate(self) -> tuple[float, str]:
        """(rate, source): typed > sync (1/median interval) > video > 1 Hz.
        source is 'manual', 'sync', 'video' or 'none'."""
        if self.typed_frame_rate > 0:
            return self.typed_frame_rate, "manual"
        if self.is_synced():
            rate = 1.0 / np.median(np.diff(self.sync.sync_video_time))
            if np.isfinite(rate) and rate > 0:
                return float(rate), "sync"
        if self.video is not None and self.video.fps > 0:
            return float(self.video.fps), "video"
        return 1.0, "none"

    def frame_times(self, n_frames: int) -> np.ndarray:
        """Time (s) of frames 0..n_frames-1: synchronized ephys times while the
        sync sets the rate, else frame / rate."""
        rate, source = self.frame_rate()
        if source == "sync":
            s = self.sync
            if s.sync_video_time.size == n_frames:
                return s.sync_video_time.copy()
            t, _ = convert_time(np.arange(n_frames), s.video_anchor, s.ephys_anchor)
            return t
        return np.arange(n_frames) / rate

    def is_synced(self) -> bool:
        return self.sync is not None and self.sync.sync_video_time.size >= 2

    def frame_counts(self) -> dict[str, int]:
        counts = {}
        if self.video is not None:
            counts["video"] = self.video.n_frames
        if self.pose is not None and self.pose.n_frames:
            counts["pose"] = self.pose.n_frames
        if self.behav is not None and self.behav.n_frames:
            counts["behav"] = self.behav.n_frames
        return counts

    def frame_time(self, t: float) -> float:
        """Time of the frame shown at time t (time lines snap to it); t itself
        when no frame-based data is open. Frames of the video, pose or behavior."""
        for n in self.frame_counts().values():
            ft = self.frame_times(n)
            if np.any(np.isfinite(ft)):
                return float(ft[time_to_frame(ft, t)])
        return t

    # ---- behavior events, for every viewer -----------------------------------
    def current_events(self) -> dict | None:
        return self.behav.current_events() if self.behav is not None else None

    # ---- data ------------------------------------------------------------
    def set_ephys(self, recording, sync: Sync | None = None):
        """A new recording replaces the old one and its synchronization."""
        self.ephys = recording
        self.sync = sync
        self.info_changed.emit()
        self.ephys_changed.emit()
        self.windows_changed.emit()
        self.time_changed.emit(self.current_time)

    def set_video(self, reader):
        if self.video is not None and self.video is not reader:
            self.video.close()
        self.video = reader
        self.info_changed.emit()
        self.windows_changed.emit()

    def set_pose(self, pose):
        self.pose = pose
        self.info_changed.emit()
        self.pose_changed.emit("open" if pose is not None else "close")
        self.windows_changed.emit()

    def set_behav(self, behav):
        self.behav = behav
        self.info_changed.emit()
        self.behav_changed.emit()
        self.windows_changed.emit()

    def set_sync(self, sync: Sync | None):
        self.sync = sync
        self.info_changed.emit()
        self.time_changed.emit(self.current_time)

    def remember_path(self, path: str):
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        if folder and os.path.isdir(folder):
            self.default_path = folder
