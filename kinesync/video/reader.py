"""Frame-accurate video reading with PyAV (FFmpeg).

frame(i) returns frame i (0-based) as an RGB array (height, width, 3).
Frames are identified by their presentation time stamp (pts). For a
constant-frame-rate file (most camera recordings) frame i has pts
pts0 + i*step, so no index has to be built; otherwise every packet's pts
is read once when the file opens.
"""
from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction

import av
import numpy as np


class VideoReader:
    CACHE = 16          # decoded frames kept
    FORWARD = 60        # decode forward instead of seeking when the target is this close

    def __init__(self, filename: str):
        self.filename = filename
        self._c = av.open(filename)
        self._s = self._c.streams.video[0]
        self._s.thread_type = "AUTO"
        s = self._s
        self.width = s.codec_context.width
        self.height = s.codec_context.height
        rate = s.average_rate or s.guessed_rate or Fraction(0)
        self.fps = float(rate)
        self._tb = s.time_base
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._decoder = None
        self._last = -1           # index of the last decoded frame (decoder position)
        self._pts = None          # sorted pts of all frames, when not constant rate

        first = self._seek_decode(None)
        self._pts0 = first.pts
        self._step = None
        n = s.frames
        if rate and n > 0:
            step = 1 / (rate * self._tb)
            if step.denominator == 1:
                self._step = int(step)
                self.n_frames = int(n)
                # verify the last frame sits where a constant rate puts it
                last_pts = self._pts0 + (n - 1) * self._step
                f = self._seek_decode(last_pts)
                if f is None or f.pts != last_pts:
                    self._step = None
        if self._step is None:
            self._build_index()
        self._decoder = None
        self._last = -1

    # ---- index ------------------------------------------------------------
    def _build_index(self):
        self._c.seek(0, stream=self._s)
        pts = [p.pts for p in self._c.demux(self._s) if p.pts is not None]
        self._pts = np.sort(np.asarray(pts, dtype=np.int64))
        self._pts0 = int(self._pts[0])
        self.n_frames = int(self._pts.size)
        if self.n_frames > 1:
            self.fps = float(1 / (np.median(np.diff(self._pts)) * self._tb))

    def _pts_of(self, i: int) -> int:
        return self._pts0 + i * self._step if self._step else int(self._pts[i])

    def _index_of(self, pts: int) -> int:
        if self._step:
            return int(round((pts - self._pts0) / self._step))
        return int(np.searchsorted(self._pts, pts))

    # ---- decoding ---------------------------------------------------------
    def _seek_decode(self, target_pts):
        """Seek to the keyframe before target_pts (None = start) and decode up to it."""
        self._c.seek(0 if target_pts is None else int(target_pts), stream=self._s,
                     backward=True, any_frame=False)
        self._decoder = self._c.decode(self._s)
        frame = None
        for frame in self._decoder:
            if frame.pts is None:
                continue
            if target_pts is None or frame.pts >= target_pts:
                break
        return frame

    def _next(self):
        for frame in self._decoder:
            if frame.pts is not None:
                return frame
        return None

    def frame(self, i: int) -> np.ndarray:
        i = int(min(max(i, 0), self.n_frames - 1))
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        frame = None
        if self._decoder is not None and 0 < i - self._last <= self.FORWARD:
            target = self._pts_of(i)
            while True:
                frame = self._next()
                if frame is None or frame.pts >= target:
                    break
        if frame is None:
            frame = self._seek_decode(self._pts_of(i))
        if frame is None:
            raise IOError(f"Cannot decode frame {i} of {self.filename}")
        self._last = self._index_of(frame.pts)
        img = frame.to_ndarray(format="rgb24")
        self._cache[i] = img
        while len(self._cache) > self.CACHE:
            self._cache.popitem(last=False)
        return img

    def close(self):
        try:
            self._c.close()
        except Exception:
            pass
