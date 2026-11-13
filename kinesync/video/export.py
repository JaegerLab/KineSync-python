"""Write a video with the markers drawn into the pixels (ports of
+Video/draw_markers.m and write_marked_video.m)."""
from __future__ import annotations

from typing import Callable

import av
import numpy as np

from .. import styles

EVENT_WIDTH = 2       # points
POSE_WIDTH = 2
MARKER_SIZE = 6       # points across


def event_alpha(event_t, frame_t):
    """Opacity of an event marker: 1 at the event, fading over about a second."""
    d = np.minimum(np.abs(np.asarray(event_t, float) - frame_t), 700)   # exp(700) still fits
    return 2 / (1 + np.exp(d))


def _box(shape, x, y, h):
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    r0, r1 = max(0, int(np.floor(y - h))), min(shape[0] - 1, int(np.ceil(y + h)))
    c0, c1 = max(0, int(np.floor(x - h))), min(shape[1] - 1, int(np.ceil(x + h)))
    if r1 < r0 or c1 < c0:
        return None
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    return (slice(r0, r1 + 1), slice(c0, c1 + 1)), rr, cc


def _blend(out, box, mask, color, alpha):
    if box is None or not mask.any():
        return
    sl = box[0]
    patch = out[sl]
    patch[mask] = (1 - alpha) * patch[mask] + alpha * np.asarray(color, float)


def draw_markers(img: np.ndarray, state: dict, frame: int, frame_t: float, px_per_point: float) -> np.ndarray:
    """Event rings (fading with time from the frame) and the pose '+' drawn
    into an RGB uint8 frame. state: {'pose': (x, y arrays) or None,
    'events': {'t', 'x', 'y'} or None}. Coordinates are image pixels."""
    out = img.astype(float)
    marker = MARKER_SIZE * px_per_point
    ew = max(1.0, EVENT_WIDTH * px_per_point)
    pw = max(1.0, POSE_WIDTH * px_per_point)
    ev = state.get("events")
    if ev is not None and len(ev["t"]):
        for t, x, y, a in zip(ev["t"], ev["x"], ev["y"], event_alpha(ev["t"], frame_t)):
            b = _box(out.shape, x, y, marker / 2 + ew)
            if b is not None:
                _, rr, cc = b
                _blend(out, b, np.abs(np.hypot(cc - x, rr - y) - marker / 2) <= ew / 2,
                       styles.EVENT, a)
    pose = state.get("pose")
    if pose is not None and frame < len(pose[0]):
        x, y = pose[0][frame], pose[1][frame]
        b = _box(out.shape, x, y, marker / 2 + pw)
        if b is not None:
            _, rr, cc = b
            dx, dy = np.abs(cc - x), np.abs(rr - y)
            a = marker / 2
            _blend(out, b, ((dx <= a) & (dy <= pw / 2)) | ((dy <= a) & (dx <= pw / 2)),
                   styles.POSE_MARKER, 1.0)
    return np.round(out).astype(np.uint8)


def write_marked_video(filename: str, reader, frames: np.ndarray, t: np.ndarray, state: dict,
                       px_per_point: float, rate: float, quality: int,
                       progress: Callable[[int, int, np.ndarray], bool]) -> int:
    """Write the consecutive frames with markers (H.264). quality 0-100.
    progress(k, n, img) -> False stops. The file is always closed, so a
    partial video stays playable. Returns the number of frames written."""
    container = av.open(filename, "w")
    written = 0
    try:
        from fractions import Fraction
        stream = container.add_stream("libx264", rate=Fraction(rate).limit_denominator(1000))
        h, w = reader.height + reader.height % 2, reader.width + reader.width % 2
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(round(40 - 0.3 * quality)))}
        n = len(frames)
        for k, f in enumerate(frames):
            img = draw_markers(reader.frame(int(f)), state, int(f), float(t[f]), px_per_point)
            if img.shape[0] != h:
                img = np.concatenate([img, img[-1:]], axis=0)
            if img.shape[1] != w:
                img = np.concatenate([img, img[:, -1:]], axis=1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                container.mux(packet)
            written = k + 1
            if not progress(k + 1, n, img):
                break
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return written
