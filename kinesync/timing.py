"""Clock conversion and frame/time helpers shared by all viewers.

Conventions (whole package): frames are numbered 0..N-1; times are seconds.
"""
from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# convert_time
# --------------------------------------------------------------------------
@dataclass
class ConvertInfo:
    slope: float
    offset: float
    drift_ppm: float
    residual_rms: float
    residual_max: float
    n_anchors: int
    residuals: np.ndarray = field(repr=False)


class ResidualWarning(UserWarning):
    """An anchor is far from the straight-line fit."""


def convert_time(source_time, source_anchor, target_anchor, method="linear",
                 max_residual=1e-3, offset=0.0):
    """Convert times from one clock to another using matched anchors.

    Each anchor is one moment known on both clocks: source_anchor[k] and
    target_anchor[k] (e.g. frame numbers and the ephys times of their camera
    TTLs). Between the first and last anchor, 'linear' interpolates between
    neighbouring anchors, so an anchor converts exactly to its partner; 'fit'
    uses the straight-line fit everywhere. Outside the anchors, times follow
    the slope of the straight-line fit, continued from the first/last anchor.

    Returns (target_time, ConvertInfo). target = slope*source + offset for the fit.
    """
    sa = np.asarray(source_anchor, dtype=float).ravel()
    ta = np.asarray(target_anchor, dtype=float).ravel()
    if sa.size != ta.size:
        raise ValueError(f"Anchor counts differ: {sa.size} source and {ta.size} target anchors.")
    if sa.size < 2:
        raise ValueError("At least two anchors are required.")
    if not (np.all(np.isfinite(sa)) and np.all(np.isfinite(ta))):
        raise ValueError("Anchors must be finite.")
    if np.any(np.diff(sa) <= 0) or np.any(np.diff(ta) <= 0):
        raise ValueError("Anchors must be strictly increasing.")
    if method not in ("linear", "fit"):
        raise ValueError("method must be 'linear' or 'fit'")

    slope, intercept = np.polyfit(sa, ta, 1)
    residuals = ta - (slope * sa + intercept)
    info = ConvertInfo(slope=slope, offset=intercept, drift_ppm=(slope - 1) * 1e6,
                       residual_rms=float(np.sqrt(np.mean(residuals ** 2))),
                       residual_max=float(np.max(np.abs(residuals))),
                       n_anchors=sa.size, residuals=residuals)
    if info.residual_max > max_residual:
        warnings.warn(f"An anchor is {info.residual_max:.3g} from the straight-line fit "
                      f"(limit {max_residual:.3g}). Anchors may be missing or extra on one "
                      "clock, or the wrong channel was used.", ResidualWarning, stacklevel=2)

    x = np.asarray(source_time, dtype=float)
    if method == "fit":
        out = slope * x + intercept
    else:
        out = np.interp(x, sa, ta)
        before = x < sa[0]
        after = x > sa[-1]
        out = np.where(before, ta[0] + slope * (x - sa[0]), out)
        out = np.where(after, ta[-1] + slope * (x - sa[-1]), out)
        out = np.where(np.isnan(x), np.nan, out)
    return out + offset, info


# --------------------------------------------------------------------------
# time <-> frame
# --------------------------------------------------------------------------
def time_to_frame(frame_times, t):
    """Index of the frame whose time is nearest t, clamped to the frames with a
    finite time. Works for a scalar t (returns int) or an array."""
    ft = np.asarray(frame_times, dtype=float)
    idx = np.flatnonzero(np.isfinite(ft))
    if idx.size == 0:
        raise ValueError("No aligned frames are available.")
    scalar = np.isscalar(t)
    tt = np.atleast_1d(np.asarray(t, dtype=float))
    if idx.size == 1:
        out = np.full(tt.shape, idx[0])
    else:
        times = ft[idx]                       # increasing
        pos = np.searchsorted(times, tt)
        pos = np.clip(pos, 1, times.size - 1)
        left = times[pos - 1]
        right = times[pos]
        nearer_left = (tt - left) <= (right - tt)
        out = idx[np.where(nearer_left, pos - 1, pos)]
    return int(out[0]) if scalar else out


# --------------------------------------------------------------------------
# zoom window
# --------------------------------------------------------------------------
def zoom_window(lim, t, action):
    """New x-limits: 'in' halves around t, 'out' doubles around t, 'pan'
    re-centres on t (same width) when t reaches the edge of the window."""
    a, b = float(lim[0]), float(lim[1])
    if action in ("in", "out"):
        if t < a or t > b:
            t = (a + b) / 2
        if action == "in":
            return ((t + a) / 2, (t + b) / 2)
        return (a + (a - t), b + (b - t))
    if action == "pan":
        if t <= a or t >= b:
            half = abs(b - a) / 2
            return (t - half, t + half)
        return (a, b)
    raise ValueError(action)


# --------------------------------------------------------------------------
# frame vector typed in the Synchronize dialog
# --------------------------------------------------------------------------
_ALLOWED = re.compile(r"^[0-9\s,;:+\-*/().\[\]eE]*$")


def _eval_number(expr: str, last: int) -> float:
    """Arithmetic on numbers and 'end' (= last frame index), nothing else."""
    tree = ast.parse(expr.replace("end", str(last)), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b
        raise ValueError
    return ev(tree)


def parse_frames(text: str, n_frames: int):
    """Frame indices from text, one per event; NaN marks an event without a frame.

    Syntax (0-based, MATLAB-like): items separated by commas or spaces;
    'a:b' and 'a:step:b' are inclusive ranges; 'end' is the last frame
    (n_frames-1); 'nan' is one dropped event and 'nan(k)' is k of them;
    + - * / and parentheses are allowed; brackets are optional.
    Examples: '0:end', '0, end', 'nan 0:end', '0:1999 nan(5) 2000:end'.

    Returns (frames as float array, problem string or '').
    """
    text = (text or "").strip()
    if not text:
        return np.array([]), "Enter frame numbers, e.g. 0:end"
    last = n_frames - 1
    s = text.replace("[", " ").replace("]", " ").replace(";", ",")
    s = re.sub(r"\bnan\s*\(\s*(\d+)\s*\)", lambda m: " " + ",".join(["NAN"] * int(m.group(1))) + " ",
               s, flags=re.IGNORECASE)
    s = re.sub(r"\bnan\b", "NAN", s, flags=re.IGNORECASE)
    if not _ALLOWED.match(s.replace("NAN", "").replace("end", "")):
        return np.array([]), "Use numbers, end, nan, : , and + - * /"
    # spaces around operators belong to one item; other spaces separate items
    s = re.sub(r"\s*([:+*/])\s*", r"\1", s)
    s = re.sub(r"\s+-\s+", "-", s)
    s = re.sub(r"([(])\s+", r"\1", s)
    s = re.sub(r"\s+([)])", r"\1", s)
    items = [p for p in re.split(r"[,\s]+", s) if p]
    out = []
    try:
        for item in items:
            if item == "NAN":
                out.append(np.nan)
                continue
            parts = item.split(":")
            if len(parts) == 1:
                out.append(_eval_number(parts[0], last))
            elif len(parts) in (2, 3):
                vals = [_eval_number(p, last) for p in parts]
                start, step, stop = (vals[0], 1.0, vals[1]) if len(vals) == 2 else vals
                if step == 0:
                    raise ValueError
                n = int(np.floor((stop - start) / step + 1e-9)) + 1
                if n > 0:
                    out.extend(start + step * np.arange(n))
            else:
                raise ValueError
    except (ValueError, SyntaxError, ZeroDivisionError):
        return np.array([]), "Not a valid frame list"
    frames = np.asarray(out, dtype=float)
    numbers = frames[~np.isnan(frames)]
    if frames.size == 0:
        return frames, "No frames"
    if np.any(~np.isfinite(numbers) | (numbers != np.round(numbers)) | (numbers < 0) | (numbers > last)):
        return frames, f"Frame numbers must be whole numbers from 0 to {last}"
    if np.any(np.diff(numbers) <= 0):
        return frames, "Frame numbers must be increasing"
    return frames, ""
