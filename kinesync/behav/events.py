"""Behavior calculations: speed, event detection, resting-speed threshold.
Ports of +Behav/smooth_speed.m, detect_events.m and auto_rest_threshold.m;
frame indices are 0-based."""
from __future__ import annotations

import numpy as np

from ..mathutil import fastsmooth, findpeaks, movmean, mround, pct

EVENT_TYPES = ("rising", "falling", "onset", "offset", "peak", "valley")


def smooth_speed(x, y, n: int) -> np.ndarray:
    """Displacement over n frames / n (pixels per frame), centred, smoothed
    over n frames."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape != y.shape:
        raise ValueError("x and y size mismatch.")
    if x.size <= n:
        return np.zeros(x.size)
    sp = np.hypot(np.roll(x, -n) - x, np.roll(y, -n) - y) / n
    sp[-n:] = 0
    sp = np.roll(sp, mround(n / 2))
    if n > 1:
        sp = fastsmooth(sp, n)
    return sp


def detect_events(trace, mask, threshold, min_interval: int, near_zero=np.nan) -> dict:
    """Frame indices of each event type in one trace.

    rising: last frame at or below the threshold before it is crossed upward;
    falling: first frame at or below after a downward crossing; onset/offset:
    the nearest frame at or below near_zero before a rising / after a falling
    crossing; peak/valley: prominent local extrema (prominence >= the trace's
    SD, at least min_interval frames apart) above / below the threshold;
    masked: first frame of each masked period. Excluded frames (mask false)
    never take part.
    """
    trace = np.asarray(trace, float).copy()
    mask = np.asarray(mask, bool)
    if mask.size != trace.size:
        raise ValueError("Mask and trace sizes differ.")
    if int(min_interval) != min_interval or min_interval < 1:
        raise ValueError("min_interval must be a positive integer.")
    trace[~mask] = np.nan
    empty = np.zeros(0, int)
    ev = {k: empty for k in EVENT_TYPES}
    ev["masked"] = np.flatnonzero(np.diff((~mask).astype(int)) == 1) + 1
    if not np.isfinite(threshold) or not np.any(np.isfinite(trace)):
        return ev
    with np.errstate(invalid="ignore"):
        a, b = trace[:-1], trace[1:]
        rising = np.flatnonzero((a <= threshold) & (b > threshold))
        falling = np.flatnonzero((a > threshold) & (b <= threshold)) + 1
    ev["rising"], ev["falling"] = rising, falling
    n = trace.size
    onset, offset = [], []
    for f in rising:
        prev = falling[falling <= f]
        frm = prev[-1] if prev.size else 0
        rng = np.arange(frm, f + 1)
        gap = np.flatnonzero(~np.isfinite(trace[rng]))
        if gap.size:
            rng = rng[gap[-1] + 1:]
        with np.errstate(invalid="ignore"):
            j = np.flatnonzero(trace[rng] <= near_zero)
        if j.size:
            onset.append(rng[j[-1]])
    for f in falling:
        nxt = rising[rising >= f]
        to = nxt[0] if nxt.size else n - 1
        rng = np.arange(f, to + 1)
        gap = np.flatnonzero(~np.isfinite(trace[rng]))
        if gap.size:
            rng = rng[:gap[0]]
        with np.errstate(invalid="ignore"):
            j = np.flatnonzero(trace[rng] <= near_zero)
        if j.size:
            offset.append(rng[j[0]])
    ev["onset"] = np.unique(np.asarray(onset, int))
    ev["offset"] = np.unique(np.asarray(offset, int))

    # each finite run on its own: peaks cannot bridge excluded periods
    finite = np.isfinite(trace)
    d = np.diff(np.concatenate([[0], finite.astype(int), [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    prominence = np.nanstd(trace, ddof=1)
    peaks, valleys = [], []
    for s, e in zip(starts, stops):
        seg = trace[s:e + 1]
        if seg.size < 3:
            continue
        distance = min(int(min_interval), seg.size - 2)
        val, idx = findpeaks(seg, prominence, distance)
        peaks.append(s + idx[val >= threshold])
        _, idx = findpeaks(-seg, prominence, distance)
        valleys.append(s + idx[seg[idx] <= threshold])
    ev["peak"] = np.concatenate(peaks).astype(int) if peaks else empty
    ev["valley"] = np.concatenate(valleys).astype(int) if valleys else empty
    return ev


def auto_rest_threshold(speed, fs: float):
    """Near-zero speed estimated from sustained resting windows (75th
    percentile of their speeds). Returns (threshold or NaN, status text)."""
    if not (np.isfinite(fs) and fs > 0):
        raise ValueError("fs must be a positive number.")
    speed = np.asarray(speed, float)
    n = speed.size
    window = max(3, mround(0.15 * fs))
    margin = int(np.ceil(window / 2)) + 3
    if n <= 2 * margin + window:
        return np.nan, "Trace too short"
    none = "No distinct resting-speed cluster"
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(speed) & (speed >= 0)
    valid[:margin] = False
    valid[-margin:] = False
    filtered = np.where(valid, speed, np.nan)
    smoothed = movmean(filtered, window, omitnan=True)
    v = smoothed[valid]
    if v.size < 30 or v.max() <= v.min():
        return np.nan, none
    scale = pct(v[v > 0], 50)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    z = np.log1p(smoothed / scale)
    hi = pct(z[valid], 99.5)
    if not np.isfinite(hi) or hi <= 0:
        return np.nan, none
    edges = np.linspace(0, hi, 65)
    counts, _ = np.histogram(z[valid], edges)
    counts = np.convolve(counts.astype(float), np.array([1, 2, 3, 2, 1]) / 9, mode="same")
    c1 = np.concatenate([[np.nan], counts])          # 1-based view, as in MATLAB
    m = counts.size
    is_peak = (counts > np.concatenate([[0], counts[:-1]])) & (counts >= np.concatenate([counts[1:], [0]]))
    peaks = np.flatnonzero(is_peak) + 1
    peaks = peaks[c1[peaks] >= 0.02 * counts.max()]
    total = counts.sum()
    cut = np.nan
    for ia, lo in enumerate(peaks):
        for up in peaks[ia + 1:]:
            if up - lo < 4:
                continue
            inner = c1[lo + 1:up]
            j = int(np.argmin(inner)) + 1
            depth = inner[j - 1]
            valley = lo + j
            if depth > 0.5 * min(c1[lo], c1[up]):
                continue
            if c1[1:valley + 1].sum() < 0.05 * total:
                continue
            cut = edges[valley]                       # MATLAB edges(valley+1)
            break
        if np.isfinite(cut):
            break
    if not np.isfinite(cut) and peaks.size and c1[peaks[0]] == counts.max():
        lo = peaks[0]
        below = np.flatnonzero(c1[1:lo + 1] < c1[lo] / 2)
        if below.size:
            left = below[-1] + 1
            half = left + (c1[lo] / 2 - c1[left]) / (c1[left + 1] - c1[left])
            valley = int(min(m, np.ceil(lo + 2 * (lo - half))))
            share = c1[1:valley + 1].sum() / total
            if 0.05 <= share <= 0.95:
                cut = edges[valley]
    if not np.isfinite(cut):
        return np.nan, none
    with np.errstate(invalid="ignore"):
        candidate = valid & (z <= cut)
    rest = np.zeros(n, bool)
    d = np.diff(np.concatenate([[0], candidate.astype(int), [0]]))
    h = int(np.ceil(window / 2))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
        a, b = s + h, e - h
        if b - a + 1 >= window:
            rest[a:b + 1] = True
    if rest.sum() < 10:
        return np.nan, "No sustained resting windows"
    return float(pct(speed[rest], 75)), "Estimated from sustained resting windows"
