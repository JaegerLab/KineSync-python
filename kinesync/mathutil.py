"""Numerical helpers that reproduce the MATLAB functions KineSync was built on
(round, movmean, fastsmooth, findpeaks), so results match the MATLAB version."""
from __future__ import annotations

import numpy as np
from scipy.signal import peak_prominences


def mround(x):
    """MATLAB round: halves away from zero."""
    x = np.asarray(x, float)
    out = np.sign(x) * np.floor(np.abs(x) + 0.5)
    return int(out) if out.ndim == 0 else out.astype(int)


def movmean(x, w: int, omitnan: bool = True) -> np.ndarray:
    """MATLAB movmean(x, w, 'Endpoints', 'shrink') along the first axis
    ('omitnan' when omitnan). An even window spans w/2 before and w/2-1 after."""
    x = np.asarray(x, float)
    n = x.shape[0]
    w = int(w)
    before = w // 2 if w % 2 == 0 else (w - 1) // 2
    after = w - 1 - before
    lo = np.clip(np.arange(n) - before, 0, n)
    hi = np.clip(np.arange(n) + after + 1, 0, n)
    finite = np.isfinite(x)
    v = np.where(finite, x, 0.0) if omitnan else x
    pad = [(1, 0)] + [(0, 0)] * (x.ndim - 1)
    cs = np.pad(np.cumsum(v, axis=0), pad)
    s = cs[hi] - cs[lo]
    if omitnan:
        cn = np.pad(np.cumsum(finite, axis=0), pad)
        cnt = cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    cnt = (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    return s / cnt


def fastsmooth(y, w, ends: int = 0) -> np.ndarray:
    """Sliding-average smooth of width w (+Shared/fastsmooth.m, type 1), column-wise.
    ends=0: the first/last w/2 points are zero; ends=1: tapered smooths."""
    y = np.asarray(y, float)
    one_d = y.ndim == 1
    if one_d:
        y = y[:, None]
    L = y.shape[0]
    if L == 0:
        return y[:, 0] if one_d else y
    w_raw = float(w)
    w = int(min(L, max(1, mround(w_raw))))
    if w == 1:
        out = y.copy()
    elif w == L or not np.all(np.isfinite(y)):
        out = movmean(y, w, omitnan=False)
    else:
        halfw = mround(w / 2)
        cs = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y, axis=0)])
        sums = cs[w:] - cs[:-w]                      # sums[i] = sum y[i:i+w]
        out = np.zeros_like(y)
        out[halfw - 1: L - w + halfw] = sums[: L - w + 1]
        out = out / w
        if ends == 1:
            start = (w_raw + 1) / 2
            out[0] = (y[0] + y[1]) / 2
            for k in range(2, int(np.floor(start)) + 1):
                out[k - 1] = y[: 2 * k - 1].mean(axis=0)
                out[L - k] = y[L - 2 * k + 1:].mean(axis=0)
            out[L - 1] = (y[L - 1] + y[L - 2]) / 2
    return out[:, 0] if one_d else out


def findpeaks(y, min_prominence: float = 0.0, min_distance: int = 0):
    """MATLAB findpeaks(y, 'MinPeakProminence', p, 'MinPeakDistance', d) for a
    signal without NaN: (values, indices). A flat peak counts at its first
    sample; prominence is filtered first, then the largest peaks within the
    distance are kept (|di| <= d removes the smaller one)."""
    y = np.asarray(y, float)
    n = y.size
    if n < 3:
        return np.zeros(0), np.zeros(0, int)
    # local maxima, keeping the first of equal neighbours
    keep = np.concatenate([[True], y[1:] != y[:-1]])
    idx = np.flatnonzero(keep)
    v = y[idx]
    s = np.sign(np.diff(np.concatenate([[np.nan], v, [np.nan]])))
    with np.errstate(invalid="ignore"):
        is_max = np.diff(s) < 0
    pk = idx[np.flatnonzero(is_max)]
    if pk.size == 0:
        return np.zeros(0), np.zeros(0, int)
    if min_prominence > 0:
        prom = peak_prominences(y, pk)[0]
        pk = pk[prom >= min_prominence]
    if min_distance > 0 and pk.size > 1:
        order = np.argsort(-y[pk], kind="stable")
        locs = pk[order]
        delete = np.zeros(locs.size, bool)
        for i in range(locs.size):
            if not delete[i]:
                delete |= (locs >= locs[i] - min_distance) & (locs <= locs[i] + min_distance)
                delete[i] = False
        pk = np.sort(locs[~delete])
    return y[pk], pk


def pct(x, p):
    """Percentile with linear interpolation between order statistics (as in
    +Behav/auto_rest_threshold.m)."""
    x = np.sort(np.asarray(x, float)[np.isfinite(x)])
    if x.size == 0:
        return np.nan
    pos = (x.size - 1) * p / 100
    a, b = int(np.floor(pos)), int(np.ceil(pos))
    return x[a] + (pos - a) * (x[b] - x[a])
