"""Event-triggered average of an ephys signal (port of +Behav/eta.m)."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from ..mathutil import mround

METHODS = ("none", "global", "random_time", "isi_shuffle", "dither")
METHOD_NAMES = {"none": "No control", "global": "Global (SEM)", "random_time": "Random time",
                "isi_shuffle": "ISI shuffle", "dither": "Dither Offset"}


class EtaError(ValueError):
    """A problem to show to the user."""


def event_average(signal, indices, max_lag: int):
    """(y, counts): mean of signal[i + lag] over events i, for lag -max_lag..max_lag,
    using only finite samples inside the signal. Duplicate events count twice."""
    n = signal.size
    lags = np.arange(-max_lag, max_lag + 1)
    num = np.zeros(lags.size)
    cnt = np.zeros(lags.size)
    idx = np.asarray(indices, int)
    if idx.size == 0:
        return np.full(lags.size, np.nan), cnt
    padded = np.concatenate([np.full(max_lag, np.nan), signal, np.full(max_lag, np.nan)])
    for c in range(0, idx.size, 256):
        pos = idx[c:c + 256, None] + lags[None, :] + max_lag
        pos = np.clip(pos, 0, padded.size - 1)
        vals = padded[pos]
        ok = np.isfinite(vals)
        num += np.where(ok, vals, 0).sum(axis=0)
        cnt += ok.sum(axis=0)
    y = np.full(lags.size, np.nan)
    keep = cnt > 0
    y[keep] = num[keep] / cnt[keep]
    return y, cnt


def eta(signal, signal_t, event_time, max_lag=0.5, method="dither", n_rep=100, offset=1.0,
        zscore=False, n_std=3.0, confirm: Callable[[float], str] | None = None, rng=None) -> dict:
    """ETA with a null control. confirm(estimated_seconds) is asked when the
    repeated control would take over 5 s: 'continue', 'global' or 'none'.
    Returns a dict: t, y, max_lag, method (as computed), n_rep, offset, zscore,
    n_std, random_mean, random_std, event_num, sample_rate, sample_count,
    removed (events outside the recording)."""
    if method not in METHODS:
        raise EtaError(f"method must be one of {', '.join(METHODS)}.")
    rng = np.random.default_rng() if rng is None else rng
    signal = np.asarray(signal, float).ravel().copy()
    if not np.any(np.isfinite(signal)):
        raise EtaError("The signal has no finite samples.")
    signal[~np.isfinite(signal)] = np.nan
    t = np.asarray(signal_t, float).ravel()
    if t.size != signal.size or t.size < 2:
        raise EtaError("Signal and time must have the same length (at least 2).")
    dt = np.median(np.diff(t))
    if np.any(np.abs(np.diff(t) - dt) > max(1e-9, dt * 1e-3)):
        raise EtaError("ETA requires a regularly sampled signal without timestamp gaps.")
    fs = 1 / dt
    n = signal.size
    max_lag = min(max_lag, t[-1] - t[0])
    ev = np.sort(np.asarray(event_time, float)[np.isfinite(event_time)])
    keep = (ev >= t[0]) & (ev <= t[-1])
    removed = int((~keep).sum())
    ev = ev[keep]
    idx = mround((ev - t[0]) * fs) if ev.size else np.zeros(0, int)
    idx = np.atleast_1d(idx)
    if idx.size == 0:
        raise EtaError("No event times fall within the ephys recording.")
    n_rep = max(1, int(mround(n_rep)))
    lag = int(mround(max_lag * fs))
    lags_t = np.arange(-lag, lag + 1) / fs
    t0 = time.perf_counter()
    y, count = event_average(signal, idx, lag)
    elapsed = time.perf_counter() - t0

    actual = method
    if method not in ("none", "global") and confirm is not None and elapsed * n_rep > 5:
        answer = confirm(elapsed * n_rep)
        if answer in ("global", "none"):
            actual = answer

    rand_mean = np.zeros(lags_t.size)
    rand_std = np.zeros(lags_t.size)
    if actual == "global":
        rand_mean[:] = np.nanmean(signal)
        with np.errstate(divide="ignore", invalid="ignore"):
            rand_std = np.nanstd(signal, ddof=1) / np.sqrt(count)
        rand_std[count == 0] = np.nan
    elif actual != "none":
        reps = np.zeros((lags_t.size, n_rep))
        isi = np.diff(np.concatenate([[t[0]], ev]))
        for k in range(n_rep):
            if actual == "dither":
                shift = mround(offset * 2 * fs * (rng.random(idx.size) - 0.5))
                r = idx + shift
            elif actual == "random_time":
                r = rng.permutation(n)[:idx.size] if idx.size <= n else rng.integers(0, n, idx.size)
            else:                                       # isi_shuffle
                times = t[0] + np.cumsum(rng.permutation(isi))
                r = mround((times - t[0]) * fs)
            r = np.atleast_1d(r)
            r = r[(r >= 0) & (r < n)]
            reps[:, k] = event_average(signal, r, lag)[0]
        with np.errstate(invalid="ignore"):
            rand_mean = np.nanmean(reps, axis=1)
            rand_std = np.nanstd(reps, axis=1, ddof=1)
    return dict(t=lags_t, y=y, max_lag=float(max_lag), method=actual, n_rep=n_rep,
                offset=float(offset), zscore=bool(zscore), n_std=float(n_std),
                random_mean=rand_mean, random_std=rand_std, event_num=int(idx.size),
                sample_rate=float(fs), sample_count=count, removed=removed)


def display(result: dict):
    """What plot_eta draws: (y, mean, std, z-scored) — pointwise z-score when
    requested and there is a control."""
    y, m, s = result["y"], result["random_mean"], result["random_std"]
    z = result["zscore"] and result["method"] != "none"
    if z:
        safe = np.where(s == 0, 1.0, s)
        return (y - m) / safe, np.zeros_like(y), np.ones_like(y), True
    return y, m, s, False


def label(result: dict) -> str:
    s = (f"{result['bodypart_name']}, {result['event_name']} on {result['trace_name']}, "
         f"{result['ephys_chan_name']}")
    if result["zscore"] and result["method"] != "none":
        s += ", z-score"
    return s


def band_label(method: str, n_std: float) -> str:
    return f"Approx. {n_std:g} SEM band" if method == "global" else f"{n_std:g} SD null band"
