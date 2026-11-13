"""Ephys pre-processing: filter, rectify, smooth, down-sample (port of
+Ephys/ephys_prep.m). Parameters are a dict with optional keys FilterType,
HighPassFreq, LowPassFreq, FiltFilt, Rectify, SmoothWindow, DownSampleRate."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from ..mathutil import fastsmooth, mround


class PrepError(ValueError):
    pass


def make_filter(p: dict, fs: float):
    """4th-order Butterworth (second-order sections), None for no filter."""
    has_high, has_low = "HighPassFreq" in p, "LowPassFreq" in p
    if "FilterType" in p:
        kind = p["FilterType"].lower()
    elif has_high and has_low:
        kind = "bandpass"
    elif has_high:
        kind = "highpass"
    elif has_low:
        kind = "lowpass"
    else:
        return None
    if kind in ("highpass", "lowpass"):
        f = p["HighPassFreq"] if kind == "highpass" else p["LowPassFreq"]
        return _sos_lp_hp(kind, f, fs)
    if kind in ("bandpass", "bandstop"):
        band = sorted([p["HighPassFreq"], p["LowPassFreq"]])
        if band[0] == band[1]:
            raise PrepError("The two band frequencies must differ.")
        return _sos_band(kind, band, fs)
    raise PrepError(f"Unknown FilterType '{p['FilterType']}'.")


# The sections are laid out as MATLAB's designfilt lays them out. The cascade
# is the same filter either way, but filtfilt pads every section separately,
# so the layout changes the first and last samples of a zero-phase result.
def _sos_lp_hp(kind, f, fs):
    """4th order: pole pairs farthest from the origin first, each section
    with unit gain in the pass band; numerators (1 +-2 1)."""
    _, poles, _ = butter(4, f, kind, fs=fs, output="zpk")
    up = sorted([q for q in poles if q.imag > 0], key=lambda q: -abs(q))
    num = np.array([1.0, 2.0, 1.0]) if kind == "lowpass" else np.array([1.0, -2.0, 1.0])
    z_pass = 1.0 if kind == "lowpass" else -1.0
    sos = []
    for q in up:
        den = np.real(np.poly([q, np.conj(q)]))
        g = np.polyval(den, z_pass) / np.polyval(num, z_pass)
        sos.append(np.concatenate([g * num, den]))
    return np.array(sos)


def _sos_band(kind, band, fs):
    """Band pass / stop of order 4: the 4th-order denominator split by its
    roots in root order, the gain shared equally by the two sections."""
    zeros, poles, k = butter(2, band, kind, fs=fs, output="zpk")
    r = np.roots(np.real(np.poly(poles)))
    if kind == "bandpass":
        num = np.array([1.0, 0.0, -1.0])
    else:
        w0 = abs(np.angle(zeros[0]))
        num = np.array([1.0, -2 * np.cos(w0), 1.0])
    g = np.sqrt(abs(k))
    return np.array([np.concatenate([g * num, np.real(np.poly(r[i:i + 2]))]) for i in (0, 2)])


def filtfilt_matlab(sos, x):
    """Zero-phase filtering as MATLAB's filtfilt does it for second-order
    sections: each section in turn is filtered forward and backward, after
    an odd reflection of 3 x the filter order samples at each end, starting
    from the section's steady state for the first value."""
    from scipy.signal import lfilter, lfilter_zi
    nfact = 3 * 2 * len(sos)
    if x.size <= nfact:
        raise PrepError("The data are too short to filter.")
    for s in sos:
        b, a = s[:3], s[3:]
        zi = lfilter_zi(b, a)
        y = np.concatenate([2 * x[0] - x[nfact:0:-1], x, 2 * x[-1] - x[-2:-nfact - 2:-1]])
        y, _ = lfilter(b, a, y, zi=zi * y[0])
        y = y[::-1]
        y, _ = lfilter(b, a, y, zi=zi * y[0])
        x = y[::-1][nfact:-nfact]
    return x


def downsample_grid(t, rate):
    k0 = max(0, int(np.ceil(t[0] * rate - 1e-9)))
    k1 = int(np.floor(t[-1] * rate + 1e-9))
    return np.arange(k0, k1 + 1) / rate


def ephys_prep(x, t, p: dict, fs: float | None = None):
    """Process one channel (1-D x on times t). Returns (new_x, new_t)."""
    x = np.asarray(x, float)
    t = np.asarray(t, float)
    if fs is None:
        fs = 1 / np.mean(np.diff(t))
    sos = make_filter(p, fs)
    if sos is not None:
        x = filtfilt_matlab(sos, x) if p.get("FiltFilt") else sosfilt(sos, x)
    if p.get("Rectify"):
        x = np.abs(x)
    width = None
    if "SmoothWindow" in p:
        width = int(p["SmoothWindow"])
        if width < 1:
            raise PrepError("SmoothWindow must be a positive integer.")
    elif "DownSampleRate" in p:
        if not 0 < p["DownSampleRate"] <= fs:
            raise PrepError("DownSampleRate must be positive and at most the sample rate.")
        width = max(1, mround(2.5 * fs / p["DownSampleRate"]))
    if width is not None and width > 1:
        x = fastsmooth(x, width, ends=1)
    if "DownSampleRate" in p:
        rate = p["DownSampleRate"]
        if not 0 < rate <= fs:
            raise PrepError("DownSampleRate must be positive and at most the sample rate.")
        new_t = downsample_grid(t, rate)
        new_x = np.interp(new_t, t, x)
        for g in np.flatnonzero(np.diff(t) > 1.5 / fs):   # no data inside timestamp gaps
            new_x[(new_t > t[g]) & (new_t < t[g + 1])] = np.nan
        return new_x, new_t
    keep = t >= 0
    return x[keep], t[keep]
