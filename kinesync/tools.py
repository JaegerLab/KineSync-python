"""Command-line helpers (ports of tools/bpod_camera_ttl.m and rotary_speed.m).

Example: put Bpod wheel times on the ephys clock with camera pulses known on
both clocks:

    from scipy.io import loadmat
    from kinesync.tools import load_bpod, bpod_camera_ttl
    from kinesync.timing import convert_time
    sd = load_bpod('session.mat')
    ttl_bpod, info = bpod_camera_ttl(sd)
    wheel_t, _ = convert_time(sd.WheelData.Times, ttl_bpod, ttl_ephys)
"""
from __future__ import annotations

import numpy as np


def load_bpod(filename: str):
    """SessionData of a Bpod .mat file, as nested objects (attribute access)."""
    from scipy.io import loadmat
    return loadmat(filename, squeeze_me=True, struct_as_record=False)["SessionData"]


def _field(obj, name):
    return getattr(obj, name) if hasattr(obj, name) else None


def bpod_camera_ttl(session_data, timer_id: int = 1, stop_state: str = "TimerEnd", period: float | None = None):
    """Camera trigger times rebuilt from a Bpod session (looping global timer).

    Pulse k of a trial rises at TrialStartTimestamp + GlobalTimerN_Start(1) +
    k * TTLPeriod until the timer is cancelled (entry of stop_state) or the
    trial ends. If the timer's events were on, the logged start times are used.
    Returns (ttl times on the Bpod session clock, per-trial list of dicts with
    trial, start, stop, period, n_pulses, source)."""
    start_event = f"GlobalTimer{timer_id}_Start"
    n_trials = int(session_data.nTrials)
    trials = np.atleast_1d(session_data.RawEvents.Trial)
    starts_ts = np.atleast_1d(session_data.TrialStartTimestamp)
    ends_ts = np.atleast_1d(session_data.TrialEndTimestamp)
    settings = np.atleast_1d(_field(session_data, "TrialSettings")) if _field(session_data, "TrialSettings") is not None else None
    ttl, info = [], []
    for i in range(n_trials):
        tr, t0 = trials[i], float(starts_ts[i])
        row = dict(trial=i + 1, start=np.nan, stop=np.nan, period=np.nan, n_pulses=0, source="none")
        events = tr.Events
        if not hasattr(events, start_event):
            info.append(row)
            continue
        starts = np.atleast_1d(np.asarray(getattr(events, start_event), float))
        stop_rel = float(ends_ts[i]) - t0
        states = tr.States
        if hasattr(states, stop_state):
            first = np.atleast_1d(np.asarray(getattr(states, stop_state), float)).ravel()[0]
            if not np.isnan(first):
                stop_rel = first
        if starts.size > 1:
            onsets = starts[starts < stop_rel]
            row["source"] = "logged"
            if onsets.size > 1:
                row["period"] = float(np.median(np.diff(onsets)))
        else:
            p = period
            if p is None:
                gui = _field(settings[i], "GUI") if settings is not None and i < settings.size else None
                if gui is None or not hasattr(gui, "TTLPeriod"):
                    raise ValueError(f"Trial {i + 1} has no TrialSettings.GUI.TTLPeriod; pass period=.")
                p = float(gui.TTLPeriod)
            row["period"] = p
            n = max(0, int(np.ceil((stop_rel - starts[0]) / p - 1e-9)))
            onsets = starts[0] + np.arange(n) * p
            row["source"] = "rebuilt"
        ttl.append(t0 + onsets)
        row.update(start=t0 + starts[0], stop=t0 + stop_rel, n_pulses=int(onsets.size))
        info.append(row)
    return (np.concatenate(ttl) if ttl else np.zeros(0)), info


def rotary_speed(positions, times, fs: float):
    """Rotary encoder positions (range (-512, 512]) at event times to a
    uniformly sampled angular speed (degree/s). Returns (speed, t)."""
    pos = np.asarray(positions, float).ravel()
    time = np.asarray(times, float).ravel()
    if pos.size != time.size:
        raise ValueError("positions and times must have the same length.")
    if pos.size < 2:
        raise ValueError("At least two encoder samples are required.")
    still = np.flatnonzero((np.diff(time) == 0) & (np.diff(pos) == 0)) + 1
    pos, time = np.delete(pos, still), np.delete(time, still)
    if np.any(np.diff(time) <= 0):
        raise ValueError("times must be strictly increasing.")
    rng, half = 1024, 512
    dp = np.mod(np.diff(pos) + half, rng) - half
    unwrapped = np.concatenate([[pos[0]], pos[0] + np.cumsum(dp)])
    dt = 1 / fs
    t = np.arange(time[0], time[-1] + dt / 2, dt)
    t = t[t <= time[-1] + 1e-12]
    p = np.interp(t, time, unwrapped)
    return np.gradient(p, dt) * 360 / rng, t
