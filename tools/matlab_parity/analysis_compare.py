import os
import sys
import warnings

import numpy as np

warnings.simplefilter("ignore")
from kinesync.behav.eta import eta
from kinesync.behav.events import auto_rest_threshold, detect_events, smooth_speed
from kinesync.ephys.prep import ephys_prep
from kinesync.pose.data import read_csv

sp = sys.argv[1]
P = read_csv(r"E:\Matlab\Data_viewer\sample_data\20251003_open_field\Basler_acA1920-155umMED__40118562__20251003_121343519DLC_resnet50_OpenfieldFeb01shuffle1_1130000.csv")
fps, res = 150, 30
lines = {l.split()[0]: l.split()[1] for l in open(f"{sp}/b_scalars.txt")}


def ld(name):
    p = f"{sp}/{name}"
    return np.loadtxt(p, delimiter=",", ndmin=1) if os.path.getsize(p) else np.zeros(0)


ok_all = True
for part in ["nosetip", "L_forepaw"]:
    x, y = P.xy(part)
    s = smooth_speed(x, y, 3) * fps / res
    same_speed = np.allclose(s, ld(f"b_speed_{part}.csv"), equal_nan=True, rtol=1e-9, atol=1e-9)
    nz, status = auto_rest_threshold(s, fps)
    nz_m = float(lines[part])
    same_nz = (np.isnan(nz) and np.isnan(nz_m)) or abs(nz - nz_m) < 1e-8 * abs(nz_m)
    mask = np.ones(x.size, bool)
    mask[20000:25000] = False
    res_ev = []
    for tr in ("x", "speed"):
        v = x / res if tr == "x" else s
        e = detect_events(v, mask, np.nanmean(v), round(0.2 * fps), nz)
        for k in ("rising", "falling", "onset", "offset", "peak", "valley", "masked"):
            m = ld(f"b_{part}_{tr}_{k}.csv").astype(int)
            same = np.array_equal(e[k], m)
            res_ev.append(f"{tr}.{k}:{'ok' if same else f'DIFF {e[k].size} vs {m.size}'}")
            ok_all &= same
    ok_all &= same_speed and same_nz
    print(part, "speed", same_speed, f"nearZero {nz}/{nz_m}", " ".join(res_ev))

sig = ld("e_sig.csv")
t = np.arange(sig.size) / 20000
Ps = [dict(FilterType="highpass", HighPassFreq=500, FiltFilt=False, Rectify=True, DownSampleRate=200),
      dict(FilterType="bandpass", HighPassFreq=300, LowPassFreq=3000, FiltFilt=True, Rectify=True, SmoothWindow=250),
      dict(FilterType="lowpass", LowPassFreq=100, FiltFilt=False, Rectify=False, SmoothWindow=40, DownSampleRate=1000)]
for k, p in enumerate(Ps, 1):
    nx, nt = ephys_prep(sig, t, p, 20000)
    M = ld(f"e_prep{k}.csv").reshape(-1, 2)
    same_t = np.allclose(nt, M[:, 0])
    err = np.nanmax(np.abs(nx - M[:, 1])) / np.nanmax(np.abs(M[:, 1]))
    print(f"prep{k}: t {same_t}, max rel diff {err:.2e}")
    ok_all &= same_t and err < 1e-6
nx, nt = ephys_prep(sig, t, Ps[0], 20000)
ev = ld("e_events.csv")
for m in ("none", "global"):
    r = eta(nx, nt, ev, 0.5, m)
    M = ld(f"e_eta_{m}.csv").reshape(-1, 5)
    cols = [r["t"], r["y"], r["random_mean"], r["random_std"], r["sample_count"]]
    errs = [np.nanmax(np.abs(c - M[:, i])) for i, c in enumerate(cols)]
    print(f"eta {m}: max abs diff t/y/mean/std/count", " ".join(f"{e:.2e}" for e in errs))
    ok_all &= max(errs) < 1e-6
print("ALL SAME" if ok_all else "DIFFERENCES FOUND")
