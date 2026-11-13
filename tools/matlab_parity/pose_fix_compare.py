"""Compare the Python Pose Fix with MATLAB reference results (ml_*.csv/txt)."""
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
from kinesync.pose.data import read_csv
from kinesync.pose.fix import REJECT, SEED, auto_jump_threshold, auto_seed_width, pose_fix, seg_likelihood

sp = sys.argv[1]
P = read_csv(r"E:\Matlab\Data_viewer\sample_data\20251003_open_field\Basler_acA1920-155umMED__40118562__20251003_121343519DLC_resnet50_OpenfieldFeb01shuffle1_1130000.csv")


def same(a, b):
    return np.allclose(a, b, equal_nan=True, atol=1e-6)


for part in ["L_forepaw", "nosetip", "tail_end"]:
    thr_m, w_m, nseg_m, ncon_m, el = open(f"{sp}/ml_{part}.txt").read().split()
    M = np.loadtxt(f"{sp}/ml_{part}.csv", delimiter=",")
    x, y = P.xy(part)
    thr, _ = auto_jump_threshold(x, y)
    w = auto_seed_width(x, y, thr)
    t0 = time.time()
    xf, yf, mask, seg = pose_fix(x, y, thr, w)
    el_py = time.time() - t0
    lik = seg_likelihood(seg)
    s = seg.copy()
    k = s.segment_of(5000)
    s.flag[k] = REJECT if s.flag[k] > 0 else SEED
    s.is_new[k] = True
    xf2, _, mask2, _ = pose_fix(x, y, seg=s)
    print(part, f"thr {thr:.6f}/{float(thr_m):.6f}", f"w {w}/{w_m}", f"segs {seg.n}/{nseg_m}",
          f"conflicts {int(seg.conflict.sum())}/{ncon_m}",
          "mask", np.array_equal(mask, M[:, 2] > 0), "xfix", same(xf, M[:, 0]), "yfix", same(yf, M[:, 1]),
          "lik", same(lik, M[:, 3]), "| edited: mask", np.array_equal(mask2, M[:, 5] > 0),
          "xfix", same(xf2, M[:, 4]), f"| {el_py:.2f}s (matlab {el}s)")
    if not same(xf, M[:, 0]):
        d = np.abs(xf - M[:, 0])
        i = np.nanargmax(d)
        print("   max diff", d[i], "at", i, "mask diff frames", np.flatnonzero(mask != (M[:, 2] > 0))[:10])
