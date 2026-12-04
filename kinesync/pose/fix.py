"""Pose Fix: correct pose-tracking errors by progressive interpolation from seeds.

The trace of one body part is cut into segments at jumps (frame-to-frame
displacement above a threshold, or a missing frame). Long segments are
trusted as seeds; propagation then judges the others outward from the seeds.
The fixed trace is a pchip interpolation through the good frames.

All frame numbers are 0-based. Segment m covers frames start[m]..stop[m]
(inclusive); jump k lies between segment k and k+1, after frame stop[k].

Segment flags
     2  seed (long enough, or confirmed by the user)
     1  good, recovered by propagation
     0  not judged yet
    -1  bad (jumped away from a good neighbour)
    -2  questionable (checked, did not match)
    -3  rejected by the user (locked bad)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import PchipInterpolator

SEED, GOOD, UNFLAG, BAD, QUEST, REJECT = 2, 1, 0, -1, -2, -3

# tunable constants
CHECK_FRAMES = 3     # edge frames compared with the interpolation (median)
CANCEL_TOL = 0.3     # hidden jump: |jump + hidden step| < CANCEL_TOL*|jump|
HIDDEN_LAGS = 3      # a hidden jump may be spread over up to this many frames
MERGE_RATIO = 1.5    # 'merge' only for jumps below MERGE_RATIO*jump_thresh
MERGE_FRAMES = 5     # frames of motion checked for continuing direction


# ==========================================================================
# segments
# ==========================================================================
@dataclass
class Segments:
    start: np.ndarray           # first frame of each segment
    stop: np.ndarray            # last frame
    flag: np.ndarray            # see module docstring
    is_new: np.ndarray          # edited: recheck around it
    round: np.ndarray           # propagation round the flag was set (0 seeds, NaN never)
    err: np.ndarray             # distance to the interpolation when last checked
    conflict: np.ndarray        # per jump: both neighbours good
    suggestion: list            # per jump: '', 'merge', 'split', 'review'
    suggest_at: np.ndarray      # per jump: frame t for toggle_jump (NaN if none)
    n_frames: int
    jump_thresh: float
    seed_width: float = np.nan

    @property
    def len(self) -> np.ndarray:
        return self.stop - self.start + 1

    @property
    def n(self) -> int:
        return self.start.size

    def copy(self) -> "Segments":
        return replace(self, start=self.start.copy(), stop=self.stop.copy(), flag=self.flag.copy(),
                       is_new=self.is_new.copy(), round=self.round.copy(), err=self.err.copy(),
                       conflict=self.conflict.copy(), suggestion=list(self.suggestion),
                       suggest_at=self.suggest_at.copy())

    def mask(self) -> np.ndarray:
        """Good frames (flag > 0), one value per frame."""
        return np.repeat(self.flag > 0, self.len)

    def frame_flags(self) -> np.ndarray:
        return np.repeat(self.flag, self.len)

    def segment_of(self, frame: int) -> int:
        return int(np.searchsorted(self.stop, frame))


def build_segments(x, y, jump_thresh, seed_width=np.nan, extra_breaks=None) -> Segments:
    """Cut the trace at jumps (displacement > jump_thresh, or missing)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    d = np.hypot(np.diff(x), np.diff(y))
    j = np.flatnonzero(~(d <= jump_thresh))          # > thr or NaN
    if extra_breaks is not None:
        j = np.union1d(j, np.asarray(extra_breaks, int))
    j = j[(j >= 0) & (j < n - 1)]
    start = np.concatenate([[0], j + 1]).astype(int)
    stop = np.concatenate([j, [n - 1]]).astype(int)
    m = start.size
    seg = Segments(start=start, stop=stop, flag=np.zeros(m, int), is_new=np.zeros(m, bool),
                   round=np.full(m, np.nan), err=np.full(m, np.nan),
                   conflict=np.zeros(m - 1, bool), suggestion=[""] * (m - 1),
                   suggest_at=np.full(m - 1, np.nan), n_frames=n,
                   jump_thresh=float(jump_thresh), seed_width=float(seed_width))
    if np.isfinite(seed_width):
        is_seed = seg.len >= seed_width
        seg.flag[is_seed] = SEED
        seg.round[is_seed] = 0
    return seg


def toggle_jump(seg: Segments, t: int) -> Segments:
    """Add or remove the jump between frame t and t+1 (0 <= t < n_frames-1).
    The changed segment(s) get flag 0 and is_new, so the next pose_fix
    re-judges them and rechecks the stretch between the nearest seeds."""
    if not (0 <= t < seg.n_frames - 1) or t != int(t):
        raise ValueError(f"t must be an integer in 0..{seg.n_frames - 2}")
    s = seg.copy()
    k = np.flatnonzero(s.stop == t)
    fields_seg = ("start", "stop", "flag", "is_new", "round", "err")
    if k.size and k[0] < s.n - 1:
        k = int(k[0])                          # remove jump k: merge k and k+1
        s.stop[k] = s.stop[k + 1]
        _reset(s, [k])
        for f in fields_seg:
            setattr(s, f, np.delete(getattr(s, f), k + 1))
        s.conflict = np.delete(s.conflict, k)
        s.suggest_at = np.delete(s.suggest_at, k)
        del s.suggestion[k]
    else:                                      # split the segment containing t
        k = s.segment_of(t)
        old_stop = s.stop[k]
        for f in fields_seg:
            v = getattr(s, f)
            setattr(s, f, np.insert(v, k + 1, v[k]))
        s.stop[k] = t
        s.start[k + 1] = t + 1
        s.stop[k + 1] = old_stop
        _reset(s, [k, k + 1])
        s.conflict = np.insert(s.conflict, k, False)
        s.suggest_at = np.insert(s.suggest_at, k, np.nan)
        s.suggestion.insert(k, "")
    return s


def _reset(s: Segments, ks):
    for k in ks:
        s.flag[k] = UNFLAG
        s.is_new[k] = True
        s.round[k] = np.nan
        s.err[k] = np.nan


# ==========================================================================
# automatic parameters
# ==========================================================================
def auto_jump_threshold(x, y, n_bins=150, smooth_sigma=2, valley_ratio=0.5,
                        min_error_frac=0.001, mad_k=4):
    """Displacement threshold (px) separating normal movement from tracking
    errors: the valley between the two modes of the histogram of
    log10(frame-to-frame displacement); median + mad_k robust SD when there is
    no clear valley. Returns (threshold, method used)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = np.hypot(np.diff(x), np.diff(y))
    ld = np.log10(d[np.isfinite(d) & (d > 0)])
    if ld.size < 50:
        raise ValueError(f"Need at least 50 valid displacements, got {ld.size}.")
    edges = np.linspace(ld.min(), ld.max(), n_bins + 1)
    counts, _ = np.histogram(ld, edges)
    centers = (edges[:-1] + edges[1:]) / 2
    cs = _gauss_smooth(counts.astype(float), smooth_sigma)

    med = np.median(ld)
    thr_mad = 10 ** (med + mad_k * 1.4826 * np.median(np.abs(ld - med)))

    thr = np.nan
    n = cs.size
    i_main = int(np.argmax(cs))
    best = np.inf
    total = cs.sum()
    for j in range(i_main + 2, n):
        is_peak = cs[j] > cs[j - 1] and (j == n - 1 or cs[j] >= cs[j + 1])
        if not is_peak:
            continue
        iv = int(np.argmin(cs[i_main:j + 1]))
        ratio = cs[i_main + iv] / cs[j]
        mass_right = cs[i_main + iv:].sum() / total
        if ratio < valley_ratio and mass_right >= min_error_frac and \
                mass_right * ld.size >= 5 and ratio < best:
            best = ratio
            thr = 10 ** centers[i_main + iv]
    if np.isnan(thr):
        return float(thr_mad), "mad"
    return float(thr), "valley"


def _gauss_smooth(v, sigma):
    if sigma <= 0:
        return v
    h = int(np.ceil(3 * sigma))
    g = np.exp(-np.arange(-h, h + 1) ** 2 / (2 * sigma ** 2))
    return np.convolve(v, g / g.sum(), mode="same")


def auto_seed_width(x, y, jump_thresh, cancel_tol=0.3, max_jumps=6, home_ratio=2,
                    quantile=0.99, margin=1.5, min_width=2) -> int:
    """Segment length above which segments are very unlikely to be errors:
    margin x the `quantile` of the lengths of out-and-back excursions (a jump
    away, cancelled within max_jumps jumps, shorter than home_ratio x the
    longer flanking segment)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    dx, dy = np.diff(x), np.diff(y)
    d = np.hypot(dx, dy)
    J = np.flatnonzero(~(d <= jump_thresh))
    K = J.size
    V = np.column_stack([dx[J], dy[J]])
    S = np.concatenate([[0], J + 1])
    E = np.concatenate([J, [n - 1]])
    L = E - S + 1
    is_err = np.zeros(L.size, bool)
    i = 0
    while i < K:
        ni = np.hypot(*V[i])
        C = V[i].copy()
        closed = False
        for j in range(i + 1, min(K, i + max_jumps)):
            C = C + V[j]
            if np.hypot(*C) < cancel_tol * ni:              # label came back
                if J[j] - J[i] <= home_ratio * max(L[i], L[j + 1]):
                    is_err[i + 1:j + 1] = True
                    i = j + 1
                    closed = True
                break                                       # first return only
        if not closed:
            i += 1
    err_len = np.sort(L[is_err])
    if err_len.size == 0:
        warnings.warn("No out-and-back excursions found; returning the minimum width.")
        return int(min_width)
    k = min(err_len.size, max(1, int(np.ceil(quantile * err_len.size))))
    return int(max(min_width, np.ceil(margin * err_len[k - 1])))


# ==========================================================================
# pose_fix
# ==========================================================================
def pose_fix(x, y, jump_thresh=None, seed_width=None, seg: Segments | None = None):
    """Returns (x_fix, y_fix, mask, seg).

    Without seg: segments are built and fully propagated (missing parameters
    are estimated). With seg: segments with is_new were edited by the user;
    a positive flag makes a seed, a negative one locks it bad, flag 0 (new
    geometry after a split/merge) is re-judged. Only the stretch between the
    nearest original seeds on either side is rechecked.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.size != y.size:
        raise ValueError("x and y must have the same length.")
    if seg is None:
        if jump_thresh is None:
            jump_thresh, _ = auto_jump_threshold(x, y)
        if seed_width is None:
            seed_width = auto_seed_width(x, y, jump_thresh)
        seg = build_segments(x, y, jump_thresh, seed_width)
        seg = _propagate(seg, x, y, 0, seg.n - 1)
    else:
        seg = seg.copy()
        if seg.n_frames != x.size:
            raise ValueError("The segments do not match the trace length.")
        if jump_thresh is not None:
            seg.jump_thresh = float(jump_thresh)
        if seed_width is not None:
            seg.seed_width = float(seed_width)
        M = seg.n
        region = np.zeros(M, bool)
        new_idx = np.flatnonzero(seg.is_new)
        if new_idx.size:
            if np.any(seg.flag[new_idx] == UNFLAG) and np.isnan(seg.seed_width):
                seg.seed_width = auto_seed_width(x, y, seg.jump_thresh)
            orig_seed = (seg.flag == SEED) & ~seg.is_new
            for k in new_idx:
                left = np.flatnonzero(orig_seed[:k])
                right = np.flatnonzero(orig_seed[k + 1:])
                lo = left[-1] + 1 if left.size else 0
                hi = k + right[0] if right.size else M - 1
                region[lo:hi + 1] = True
            lens = seg.len
            for k in new_idx:
                if seg.flag[k] > 0:
                    seg.flag[k] = SEED
                elif seg.flag[k] < 0:
                    seg.flag[k] = REJECT
                elif lens[k] >= seg.seed_width:
                    seg.flag[k] = SEED
                seg.round[k] = 0 if seg.flag[k] != UNFLAG else np.nan
                seg.err[k] = np.nan
            rs = region & ~seg.is_new & (seg.flag != REJECT)
            seg.flag[rs] = UNFLAG
            seg.round[rs] = np.nan
            seg.err[rs] = np.nan
            seg.is_new[:] = False
            dr = np.diff(np.concatenate([[0], region.astype(int), [0]]))
            for a, b in zip(np.flatnonzero(dr == 1), np.flatnonzero(dr == -1) - 1):
                seg = _propagate(seg, x, y, a, b)
        if np.any(~region & (seg.flag == UNFLAG)):
            seg = _propagate(seg, x, y, 0, M - 1)

    seg = _find_conflicts(seg, x, y)
    mask = seg.mask()
    if not np.any(mask & np.isfinite(x) & np.isfinite(y)):
        warnings.warn("No good frames; returning the raw trace.")
    x_fix, y_fix, _, _ = apply_point_edits(x, y, mask)
    return x_fix, y_fix, mask, seg


def _neighbours(F):
    f = F.astype(float)
    return np.concatenate([[np.nan], f[:-1]]), np.concatenate([f[1:], [np.nan]])


def _propagate(seg: Segments, x, y, a, b) -> Segments:
    """Progressive propagation, changing only undecided segments a..b."""
    F, rnd, er = seg.flag.copy(), seg.round.copy(), seg.err.copy()
    S, E, L = seg.start, seg.stop, seg.len
    M = F.size
    thr = seg.jump_thresh
    K = CHECK_FRAMES
    in_r = np.zeros(M, bool)
    in_r[a:b + 1] = True
    fa = S[a - 1] if a > 0 else 0
    fb = E[b + 1] if b < M - 1 else x.size - 1
    fr = np.arange(fa, fb + 1)
    xr = yr = np.full(fr.size, np.nan)

    r = 0
    growing = recheck_q = True
    while r <= M + 1:
        r += 1
        lf, rf = _neighbours(F)
        if growing:
            sel = in_r & ((F == UNFLAG) | (F == QUEST)) & ((lf > 0) | (rf > 0))
            F[sel] = BAD
            rnd[sel] = r
            er[sel] = np.nan
            lf, rf = _neighbours(F)
        und = (F == UNFLAG) | (recheck_q & (F == QUEST))
        cand = np.flatnonzero(in_r & und & ((lf < 0) | (rf < 0)))
        if cand.size == 0:
            break
        if growing:
            g = np.repeat(F > 0, L)[fr] & np.isfinite(x[fr]) & np.isfinite(y[fr])
            xr, yr = _interp_hold(fr, x, y, g)

        e = np.full(cand.size, np.nan)
        for i, k in enumerate(cand):
            ev = []
            if lf[k] < 0:
                idx = np.arange(S[k], min(E[k], S[k] + K - 1) + 1)
                ev.append(np.median(np.hypot(x[idx] - xr[idx - fa], y[idx] - yr[idx - fa])))
            if rf[k] < 0:
                idx = np.arange(max(S[k], E[k] - K + 1), E[k] + 1)
                ev.append(np.median(np.hypot(x[idx] - xr[idx - fa], y[idx] - yr[idx - fa])))
            e[i] = np.nan if np.any(np.isnan(ev)) else max(ev)

        passed = e < thr
        acc = np.zeros(M, bool)
        for i in np.argsort(e, kind="stable"):          # closest matches first
            if not passed[i]:
                continue
            k = cand[i]
            if (k > 0 and acc[k - 1]) or (k < M - 1 and acc[k + 1]):
                continue                                # never two neighbours at once
            acc[k] = True
        new_f = np.where(acc[cand], GOOD, QUEST)
        chg = F[cand] != new_f
        F[cand] = new_f
        rnd[cand[chg]] = r
        er[cand] = e
        growing = bool(acc.any())
        recheck_q = growing
        if not growing and not chg.any():
            break
    seg.flag, seg.round, seg.err = F, rnd, er
    return seg


def _interp_hold(fr, x, y, g):
    """pchip through frames fr[g]; the nearest anchor value is held outside them."""
    xr = np.full(fr.size, np.nan)
    yr = np.full(fr.size, np.nan)
    gi = fr[g]
    if gi.size == 0:
        return xr, yr
    if gi.size == 1:
        xr[:] = x[gi[0]]
        yr[:] = y[gi[0]]
        return xr, yr
    inside = (fr >= gi[0]) & (fr <= gi[-1])
    xr[inside] = PchipInterpolator(gi, x[gi])(fr[inside])
    yr[inside] = PchipInterpolator(gi, y[gi])(fr[inside])
    lo, hi = fr < gi[0], fr > gi[-1]
    xr[lo], yr[lo] = x[gi[0]], y[gi[0]]
    xr[hi], yr[hi] = x[gi[-1]], y[gi[-1]]
    return xr, yr


# ---- conflicts and suggestions -----------------------------------------------
def _find_conflicts(seg: Segments, x, y) -> Segments:
    good = seg.flag > 0
    seg.conflict = good[:-1] & good[1:]
    seg.suggestion = [""] * (seg.n - 1)
    seg.suggest_at = np.full(seg.n - 1, np.nan)
    for k in np.flatnonzero(seg.conflict):
        seg.suggestion[k], seg.suggest_at[k] = _suggest(seg, k, x, y)
    return seg


def _suggest(seg, k, x, y):
    thr = seg.jump_thresh
    a, b = seg.stop[k], seg.start[k + 1]
    v = np.array([x[b] - x[a], y[b] - y[a]])
    nv = np.hypot(*v)
    best, best_at = np.inf, np.nan
    for f0, f1 in ((seg.start[k], a), (b, seg.stop[k + 1])):
        for q in range(1, HIDDEN_LAGS + 1):
            t = np.arange(f0, f1 - q + 1)
            if t.size == 0:
                continue
            c = np.hypot(v[0] + x[t + q] - x[t], v[1] + y[t + q] - y[t]) / nv
            stay = (np.hypot(x[t] - x[b], y[t] - y[b]) < thr) & \
                   (np.hypot(x[t + q] - x[a], y[t + q] - y[a]) < thr)
            c[~stay] = np.inf
            i = int(np.argmin(c))
            if c[i] < best:
                best = c[i]
                t0 = t[i]
                st = np.hypot(np.diff(x[t0:t0 + q + 1]), np.diff(y[t0:t0 + q + 1]))
                best_at = t0 + int(np.argmax(st))
    if best < CANCEL_TOL:
        return "split", best_at
    if nv < MERGE_RATIO * thr:
        cont = False
        mb = min(MERGE_FRAMES, seg.stop[k + 1] - b)
        if mb > 0:
            cont = cont or _same_direction(v, [x[b + mb] - x[b], y[b + mb] - y[b]])
        ma = min(MERGE_FRAMES, a - seg.start[k])
        if ma > 0:
            cont = cont or _same_direction(v, [x[a] - x[a - ma], y[a] - y[a - ma]])
        if cont:
            return "merge", a
    return "review", np.nan


def _same_direction(v, D):
    nv, nd = np.hypot(*v), np.hypot(*D)
    return bool(nd >= 0.25 * nv and np.dot(v, D) / (nv * nd) > 0.5)


# ==========================================================================
# likelihood and user point edits
# ==========================================================================
P_USER_GOOD, P_SEED, P_GOOD, P_UNSURE, P_BAD, P_USER_BAD = 1.0, 0.95, 0.9, 0.5, 0.1, 0.0


def seg_likelihood(seg: Segments) -> np.ndarray:
    """Per-frame likelihood from the segment flags (saved with a fixed trace)."""
    f = seg.flag
    is_seed = f == SEED
    user_good = is_seed & ~(seg.len >= seg.seed_width)     # NaN width: all user
    pk = np.full(f.size, P_UNSURE)
    pk[is_seed] = P_SEED
    pk[user_good] = P_USER_GOOD
    pk[f == GOOD] = P_GOOD
    pk[f == BAD] = P_BAD
    pk[f == REJECT] = P_USER_BAD
    return np.repeat(pk, seg.len)


@dataclass
class PointEdit:
    """Points the user added or removed in the video, per frame."""
    add_x: np.ndarray
    add_y: np.ndarray
    removed: np.ndarray = field(default=None)

    @classmethod
    def empty(cls, n: int) -> "PointEdit":
        return cls(np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool))

    def add(self, frame: int, xy):
        if not (0 <= frame < self.removed.size):
            raise ValueError("frame out of range")
        if not np.all(np.isfinite(xy)):
            raise ValueError("A point needs finite x and y.")
        self.add_x[frame], self.add_y[frame] = xy
        self.removed[frame] = False

    def remove(self, frame: int):
        if not (0 <= frame < self.removed.size):
            raise ValueError("frame out of range")
        self.add_x[frame] = self.add_y[frame] = np.nan
        self.removed[frame] = True


def apply_point_edits(x, y, mask, seg: Segments | None = None, edit: PointEdit | None = None,
                      fill_gaps: bool = False, max_gap: int | None = None):
    """Fixed trace from good frames and point edits: (x_fix, y_fix, p, present).

    A frame is missing if it has no point (raw NaN and none added) or the
    user removed it; missing frames stay NaN and are never interpolated.
    Each run of present frames is interpolated on its own (pchip) through its
    anchors: good frames and added points. A run with no anchor keeps its raw
    values. p: seg_likelihood, 1 at added points, NaN at missing frames.

    fill_gaps: the whole trace is one run, so missing frames are filled by
    the interpolation too (likelihood 0: no data there). Without any anchor
    the trace is left as it is. max_gap (None: all): with fill_gaps, only gaps
    of at most max_gap missing frames are filled; longer gaps stay NaN and
    split the trace into runs.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    mask = np.asarray(mask, bool)
    if edit is None:
        edit = PointEdit.empty(n)
    added = np.isfinite(edit.add_x) & np.isfinite(edit.add_y)
    xe, ye = x.copy(), y.copy()
    xe[added], ye[added] = edit.add_x[added], edit.add_y[added]
    present = np.isfinite(xe) & np.isfinite(ye) & ~edit.removed
    anchor = present & (mask | added)

    x_fix = np.full(n, np.nan)
    y_fix = np.full(n, np.nan)
    if fill_gaps:
        runs = np.ones(n, bool)                  # one run: gaps are filled
        xe[~present] = ye[~present] = np.nan     # removed points are not kept
        if max_gap is not None:                  # but not the gaps wider than max_gap
            d = np.diff(np.concatenate([[0], (~present).astype(int), [0]]))
            for gs, ge in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if ge - gs > max_gap:
                    runs[gs:ge] = False
    else:
        runs = present
    d = np.diff(np.concatenate([[0], runs.astype(int), [0]]))
    for rs, re in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
        fr = np.arange(rs, re + 1)
        g = anchor[fr]
        if g.any():
            x_fix[fr], y_fix[fr] = _interp_hold(fr, xe, ye, g)
        else:
            x_fix[fr], y_fix[fr] = xe[fr], ye[fr]
    p = np.full(n, np.nan) if seg is None else seg_likelihood(seg)
    p[added] = 1.0
    p[~present] = np.nan
    p[~present & np.isfinite(x_fix)] = 0.0       # filled gap: no data there
    return x_fix, y_fix, p, present
