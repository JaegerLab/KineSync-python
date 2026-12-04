"""Pose data: body-part trajectories (x, y, likelihood per frame), file
reading (DeepLabCut csv/h5, markerpos .mat, SLEAP csv) and saving."""
from __future__ import annotations

import csv
import os
import re

import numpy as np

from .fix import PointEdit, Segments, apply_point_edits


class PoseReadError(Exception):
    """A problem to show to the user."""


class PoseData:
    """parts: body part -> (n_frames, 3) array of x, y, likelihood (pixels;
    y runs downwards as in the image). frame_index: the original 0-based frame
    number of each row (written back on save)."""

    def __init__(self, parts: dict[str, np.ndarray], filename: str = "", scorer: str = "KineSync",
                 frame_index: np.ndarray | None = None):
        self.parts = {k: np.asarray(v, float) for k, v in parts.items()}
        n = self.n_frames
        self.filename = filename          # last opened/saved file, shown in the title
        self.source_file = filename       # Save may not overwrite it
        self.scorer = scorer
        self.frame_index = np.arange(n) if frame_index is None else np.asarray(frame_index, int)
        self.selected = next(iter(self.parts), "")
        # Pose Fix preview of one body part
        self.seg: Segments | None = None
        self.seg_bodypart = ""
        self.point_edit: PointEdit | None = None
        self.temp: np.ndarray | None = None          # (n, 3) previewed x, y, likelihood
        self.preview_params = (np.nan, np.nan)
        self.show_labels = True
        self.show_attn = True
        self.fill_gaps = False                       # Pose Fix "Fill gaps"
        self.max_gap: int | None = None              # Pose Fix "Up to" max gap; None: all gaps

    @property
    def n_frames(self) -> int:
        return next(iter(self.parts.values())).shape[0] if self.parts else 0

    @property
    def bodyparts(self) -> list[str]:
        return list(self.parts)

    def xy(self, part: str):
        a = self.parts[part]
        return a[:, 0], a[:, 1]

    # ---- Pose Fix preview ------------------------------------------------------
    def has_preview(self, part: str | None = None) -> bool:
        part = self.selected if part is None else part
        return (self.seg is not None and self.temp is not None and self.seg_bodypart == part
                and self.seg.n_frames == self.n_frames)

    def refresh_preview(self):
        """Rebuild the previewed trace from the segments and point edits
        (filling the missing frames if fill_gaps, up to max_gap frames wide)."""
        x, y = self.xy(self.seg_bodypart)
        if self.point_edit is None:
            self.point_edit = PointEdit.empty(self.n_frames)
        tx, ty, p, _ = apply_point_edits(x, y, self.seg.mask(), self.seg, self.point_edit,
                                         self.fill_gaps, self.max_gap)
        self.temp = np.column_stack([tx, ty, p])

    def clear_preview(self):
        self.seg = None
        self.seg_bodypart = ""
        self.point_edit = None
        self.temp = None

    def commit_preview(self, name: str):
        """The preview becomes body part `name` (replacing one of that name)."""
        self.parts[name] = self.temp.copy()
        self.clear_preview()
        self.selected = name

    def delete(self, part: str):
        if self.seg_bodypart == part:
            self.clear_preview()
        names = self.bodyparts
        i = names.index(part)
        del self.parts[part]
        names.pop(i)
        if self.selected == part:
            self.selected = names[min(i, len(names) - 1)]


# ==========================================================================
# reading
# ==========================================================================
def read_pose(filename: str) -> PoseData:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".csv":
        return read_csv(filename)
    if ext == ".h5":
        return read_h5(filename)
    if ext == ".mat":
        return read_mat(filename)
    raise PoseReadError(f"Unsupported pose file: {ext}")


def _load_numbers(filename, skip, ncols):
    try:
        data = np.loadtxt(filename, delimiter=",", skiprows=skip, ndmin=2)
    except ValueError:                    # empty fields (SLEAP exports): slower reader
        data = np.genfromtxt(filename, delimiter=",", skip_header=skip, filling_values=np.nan)
        data = np.atleast_2d(data)
    if data.size == 0:
        return np.zeros((0, ncols))
    if data.shape[1] != ncols:
        raise PoseReadError("The data rows do not match the header.")
    return data


def _frame_numbers(filename: str, skip: int, col0: np.ndarray) -> np.ndarray:
    """0-based frame numbers from the index column. Numbers are used as they
    are; image names (DLC labeled-data style, e.g. labeled-data/.../img0042.png)
    give the number at the end of the name. Otherwise rows are frames 0..n-1."""
    n = col0.size
    if np.all(np.isfinite(col0)):
        return col0.astype(int)
    with open(filename, newline="", encoding="utf-8-sig") as fh:
        names = [r[0] if r else "" for r in csv.reader(fh)][skip:]
    nums = [re.search(r"(\d+)\D*$", s) for s in names]
    if len(nums) == n and all(nums):
        frames = np.array([int(m.group(1)) for m in nums])
        if np.unique(frames).size == n:
            return frames
    return np.arange(n)


def read_sleap_csv(filename: str) -> PoseData:
    """SLEAP's own csv export: one header row track, frame_idx, instance.score,
    <part>.score, <part>.x, <part>.y, ... and one row per instance. With one
    track, untracked rows (e.g. user-labeled frames) join it; with several,
    each body part is named <track>_<part>. Where a frame has more than one
    instance of a track, the user-labeled one (no score) or the one with the
    highest instance score is kept. User-labeled points get likelihood 1."""
    with open(filename, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]
    if "frame_idx" not in header:
        raise PoseReadError("Not a SLEAP csv file (no 'frame_idx' column).")
    col = {h: i for i, h in enumerate(header)}
    names = [h[:-2] for h in header if h.endswith(".x") and h[:-2] + ".y" in col]
    if not names:
        raise PoseReadError("No body parts (<part>.x, <part>.y columns) in this SLEAP csv.")

    def num(r, c):
        try:
            return float(r[c]) if c is not None and c < len(r) and r[c] != "" else np.nan
        except ValueError:
            return np.nan

    frame = np.array([int(float(r[col["frame_idx"]])) for r in rows], int)
    track = [r[col["track"]].strip() if "track" in col and col["track"] < len(r) else "" for r in rows]
    score = np.array([num(r, col.get("instance.score")) for r in rows])
    rank = np.where(np.isnan(score), np.inf, score)            # user-labeled instances win
    cells = [(col[p + ".x"], col[p + ".y"], col.get(p + ".score")) for p in names]
    values = np.array([[num(r, c) for cx in cells for c in cx] for r in rows]).reshape(len(rows), len(names), 3)
    lik = values[:, :, 2]
    lik[np.isnan(lik) & ~np.isnan(values[:, :, 0])] = 1.0

    tracks = list(dict.fromkeys(t for t in track if t))
    if len(tracks) <= 1:
        groups, prefixes = np.zeros(len(rows), int), [""]
    else:
        keys = tracks + ["untracked"]
        groups = np.array([keys.index(t) if t else len(tracks) for t in track], int)
        prefixes = [k + "_" for k in keys]
    frames = np.unique(frame)
    pos = np.searchsorted(frames, frame)
    parts: dict[str, np.ndarray] = {}
    for g, prefix in enumerate(prefixes):
        rows_g = np.flatnonzero(groups == g)
        if rows_g.size == 0:
            continue
        rows_g = rows_g[np.argsort(-rank[rows_g], kind="stable")]       # best first
        _, first = np.unique(pos[rows_g], return_index=True)
        best = rows_g[first]
        for k, name in enumerate(names):
            arr = np.full((frames.size, 3), np.nan)
            arr[pos[best]] = values[best, k]
            parts[prefix + name] = arr
    return PoseData(parts, filename, "SLEAP", frames)


def read_csv(filename: str) -> PoseData:
    """DeepLabCut csv: header rows scorer, (individuals,) bodyparts, coords;
    or SLEAP's own csv (one header row starting with track / frame_idx)."""
    with open(filename, newline="", encoding="utf-8-sig") as fh:
        rows = [r for _, r in zip(range(4), csv.reader(fh))]
    if rows and "frame_idx" in [h.strip() for h in rows[0]]:
        return read_sleap_csv(filename)
    if len(rows) < 3 or rows[0][0] != "scorer":
        raise PoseReadError("Not a DeepLabCut or SLEAP csv file (no 'scorer' header row "
                            "or 'frame_idx' column).")
    if rows[1][0] == "individuals":
        n_header = 4
        names = [f"{a}_{b}" for a, b in zip(rows[1], rows[2])]
    else:
        n_header = 3
        names = rows[1]
    coords = rows[n_header - 1]
    data = _load_numbers(filename, n_header, len(coords))
    has_index = coords[0] == "coords"
    frames = _frame_numbers(filename, n_header, data[:, 0]) if has_index else np.arange(data.shape[0])
    first = 1 if has_index else 0
    parts: dict[str, np.ndarray] = {}
    for c in range(first, len(coords)):
        name = names[c].strip()
        arr = parts.setdefault(name, np.full((data.shape[0], 3), np.nan))
        k = {"x": 0, "y": 1, "likelihood": 2}.get(coords[c].strip())
        if k is not None:
            arr[:, k] = data[:, c]
    return PoseData(parts, filename, rows[0][1] if len(rows[0]) > 1 else "KineSync", frames)


def read_h5(filename: str) -> PoseData:
    """DeepLabCut h5 (pandas 'df_with_missing' table)."""
    import h5py
    try:
        with h5py.File(filename, "r") as f:
            g = f["df_with_missing"]
            table = g["table"][()]
            header = g.attrs["non_index_axes"]
    except (KeyError, OSError) as e:
        raise PoseReadError(f"Not a DeepLabCut h5 file: {e}") from e
    header = header.decode("utf-8", "replace") if isinstance(header, bytes) else str(header)
    strings = re.findall(r"(?<=V)[^\n]+(?=\n)", header)      # scorer, part1, x, y, likelihood, part2, ...
    if len(strings) < 5:
        raise PoseReadError("Cannot read the body parts of this h5 file.")
    scorer, names, coords = strings[0], [strings[1]] + strings[5:], strings[2:5]
    values = np.asarray(table["values_block_0"], float)
    if values.shape[1] != len(names) * len(coords):
        raise PoseReadError("This h5 layout (e.g. multi-animal) is not supported; export a csv.")
    parts = {}
    for i, name in enumerate(names):
        arr = np.full((values.shape[0], 3), np.nan)
        for j, c in enumerate(coords):
            k = {"x": 0, "y": 1, "likelihood": 2}.get(c)
            if k is not None:
                arr[:, k] = values[:, 3 * i + j]
        parts[name] = arr
    return PoseData(parts, filename, scorer, np.asarray(table["index"], int))


def read_mat(filename: str) -> PoseData:
    """A variable markerpos.<bodypart>.<x, y, likelihood>."""
    from scipy.io import loadmat
    try:
        m = loadmat(filename, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as e:
        raise PoseReadError("MATLAB v7.3 .mat files are not supported; save with -v7.") from e
    if "markerpos" not in m:
        raise PoseReadError("File format not recognized (no variable markerpos).")
    mp = m["markerpos"]
    parts = {}
    for name in mp._fieldnames:
        bp = getattr(mp, name)
        cols = [np.asarray(getattr(bp, c), float).ravel() for c in bp._fieldnames[:3]]
        arr = np.full((cols[0].size, 3), np.nan)
        for k, col in enumerate(cols):
            arr[:, k] = col
        parts[name] = arr
    return PoseData(parts, filename)


def align_frames(pose: PoseData, n_video: int | None):
    """Put the rows on the video's frame grid using the file's frame numbers.
    Returns 'as is' (rows are frames 0..n-1), 'shifted' (the video has as
    many frames: rows become 0..n-1) or 'padded' (NaN rows fill missing
    frames up to the video length or the last frame number)."""
    frames = pose.frame_index
    n = pose.n_frames
    if np.unique(frames).size != frames.size:
        raise PoseReadError("The pose file has duplicate frame indices.")
    if frames.size and frames.min() < 0:
        raise PoseReadError("The pose file has negative frame indices.")
    if np.array_equal(frames, np.arange(n)):
        how = "as is"
    elif n_video is not None and n_video == n:
        how = "shifted"
    else:
        how = "padded"
        total = int(frames.max()) + 1 if frames.size else 0
        if n_video is not None:
            total = max(total, n_video)
        for name, arr in pose.parts.items():
            new = np.full((total, 3), np.nan)
            new[frames] = arr
            pose.parts[name] = new
    pose.frame_index = np.arange(pose.n_frames)
    return how


# ==========================================================================
# saving
# ==========================================================================
def save_csv(filename: str, pose: PoseData, rows: np.ndarray | None = None):
    """DeepLabCut csv of all body parts (the preview is not saved). rows:
    a boolean selection of frames (e.g. the zoom window); the index column
    keeps their frame numbers, so the file lines up with the video again."""
    names = pose.bodyparts
    if not names:
        raise PoseReadError("No body parts to save.")
    sel = np.ones(pose.n_frames, bool) if rows is None else rows
    values = np.column_stack([pose.parts[n][sel] for n in names])
    index = pose.frame_index[sel]
    with open(filename, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scorer"] + [pose.scorer] * 3 * len(names))
        w.writerow(["bodyparts"] + [n for n in names for _ in range(3)])
        w.writerow(["coords"] + ["x", "y", "likelihood"] * len(names))
        for i, row in zip(index, values):
            w.writerow([int(i)] + ["" if np.isnan(v) else repr(float(v)) for v in row])
