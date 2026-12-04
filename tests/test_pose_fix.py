"""Pose Fix algorithm (port of +Pose/pose_fix.m and helpers), 0-based frames."""
import os
import warnings

import numpy as np
import pytest

from kinesync.pose.data import PoseData, align_frames, read_csv, read_h5, save_csv
from kinesync.pose.fix import (QUEST, REJECT, SEED, PointEdit, apply_point_edits,
                               auto_jump_threshold, auto_seed_width, build_segments, pose_fix,
                               seg_likelihood, toggle_jump)


def walk(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = 500 + np.cumsum(rng.normal(0, 1, n))
    y = 400 + np.cumsum(rng.normal(0, 1, n))
    return x, y


def with_errors(x, y, spots=((500, 4), (1200, 2), (2100, 6))):
    x, y = x.copy(), y.copy()
    for f, k in spots:                 # out-and-back excursions of k frames
        x[f:f + k] += 200
        y[f:f + k] -= 150
    return x, y


def lick_trace():
    n = 300
    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    for s in range(0, n - 12, 30):
        k = np.arange(s, s + 10)
        e = 40 * np.sin(np.pi * np.arange(10) / 9)
        x[k] = 300 + e
        y[k] = 200 + 0.3 * e
    return x, y, np.isfinite(x)


def test_build_segments_cuts_at_jumps_and_nan():
    x = np.array([0, 1, 2, 50, 51, np.nan, 52, 53], float)
    seg = build_segments(x, np.zeros(8), 10, seed_width=2)
    np.testing.assert_array_equal(seg.start, [0, 3, 5, 6])
    np.testing.assert_array_equal(seg.stop, [2, 4, 5, 7])
    np.testing.assert_array_equal(seg.flag, [SEED, SEED, 0, SEED])


def test_auto_parameters_find_the_errors():
    x, y = with_errors(*walk())
    thr, _ = auto_jump_threshold(x, y)     # few errors: may fall back to median + 4 SD
    assert 5 < thr < 200
    w = auto_seed_width(x, y, thr)
    assert 6 < w <= 12            # 1.5 x the longest excursion (6 frames)


def test_pose_fix_repairs_excursions():
    x0, y0 = walk()
    x, y = with_errors(x0, y0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xf, yf, mask, seg = pose_fix(x, y)
    for f, k in ((500, 4), (1200, 2), (2100, 6)):
        assert not mask[f:f + k].any()
        assert np.all(np.abs(xf[f:f + k] - x0[f:f + k]) < 10)
    assert mask.mean() > 0.99


def test_missing_frames_stay_missing():
    x, y, out = lick_trace()
    x[63] += 150                       # one mislabel inside a lick
    xf, yf, mask, _ = pose_fix(x, y, 30, 5)
    np.testing.assert_array_equal(np.isfinite(xf), out)
    np.testing.assert_array_equal(np.isfinite(yf), out)
    assert not mask[63]
    assert abs(xf[63] - 340) < 10


def test_runs_interpolated_separately():
    x = np.array([1, 2, 3, np.nan, np.nan, 100, 101, 102], float)
    mask = np.array([1, 1, 1, 0, 0, 0, 1, 1], bool)
    xf, *_ = apply_point_edits(x, np.zeros(8), mask)
    assert xf[5] == 101
    assert np.all(np.isnan(xf[3:5]))
    mask[6:8] = False
    xf, *_ = apply_point_edits(x, np.zeros(8), mask)
    np.testing.assert_array_equal(xf[5:], x[5:])


def test_fill_gaps():
    x = np.array([1, 2, 3, np.nan, np.nan, 6, 7, 8], float)
    y = np.zeros(8)
    mask = np.ones(8, bool)
    mask[3:5] = False
    seg = build_segments(x, y, 10, seed_width=2)
    seg.flag[:] = SEED
    e = PointEdit.empty(8)
    e.remove(6)
    xf, _, p, present = apply_point_edits(x, y, mask, seg, e, fill_gaps=True)
    np.testing.assert_allclose(xf[[3, 4, 6]], [4, 5, 7])     # gap and removed point filled
    np.testing.assert_array_equal(p[[3, 4, 6]], [0, 0, 0])   # no data there
    assert not present[3] and not present[6]
    xf, *_ = apply_point_edits(x, y, mask, seg, e)            # default: gaps stay NaN
    assert np.all(np.isnan(xf[[3, 4, 6]]))
    xf, *_ = apply_point_edits(x, y, np.zeros(8, bool), fill_gaps=True)   # nothing to anchor
    np.testing.assert_array_equal(np.isnan(xf), np.isnan(x))
    # "<=": only gaps up to max_gap frames are filled
    xf, *_ = apply_point_edits(x, y, mask, seg, e, fill_gaps=True, max_gap=1)
    assert np.all(np.isnan(xf[[3, 4]])) and xf[6] == 7      # 2-frame gap kept, 1-frame filled
    xf, *_ = apply_point_edits(x, y, mask, seg, e, fill_gaps=True, max_gap=2)
    np.testing.assert_allclose(xf[[3, 4, 6]], [4, 5, 7])


def test_point_edits_and_likelihood():
    x, y, _ = lick_trace()
    _, _, mask, seg = pose_fix(x, y, 30, 5)
    e = PointEdit.empty(x.size)
    e.add(19, (310, 205))              # frame 19 was missing
    e.remove(4)                        # frame 4 had a point
    xf, yf, p, present = apply_point_edits(x, y, mask, seg, e)
    assert (xf[19], yf[19], p[19]) == (310, 205, 1)
    assert np.isnan(xf[4]) and np.isnan(p[4]) and not present[4]
    assert np.all(np.isnan(p[~present])) and np.all(np.isfinite(p[present]))
    e.remove(19)
    assert e.removed[19] and np.isnan(e.add_x[19])
    e.add(4, (1, 2))
    assert not e.removed[4]
    with pytest.raises(ValueError):
        e.add(3, (np.nan, 1))


def test_toggle_jump_split_and_merge():
    x, y = walk(200)
    seg = build_segments(x, y, 1e9, seed_width=50)      # one segment
    s2 = toggle_jump(seg, 99)
    np.testing.assert_array_equal(s2.start, [0, 100])
    assert s2.is_new.all() and (s2.flag == 0).all()
    s3 = toggle_jump(s2, 99)
    np.testing.assert_array_equal(s3.start, [0])
    assert s3.stop[0] == 199


def test_user_edits_recheck_locally():
    x, y = with_errors(*walk())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, mask, seg = pose_fix(x, y)
        k = seg.segment_of(1000)                       # a long good segment
        seg.flag[k] = REJECT
        seg.is_new[k] = True
        _, _, mask2, seg2 = pose_fix(x, y, seg=seg)
    assert seg2.flag[seg2.segment_of(1000)] == REJECT
    assert not mask2[1000]
    assert mask2[100] and mask2[2900]                   # far away: unchanged


def test_seg_likelihood_values():
    seg = build_segments(np.r_[np.zeros(10), np.full(3, 100.0)], np.zeros(13), 10, seed_width=5)
    seg.flag[1] = QUEST
    np.testing.assert_allclose(seg_likelihood(seg), [0.95] * 10 + [0.5] * 3)


def test_align_frames():
    p = PoseData({"a": np.ones((3, 3))}, frame_index=np.array([5, 6, 7]))
    assert align_frames(p, 10) == "padded" and p.n_frames == 10 and np.isnan(p.parts["a"][0, 0])
    p = PoseData({"a": np.ones((3, 3))}, frame_index=np.array([5, 6, 7]))
    assert align_frames(p, 3) == "shifted" and p.n_frames == 3
    p = PoseData({"a": np.ones((3, 3))})
    assert align_frames(p, None) == "as is"


def test_csv_round_trip(tmp_path):
    a = np.column_stack([np.arange(5.0), np.arange(5.0) * 2, np.full(5, 0.9)])
    a[2, :] = np.nan
    p = PoseData({"nose": a, "tail": a + 1}, scorer="me", frame_index=np.arange(10, 15))
    f = tmp_path / "out.csv"
    save_csv(str(f), p, rows=np.array([0, 1, 1, 1, 0], bool))
    q = read_csv(str(f))
    assert q.bodyparts == ["nose", "tail"] and q.scorer == "me"
    np.testing.assert_array_equal(q.frame_index, [11, 12, 13])
    np.testing.assert_array_equal(q.parts["nose"], a[1:4])


def test_dlc_csv_with_image_names_as_index(tmp_path):
    # SLEAP -> DLC conversion: the index column holds labeled-data image paths
    f = tmp_path / "conv.csv"
    f.write_text("scorer,S,S,S\nbodyparts,paw,paw,paw\ncoords,x,y,likelihood\n"
                 "labeled-data/v_20261111_1613/img0003.png,1.5,2.5,\n"
                 "labeled-data/v_20261111_1613/img0004.png,3.5,4.5,\n"
                 "labeled-data/v_20261111_1613/img0006.png,,,\n")
    p = read_csv(str(f))
    np.testing.assert_array_equal(p.frame_index, [3, 4, 6])
    assert p.parts["paw"][1, 0] == 3.5 and np.isnan(p.parts["paw"][0, 2])
    assert align_frames(p, None) == "padded" and p.n_frames == 7


def test_sleap_csv_one_track(tmp_path):
    f = tmp_path / "s.analysis.csv"
    f.write_text("track,frame_idx,instance.score,nose.score,nose.x,nose.y,paw.score,paw.x,paw.y\n"
                 ",0,,,10.0,20.0,,,\n"                              # user-labeled frame
                 "track_0,1,2.5,0.9,11.0,21.0,0.0,,\n"
                 "track_0,2,2.0,0.8,12.0,22.0,0.7,5.0,6.0\n"
                 "track_0,2,2.9,0.95,13.0,23.0,0.6,7.0,8.0\n"       # better duplicate
                 "track_0,4,2.0,0.5,14.0,24.0,0.1,9.0,9.5\n")
    p = read_csv(str(f))
    assert p.bodyparts == ["nose", "paw"] and p.scorer == "SLEAP"
    np.testing.assert_array_equal(p.frame_index, [0, 1, 2, 4])
    np.testing.assert_array_equal(p.parts["nose"][0], [10, 20, 1])  # user label: likelihood 1
    np.testing.assert_array_equal(p.parts["nose"][2], [13, 23, 0.95])
    assert np.isnan(p.parts["paw"][1, 0]) and p.parts["paw"][1, 2] == 0
    assert align_frames(p, 6) == "padded" and p.n_frames == 6


def test_sleap_csv_several_tracks(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("track,frame_idx,instance.score,nose.score,nose.x,nose.y\n"
                 "m1,0,1,0.9,1,2\nm2,0,1,0.8,3,4\nm1,1,1,0.9,5,6\n")
    p = read_csv(str(f))
    assert p.bodyparts == ["m1_nose", "m2_nose"]
    np.testing.assert_array_equal(p.parts["m2_nose"][:, 0], [3, np.nan])


SAMPLE = os.environ.get("KINESYNC_SAMPLE_DATA", r"E:\Matlab\Data_viewer\sample_data")
DLC = os.path.join(SAMPLE, "20251003_open_field",
                   "Basler_acA1920-155umMED__40118562__20251003_121343519DLC_resnet50_OpenfieldFeb01shuffle1_1130000")


@pytest.mark.skipif(not os.path.exists(DLC + ".csv"), reason="sample data not found")
def test_dlc_csv_and_h5_agree():
    c, h = read_csv(DLC + ".csv"), read_h5(DLC + ".h5")
    assert c.bodyparts == h.bodyparts and "nosetip" in c.bodyparts
    assert c.n_frames == h.n_frames == 134323
    np.testing.assert_allclose(c.parts["nosetip"], h.parts["nosetip"], rtol=1e-6)
