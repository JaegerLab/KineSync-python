import warnings

import numpy as np
import pytest

from kinesync.timing import (ResidualWarning, convert_time, parse_frames, time_to_frame,
                             zoom_window)


# ---- convert_time -----------------------------------------------------------
def test_anchors_convert_exactly_and_interpolate_linearly():
    sa = np.array([0, 10, 20])
    ta = np.array([1.0, 2.0, 3.1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResidualWarning)
        out, info = convert_time([0, 5, 10, 15, 20], sa, ta)
    np.testing.assert_allclose(out, [1.0, 1.5, 2.0, 2.55, 3.1])
    assert info.n_anchors == 3


def test_outside_anchors_follows_fit_slope():
    sa = np.array([0.0, 10.0])
    ta = np.array([5.0, 6.0])
    out, info = convert_time([-10, 20], sa, ta)
    np.testing.assert_allclose(out, [4.0, 7.0])
    assert info.slope == pytest.approx(0.1)


def test_fit_method_and_offset():
    out, _ = convert_time([0, 1], [0, 2], [0, 4], method="fit", offset=1)
    np.testing.assert_allclose(out, [1, 3])


def test_nan_stays_nan():
    out, _ = convert_time([np.nan, 1], [0, 2], [0, 2])
    assert np.isnan(out[0]) and out[1] == 1


def test_residual_warning():
    with pytest.warns(ResidualWarning):
        convert_time([0], [0, 1, 2], [0, 1.1, 2])


@pytest.mark.parametrize("sa,ta", [([0], [0]), ([0, 1], [0]), ([0, 0], [0, 1]), ([0, 1], [1, 0])])
def test_bad_anchors(sa, ta):
    with pytest.raises(ValueError):
        convert_time([0], sa, ta)


# ---- time_to_frame ----------------------------------------------------------
def test_time_to_frame_nearest_and_clamped():
    ft = np.array([0.0, 0.1, 0.2, 0.3])
    assert time_to_frame(ft, 0.14) == 1
    assert time_to_frame(ft, 0.16) == 2
    assert time_to_frame(ft, -5) == 0
    assert time_to_frame(ft, 5) == 3
    np.testing.assert_array_equal(time_to_frame(ft, [0.0, 0.29]), [0, 3])


def test_time_to_frame_skips_nan_frames():
    ft = np.array([np.nan, 1.0, 2.0, np.nan])
    assert time_to_frame(ft, 0) == 1
    assert time_to_frame(ft, 10) == 2


# ---- zoom -------------------------------------------------------------------
def test_zoom():
    assert zoom_window((0, 10), 2, "in") == (1, 6)
    assert zoom_window((0, 10), 2, "out") == (-2, 18)
    assert zoom_window((0, 10), 20, "in") == (2.5, 7.5)      # outside: about the centre
    assert zoom_window((0, 10), 5, "pan") == (0, 10)
    assert zoom_window((0, 10), 12, "pan") == (7, 17)


# ---- parse_frames ------------------------------------------------------------
N = 10   # frames 0..9


@pytest.mark.parametrize("text,expected", [
    ("0:end", list(range(10))),
    ("[0:end]", list(range(10))),
    ("0, end", [0, 9]),
    ("0 end", [0, 9]),
    ("1:end-1", list(range(1, 9))),
    ("end - 1", [8]),
    ("nan 0:end", [np.nan] + list(range(10))),
    ("0:3 nan(2) 4:end", [0, 1, 2, 3, np.nan, np.nan, 4, 5, 6, 7, 8, 9]),
    ("0:3:9", [0, 3, 6, 9]),
    ("0 4 NaN 9", [0, 4, np.nan, 9]),
    ("(end+1)/2", [5]),
])
def test_parse_frames_ok(text, expected):
    frames, problem = parse_frames(text, N)
    assert problem == ""
    np.testing.assert_array_equal(frames, np.array(expected, dtype=float))


@pytest.mark.parametrize("text,word", [
    ("", "Enter"),
    ("0:10", "0 to 9"),
    ("-1:end", "0 to 9"),
    ("0.5", "whole"),
    ("3 2", "increasing"),
    ("import os", "Use numbers"),
    ("0::3", "valid"),
])
def test_parse_frames_problems(text, word):
    _, problem = parse_frames(text, N)
    assert word in problem
