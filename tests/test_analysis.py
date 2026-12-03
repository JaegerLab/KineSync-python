"""Behavior, ETA, ephys pre-processing, mask, files and tools (no GUI).
Exact agreement with MATLAB is checked by tools/matlab_parity (needs MATLAB)."""
import numpy as np
import pytest

from kinesync import h5io
from kinesync.behav.data import BehavData, Bodypart, read_behav, save_behav
from kinesync.behav.eta import EtaError, eta, event_average
from kinesync.behav.events import auto_rest_threshold, detect_events, smooth_speed
from kinesync.behav.mask_dialog import combined_mask, default_state, digital_step_trace, manual_mask
from kinesync.ephys.prep import ephys_prep, make_filter
from kinesync.ephys.recording import DigitalChannel, Recording, read_channel_map
from kinesync.mathutil import fastsmooth, findpeaks, movmean, mround
from kinesync.tools import rotary_speed


# ---- MATLAB-compatible helpers ---------------------------------------------------------
def test_mround_half_away_from_zero():
    assert mround(0.5) == 1 and mround(1.5) == 2 and mround(2.5) == 3 and mround(-0.5) == -1


def test_movmean_shrink_and_omitnan():
    np.testing.assert_allclose(movmean([1, 2, 3, 4], 3), [1.5, 2, 3, 3.5])
    np.testing.assert_allclose(movmean([1, np.nan, 3], 3), [1, 2, 3])
    np.testing.assert_allclose(movmean([1, 2, 3, 4], 2), [1, 1.5, 2.5, 3.5])   # w/2 before, w/2-1 after


def test_fastsmooth_matches_documented_examples():
    y = [1, 1, 1, 10, 10, 10, 1, 1, 1, 1]
    np.testing.assert_allclose(fastsmooth(y, 3), [0, 1, 4, 7, 10, 7, 4, 1, 1, 0])
    np.testing.assert_allclose(fastsmooth(y, 3, ends=1), [1, 1, 4, 7, 10, 7, 4, 1, 1, 1])


def test_findpeaks_prominence_distance_and_flat_peaks():
    y = np.array([0, 5, 0, 1, 0, 3, 3, 0, 4, 0])
    _, idx = findpeaks(y)
    np.testing.assert_array_equal(idx, [1, 3, 5, 8])          # flat peak: first sample
    _, idx = findpeaks(y, min_prominence=2)
    np.testing.assert_array_equal(idx, [1, 5, 8])
    _, idx = findpeaks(y, min_prominence=2, min_distance=3)   # 5 and 8 are 3 apart: the larger stays
    np.testing.assert_array_equal(idx, [1, 8])


# ---- behavior ---------------------------------------------------------------------------
def test_smooth_speed_constant_motion():
    x = np.arange(100.0)
    sp = smooth_speed(x, np.zeros(100), 1)
    assert np.allclose(sp[2:-2], 1)


def test_detect_events_crossings_and_mask():
    trace = np.array([0, 0, 2, 2, 0, 0, 2, 2, 0, 0], float)
    ev = detect_events(trace, np.ones(10, bool), 1.0, 1, near_zero=0.0)
    np.testing.assert_array_equal(ev["rising"], [1, 5])
    np.testing.assert_array_equal(ev["falling"], [4, 8])
    np.testing.assert_array_equal(ev["onset"], [1, 5])
    np.testing.assert_array_equal(ev["offset"], [4, 8])
    mask = np.ones(10, bool)
    mask[5:8] = False
    ev = detect_events(trace, mask, 1.0, 1)
    np.testing.assert_array_equal(ev["rising"], [1])
    np.testing.assert_array_equal(ev["masked"], [5])


def test_auto_rest_threshold_finds_rest():
    rng = np.random.default_rng(1)
    fs = 100
    rest = np.abs(rng.normal(0.5, 0.2, 3000))
    move = np.abs(rng.normal(20, 5, 3000))
    speed = np.concatenate([rest, move, rest, move])
    th, status = auto_rest_threshold(speed, fs)
    assert 0.3 < th < 3, status


def test_behav_data_events_and_file(tmp_path):
    n = 600
    x = 100 + 50 * np.sin(np.arange(n) / 20)
    g = BehavData([Bodypart("nose", x, np.zeros(n))], "file.csv", "file.csv")
    g.compute_speeds(30.0, np.arange(n) / 30)
    g.compute_events(30.0)
    assert g.events_current() and len(g.selected.events["rising"]) > 0
    ev = g.current_events()
    assert ev is not None and np.allclose(ev["t"], ev["idx"] / 30)
    g.mask[:100] = False
    g.eta.append(dict(t=np.zeros(3), y=np.ones(3), method="none", bodypart_name="nose"))
    g.mask_param = dict(default_state(), rules=[dict(id=1, enabled=True, **{"from": 0.0}, to=1.0, value=False)])
    f = tmp_path / "b.h5"
    save_behav(str(f), g, 30.0, (1.0, 10.0))
    g2, rate = read_behav(str(f))
    assert rate == 30 and g2.names == ["nose"] and len(g2.eta) == 1
    assert not g2.mask[:30].any() and np.isnan(g2.bodyparts[0].raw_x[0])
    assert g2.mask_param["rules"][0]["to"] == 1.0


# ---- ETA ---------------------------------------------------------------------------------
def test_event_average_and_eta():
    sig = np.zeros(1000)
    sig[[200, 500, 800]] = 1.0
    y, cnt = event_average(sig, [200, 500, 800], 5)
    assert y[5] == 1 and cnt[5] == 3 and np.all(y[:5] == 0)
    t = np.arange(1000) / 100
    r = eta(sig, t, [2.0, 5.0, 8.0], 0.05, "global")
    assert r["event_num"] == 3 and r["y"][5] == 1 and np.isfinite(r["random_std"]).all()
    r = eta(sig, t, [2.0, 5.0, 8.0], 0.05, "dither", n_rep=5, rng=np.random.default_rng(0))
    assert r["random_mean"].shape == r["y"].shape
    with pytest.raises(EtaError):
        eta(sig, t, [100.0], 0.05, "none")
    t_gap = t.copy()
    t_gap[500:] += 1
    with pytest.raises(EtaError):
        eta(sig, t_gap, [2.0], 0.05, "none")


# ---- ephys pre-processing ---------------------------------------------------------------------
def test_prep_downsample_grid_and_rectify():
    fs = 1000
    t = np.arange(0, 2, 1 / fs) - 0.1
    x = np.sin(2 * np.pi * 5 * t)
    nx, nt = ephys_prep(x, t, dict(Rectify=True, DownSampleRate=100), fs)
    assert nt[0] == 0 and np.allclose(np.diff(nt), 0.01) and np.all(nx >= 0)
    nx, nt = ephys_prep(x, t, dict(Rectify=False), fs)
    assert nt[0] >= 0 and nt.size == np.count_nonzero(t >= 0)


def test_filter_sections_like_matlab():
    sos = make_filter(dict(FilterType="bandpass", HighPassFreq=300, LowPassFreq=3000), 20000)
    np.testing.assert_allclose(sos[:, :3], [[0.332645, 0, -0.332645]] * 2, atol=1e-6)
    np.testing.assert_allclose(sos[0, 4:], [-1.870222, 0.879999], atol=1e-6)
    sos = make_filter(dict(FilterType="highpass", HighPassFreq=500), 20000)
    np.testing.assert_allclose(sos[0], [0.937708, -1.875417, 0.937708, 1, -1.8638, 0.887033], atol=1e-6)


# ---- mask ----------------------------------------------------------------------------------------
def test_mask_rules_and_trace():
    t = np.arange(10.0)
    rules = [dict(enabled=True, **{"from": 2.0}, to=5.0, value=False),
             dict(enabled=True, **{"from": 3.0}, to=4.0, value=True),
             dict(enabled=False, **{"from": 0.0}, to=10.0, value=False)]
    np.testing.assert_array_equal(manual_mask(rules, t, True),
                                  [1, 1, 0, 1, 0, 1, 1, 1, 1, 1])
    st = dict(default_state(), trace=np.arange(10.0), trace_threshold=4.5)
    np.testing.assert_array_equal(combined_mask(st, t, 1.0, 30.0), t > 4.5)
    st = dict(st, trace=np.array([0.0, 1.0]), trace_time=np.array([0.0, 5.0]), trace_interp="previous",
              trace_threshold=0.5)
    np.testing.assert_array_equal(combined_mask(st, t, 1.0, 30.0), t >= 5)


def test_digital_step_trace():
    time, level = digital_step_trace(DigitalChannel("D", np.array([1.0, 3.0]), np.array([2.0])), 0.0, 5.0)
    np.testing.assert_array_equal(time, [0, 1, 2, 3, 5])
    np.testing.assert_array_equal(level[:4], [0, 1, 0, 1])
    assert np.isnan(level[4])


# ---- ephys files and channel map -------------------------------------------------------------------
def _recording():
    n, fs = 2000, 1000.0
    data = np.vstack([np.sin(np.arange(n) / 10 + k) for k in range(3)]).T.astype(np.float32)
    rec = Recording(["a.rhd"], "a", fs, ["C0", "C1", "C2"], "uV", np.arange(n) / fs,
                    lambda i: data[:, i], [DigitalChannel("DIN-00", np.array([0.1]), np.array([0.2]))],
                    spec={"kind": "intan", "files": ["a.rhd"]})
    return rec, data


def test_ephys_file_round_trip(tmp_path):
    from kinesync.ephys.files import file_contents, open_ephys, save_ephys
    from kinesync.session import Sync
    rec, data = _recording()
    rec.processed.append(dict(data=np.abs(data[::10]), t=rec.t[::10], sample_rate=100.0,
                              parameters={"Rectify": True, "Source": "Raw"}))
    sync = Sync("All frames", "0:end", np.arange(5) / 10, np.arange(5), np.arange(5) / 10, "DIN-00", "rising")
    f = tmp_path / "e.h5"
    save_ephys(str(f), rec, sync, ["Raw", "Processed 1"], (0.5, 1.5))
    labels = [c[1] for c in file_contents(str(f))]
    assert labels == ["Raw", "Processed 1"]
    rec2, sync2 = open_ephys(str(f), ["raw", "processed1"])
    assert rec2.types() == ["Raw", "Processed 1"]
    assert rec2.t[0] >= 0.5 and rec2.t[-1] <= 1.5
    np.testing.assert_allclose(rec2.channel(1), data[(rec.t >= 0.5) & (rec.t <= 1.5), 1])
    assert rec2.processed[0]["parameters"]["Source"] == "Raw"
    assert sync2.digital_channel_name == "DIN-00" and sync2.video_anchor.size == 5
    assert rec2.digital[0].rise[0] == 0.1


def test_delete_type_and_channel_map(tmp_path):
    rec, _ = _recording()
    rec.processed.append(dict(data=np.zeros((10, 3)), t=np.arange(10.0), sample_rate=1.0, parameters={}))
    rec.delete_type("Raw")
    assert rec.types() == ["Processed 1"] and rec.has_data()
    f = tmp_path / "map.csv"
    f.write_text("Muscle,Depth\nTA,3\nGS,1\nVL,2\n")
    rec.channel_map = read_channel_map(str(f), 3)
    rec.sort_by = "Depth"
    assert rec.channel_order() == [1, 2, 0]
    rec.sort_by = ""                                           # "Sort by:": recording order
    assert rec.channel_order() == [0, 1, 2]
    assert rec.channel_labels()[0] == "C0, TA, 3"
    f.write_text("Muscle\nA\nA2\nB\nB2\nC\nC2\n")             # differential: every other row
    assert [r[0] for r in read_channel_map(str(f), 3)["rows"]] == ["A", "B", "C"]


def test_h5io_round_trip(tmp_path):
    obj = dict(a=1.5, b="x", c=None, d=[1, 2], e=np.arange(5000.0), f=dict(g=np.zeros(3), h=[dict(i=1)]),
               n=float("nan"))
    f = tmp_path / "x.h5"
    h5io.save(str(f), "Test", 1, obj)
    back = h5io.load(str(f), "Test", 1)
    assert back["a"] == 1.5 and back["b"] == "x" and back["c"] is None and back["d"] == [1, 2]
    assert np.array_equal(back["e"], obj["e"]) and back["f"]["h"][0]["i"] == 1 and np.isnan(back["n"])
    with pytest.raises(h5io.FileFormatError):
        h5io.load(str(f), "Other", 1)
    with pytest.raises(h5io.FileFormatError):
        h5io.save(str(f), "Test", 2, {})
        h5io.load(str(f), "Test", 1)


def test_rotary_speed():
    times = np.arange(0, 1.001, 0.01)
    pos = (np.arange(times.size) * 10 + 500) % 1024 - 512      # wraps past 512
    speed, t = rotary_speed(pos, times, 100)
    assert np.allclose(speed, 10 / 0.01 * 360 / 1024)
