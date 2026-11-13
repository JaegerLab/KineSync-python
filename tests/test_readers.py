"""Readers on the sample data of the MATLAB project (skipped when absent)."""
import glob
import os

import numpy as np
import pytest

SAMPLE = os.environ.get("KINESYNC_SAMPLE_DATA", r"E:\Matlab\Data_viewer\sample_data")
INTAN = os.path.join(SAMPLE, "20251003_open_field", "LS355_251003_121457")
OPENEPHYS = os.path.join(SAMPLE, "20261104", "2026-11-04_15-30-43")
VIDEO = os.path.join(SAMPLE, "20261104", "Basler_acA1920-150um__40003130__20261104_153019989.mp4")

need = lambda p: pytest.mark.skipif(not os.path.exists(p), reason=f"{p} not found")  # noqa: E731


@need(INTAN)
def test_intan_two_files_joined():
    from kinesync.ephys.intan import read_intan
    files = sorted(glob.glob(os.path.join(INTAN, "*.rhd")))[:2]
    rec = read_intan(files)
    assert rec.sample_rate == 20000
    assert np.all(np.diff(rec.t) > 0)
    assert rec.channel(0).size == rec.n_samples
    assert [d.name for d in rec.digital] == ["DIN-01"]
    assert rec.digital[0].rise.size > 1000


@need(OPENEPHYS)
def test_openephys():
    from kinesync.ephys.openephys import read_openephys
    rec = read_openephys(OPENEPHYS)
    assert rec.t[0] == 0
    assert len(rec.channel_names) == 64
    names = [d.name for d in rec.digital]
    assert "TTL-02" in names
    assert rec.digital[names.index("TTL-02")].rise.size == 5502


@need(VIDEO)
def test_video_seek_matches_sequential():
    from kinesync.video.reader import VideoReader
    seq = VideoReader(VIDEO)
    frames = [seq.frame(i) for i in range(120)]
    rnd = VideoReader(VIDEO)
    for i in (119, 3, 60, 0, 61):
        assert np.array_equal(rnd.frame(i), frames[i])
    assert rnd.n_frames == 5506
