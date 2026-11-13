import numpy as np

from kinesync.ephys.recording import DigitalChannel, ttl_channels, ttl_stats
from kinesync.ephys.viewer import digital_trace


def test_ttl_channels_edges():
    t = np.arange(10) / 10
    d = np.array([[0, 1, 1, 0, 0, 1, 0, 0, 1, 1]]).T
    (ch,) = ttl_channels(t, d)
    assert ch.name == "DIN-00"
    np.testing.assert_allclose(ch.rise, [0.1, 0.5, 0.8])
    np.testing.assert_allclose(ch.fall, [0.3, 0.6])
    np.testing.assert_allclose(ch.events("both"), [0.1, 0.3, 0.5, 0.6, 0.8])


def test_ttl_stats_label():
    rise = np.arange(100) * 0.01
    ch = DigitalChannel("DIN-00", rise, rise + 0.001)
    label, s = ttl_stats(ch)
    assert label == "DIN-00: 100 TTL, 1 ms, 100 Hz"
    assert s["number"] == 100


def test_ttl_stats_single_pulse():
    label, _ = ttl_stats(DigitalChannel("TTL-01", np.array([1.0]), np.zeros(0)))
    assert label == "TTL-01: 1 TTL, -, - Hz"


def test_digital_trace_steps():
    x, y = digital_trace(np.array([1.0]), np.array([2.0]), 5.0)
    np.testing.assert_allclose(x, [0, 1, 1, 2, 2, 5])
    np.testing.assert_allclose(y, [0, 0, 1, 1, 0, 0])
