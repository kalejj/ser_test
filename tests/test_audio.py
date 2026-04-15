import numpy as np

from ser.audio_io import RingBuffer
from ser.preprocess import peak_normalize, speech_ratio
from ser.windowing import HopScheduler


def test_peak_normalize():
    x = np.array([0.0, 0.5, -1.0], dtype=np.float32)
    y = peak_normalize(x, peak=0.99)
    assert np.isclose(np.max(np.abs(y)), 0.99)


def test_ring_buffer_partial():
    rb = RingBuffer(1000)
    rb.append(np.ones(100, dtype=np.float32))
    w, have = rb.last_window(200)
    assert have == 100
    assert np.allclose(w[-100:], 1.0)
    assert np.allclose(w[:-100], 0.0)


def test_ring_buffer_wrap():
    rb = RingBuffer(200)
    rb.append(np.arange(150, dtype=np.float32))
    rb.append(np.arange(100, dtype=np.float32))
    w, have = rb.last_window(200)
    assert have == 200


def test_hop_scheduler():
    h = HopScheduler(16000, hop_samples=1600)
    assert h.feed(1500) == 0
    assert h.feed(200) == 1
    assert h.feed(3200) == 2


def test_speech_ratio_silence():
    x = np.zeros(8000, dtype=np.float32)
    r = speech_ratio(x, 16000, energy_threshold_db=-35.0)
    assert r < 0.1
