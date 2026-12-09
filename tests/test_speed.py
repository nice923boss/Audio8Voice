import numpy as np
import pytest

import fakes  # noqa: F401  (sets sys.path)
from engine import change_speed, parse_speed

RATE = 44100


@pytest.mark.parametrize("text, expected", [("0.8", 0.8), ("0.9", 0.9), ("1.25", 1.2), ("0.1", 0.5),
                                            ("3", 2.0), ("abc", 1.3), ("", 1.3)])
def test_parse_speed_rounds_clamps_and_falls_back(text, expected):
    assert parse_speed(text, 1.3) == expected


def test_speed_one_returns_same_audio():
    wave = np.zeros(RATE, dtype=np.float32)
    assert change_speed(wave, RATE, 1.0) is wave


@pytest.mark.parametrize("speed", [0.8, 0.9, 1.5])
def test_change_speed_scales_length_keeps_pitch(speed):
    t = np.arange(RATE * 4) / RATE
    wave = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = change_speed(wave, RATE, speed)  # real ffmpeg, no mock
    assert out.dtype == np.float32
    assert len(out) / RATE == pytest.approx(4 / speed, rel=0.02)
    peak_hz = np.argmax(np.abs(np.fft.rfft(out))) * RATE / len(out)
    assert peak_hz == pytest.approx(220, abs=3)
