import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transcribe import Segment  # noqa: E402


class FakeEngine:
    """Stands in for engine.Engine without loading torch or the model."""

    sample_rate = 44100

    def __init__(self, segments=None):
        self.ready = threading.Event()
        self.ready.set()
        self.status = "就緒"
        self.segments = segments if segments is not None else [
            Segment(0.0, 4.0, "第一句。"), Segment(4.2, 9.0, "第二句。"), Segment(9.3, 15.0, "第三句。")]
        self.transcribed = 0
        self.encoded = []
        self.synth_calls = []

    def transcribe(self, path):
        self.transcribed += 1
        return self.segments

    def encode_reference(self, wav_path):
        self.encoded.append(wav_path)
        return np.ones((10, 7), dtype=np.int16)

    def synthesize(self, text, codes=None, ref_text=""):
        if not text.strip():
            raise ValueError("沒有可朗讀的文字")
        self.synth_calls.append((text, codes, ref_text))
        return np.zeros(self.sample_rate, dtype=np.float32)
