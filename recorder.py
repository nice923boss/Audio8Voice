"""Microphone recording with sounddevice (default input device, 44.1 kHz mono)."""

import numpy as np
import sounddevice as sd

RATE = 44100


class Recorder:
    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._stream = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def seconds(self) -> float:
        return sum(len(c) for c in self._chunks) / RATE

    def _callback(self, data, _frames, _time, _status) -> None:
        self._chunks.append(data[:, 0].copy())

    def start(self) -> None:
        self._chunks = []
        self._stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=self._callback)
        self._stream.start()

    def stop(self) -> np.ndarray:
        stream, self._stream = self._stream, None
        stream.stop()
        stream.close()
        return np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
