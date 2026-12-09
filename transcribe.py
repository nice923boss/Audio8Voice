"""Whisper transcription of reference audio (loaded on demand, freed right after)."""

import gc
from dataclasses import dataclass

WHISPER_MODEL = "large-v3"


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


def transcribe(path: str) -> list[Segment]:
    # CTranslate2 binds to the cuBLAS/cuDNN DLLs torch already loaded from torch/lib.
    # Do not preload pip nvidia-cublas: its cublas64_12.dll (12.9) needs
    # cublasLtGetEnvironmentMode, missing from torch's cuBLASLt (12.8) -> loader error dialog.
    import torch  # noqa: F401
    from faster_whisper import WhisperModel

    model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    try:
        segments, _ = model.transcribe(path, language="zh", beam_size=5,
                                       initial_prompt="以下是繁體中文的句子。", vad_filter=True)
        return [Segment(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in segments]
    finally:
        del model
        gc.collect()
