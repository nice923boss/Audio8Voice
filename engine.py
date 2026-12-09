"""Audio8 engine: one worker thread owns every CUDA call (model, CUDA graph, Whisper).

Requests from the GUI and the local API queue up here and run one at a time (batch 1).
"""

import io
import logging
import queue
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import soundfile as sf

from textsplit import split_text, to_model_text

log = logging.getLogger("audio8voice.engine")

MODEL_DIR = Path(__file__).resolve().parent / "model" / "audio8_tts_0_6B_preview"
GAP_SEC = 0.2


def wav_bytes(wave: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def parse_speed(text: str, fallback: float) -> float:
    """Speed typed in the GUI, rounded to 0.1 and kept within atempo's 0.5 to 2.0; fallback if not a number."""
    try:
        return round(max(0.5, min(float(text), 2.0)), 1)
    except ValueError:
        return fallback


def change_speed(wave: np.ndarray, rate: int, speed: float) -> np.ndarray:
    """Speed float32 mono audio up or down (0.5 to 2.0) without changing pitch, via ffmpeg atempo."""
    if speed == 1.0:
        return wave
    raw = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *raw, "-i", "pipe:0",
                             "-filter:a", f"atempo={speed:.3f}", *raw, "pipe:1"],
                            input=wave.astype(np.float32).tobytes(), capture_output=True,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg 調整語速失敗：" + result.stderr.decode("utf-8", "replace")[-300:])
    return np.frombuffer(result.stdout, dtype=np.float32)


def max_frames(chunk: str) -> int:
    # ~21.5 frames per second; 10 frames per character is far slower than real speech,
    # so hitting this means the model failed to stop.
    return min(1024, 40 + 10 * len(chunk))


class Engine:
    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        self.model_dir = model_dir
        self.status = "載入中…（約 20 秒）"
        self.ready = threading.Event()
        self.sample_rate = 44100
        self._model = None
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, name="audio8-cuda", daemon=True).start()

    # ---------- worker thread ----------
    def _run(self) -> None:
        try:
            self._load()
            self.status = "就緒"
        except Exception as exc:
            log.exception("model load failed")
            self.status = f"載入失敗：{exc}"
        self.ready.set()
        while True:
            fn, future = self._jobs.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn())
            except BaseException as exc:
                future.set_exception(exc)

    def _load(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        from decoder import GraphDecoder

        start = time.perf_counter()
        path = str(self.model_dir)
        self._processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float16).eval().to("cuda")
        model.load_codec()
        with torch.inference_mode():
            self._decoder = GraphDecoder(model)
        self.sample_rate = int(model.config.codec_sample_rate)
        self._model = model
        self._torch = torch
        log.info("model ready in %.1f s", time.perf_counter() - start)

    def _call(self, fn):
        future: Future = Future()
        self._jobs.put((fn, future))
        return future.result()

    def _require_model(self) -> None:
        if self._model is None:
            raise RuntimeError(self.status)

    # ---------- public (blocking; call from any non-GUI thread) ----------
    def encode_reference(self, wav_path: Path) -> np.ndarray:
        """Return reference codes [10, T] (int16) for a clip; cache them, encoding costs ~0.5 s."""
        def job():
            self._require_model()
            feats = self._processor(text=["x"], reference_text=["x"], reference_audio=[str(wav_path)])
            codes, lengths = self._model.encode_audio(feats["reference_audio_values"].cuda(),
                                                      feats["reference_audio_lengths"].cuda())
            return codes[0, :, : int(lengths[0])].cpu().numpy().astype(np.int16)
        return self._call(job)

    def transcribe(self, path: Path):
        import transcribe
        return self._call(lambda: transcribe.transcribe(str(path)))

    def synthesize(self, text: str, codes: np.ndarray | None = None, ref_text: str = "") -> np.ndarray:
        """Return float32 mono audio at self.sample_rate. codes=None uses the model's own voice."""
        chunks = split_text(text)
        if not chunks:
            raise ValueError("沒有可朗讀的文字")
        if codes is not None and not ref_text.strip():
            raise ValueError("參考音沒有逐字稿，請先轉錄或填寫")

        def job():
            self._require_model()
            gap = np.zeros(int(self.sample_rate * GAP_SEC), dtype=np.float32)
            pieces = []
            for chunk in chunks:
                kwargs = {"text": [to_model_text(chunk)]}
                if codes is not None:
                    kwargs.update(reference_codes=[codes], reference_text=[to_model_text(ref_text)])
                inputs = {k: v.to("cuda") for k, v in self._processor(**kwargs).items()}
                frames, finished = self._decoder.generate(inputs, max_new_tokens=max_frames(chunk))
                if not finished:
                    log.warning("no end token after %d frames: %s", frames.shape[2], chunk)
                with self._torch.inference_mode():
                    waves, lengths = self._model.decode_audio(frames)
                pieces += [waves[0, : int(lengths[0])].float().cpu().numpy(), gap]
            return np.concatenate(pieces[:-1])
        return self._call(job)
