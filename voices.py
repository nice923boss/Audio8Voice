"""Reference voice library: .wav files in folders chosen in settings (read-only) plus user imports and recordings.

Each voice gets a prepared reference in REFS_DIR: a clip of at most ~12 s cut at a Whisper
segment boundary, its editable Traditional transcript, and the encoded codes (.npy).
The cache is keyed by the source file's mtime and size, so replacing a file re-prepares it.
"""

import hashlib
import json
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# Kept next to the program (not in the home folder) so the app and its data move together.
DATA_DIR = Path(__file__).resolve().parent / "data"
USER_DIR = DATA_DIR / "voices"
REFS_DIR = DATA_DIR / "refs"
BUILTIN_ID = "builtin:default"
CLIP_MAX_SEC = 12.0
MANUAL_MAX_SEC = 30.0
USER_GROUP = "我的聲音（匯入、錄音）"


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    group: str
    path: Path | None  # None: the model's own voice, no reference


@dataclass(frozen=True)
class Reference:
    text: str  # Traditional transcript of the clip, editable in the GUI
    clip: Path
    clip_sec: float
    full_sec: float
    codes: np.ndarray


class DuplicateName(ValueError):
    """A voice with this name already exists in the user folder."""


def clean_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]', "", name).strip().strip(".")
    if not cleaned:
        raise ValueError("聲音名稱不能是空的")
    return cleaned


def folder_key(folder: Path) -> str:
    """Stable id prefix for a scanned folder, so voice ids and cached refs survive reordering the list."""
    return "dir" + hashlib.sha1(str(folder.resolve()).lower().encode("utf-8")).hexdigest()[:8]


def voice_sources(dirs: list[str]) -> dict[str, tuple[str, Path]]:
    """Library sources for the scanned folders (grouped by their path), plus the user's own folder."""
    return {**{folder_key(Path(d)): (d, Path(d)) for d in dirs}, "user": (USER_GROUP, USER_DIR)}


def _fingerprint(path: Path) -> str:
    st = path.stat()
    return f"{st.st_mtime_ns}:{st.st_size}"


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate


def clip_end(segments, full_sec: float) -> tuple[float, int]:
    """End of the last segment finishing within CLIP_MAX_SEC (always keeps the first one)."""
    kept = []
    for seg in segments:
        if seg.end > CLIP_MAX_SEC and kept:
            break
        kept.append(seg)
    return min(kept[-1].end + 0.15, full_sec), len(kept)


class Library:
    def __init__(self, sources: dict[str, tuple[str, Path]] | None = None, refs_dir: Path = REFS_DIR) -> None:
        self.sources = sources or voice_sources([])  # must contain "user": imports and recordings go there
        self.refs_dir = refs_dir
        self.user_dir = self.sources["user"][1]
        self._lock = threading.Lock()

    # ---------- listing ----------
    def list(self) -> list[Voice]:
        voices = [Voice(BUILTIN_ID, "模型預設聲音（不仿聲）", "內建", None)]
        for key, (group, folder) in self.sources.items():
            if folder.is_dir():
                for wav in sorted(folder.glob("*.wav"), key=lambda p: p.stem):
                    voices.append(Voice(f"{key}:{wav.stem}", wav.stem, group, wav))
        return voices

    def get(self, voice_id: str) -> Voice | None:
        return next((v for v in self.list() if v.id == voice_id), None)

    # ---------- prepared references ----------
    def _paths(self, voice: Voice) -> tuple[Path, Path, Path]:
        source, _, name = voice.id.partition(":")
        base = self.refs_dir / source
        return base / f"{name}.json", base / f"{name}_clip.wav", base / f"{name}_codes.npy"

    def load(self, voice: Voice) -> Reference | None:
        """Cached reference if it is complete and the source file is unchanged."""
        meta_path, clip, codes_path = self._paths(voice)
        if voice.path is None or not (meta_path.exists() and clip.exists() and codes_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != _fingerprint(voice.path):
            return None
        return Reference(meta["text"], clip, meta["clip_sec"], meta["full_sec"], np.load(codes_path))

    def is_prepared(self, voice: Voice) -> bool:
        """Whether the first line in this voice skips Whisper and encoding (cheap: no npy load)."""
        if voice.path is None:
            return True
        meta_path, clip, codes_path = self._paths(voice)
        if not (meta_path.exists() and clip.exists() and codes_path.exists()):
            return False
        try:
            return json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint") == _fingerprint(voice.path)
        except (OSError, ValueError):
            return False

    def _write(self, voice: Voice, audio: np.ndarray, rate: int, text: str, whisper_text: str, engine) -> Reference:
        meta_path, clip, codes_path = self._paths(voice)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(clip), audio, rate)
        codes = engine.encode_reference(clip)
        np.save(codes_path, codes)
        meta = {"fingerprint": _fingerprint(voice.path), "text": text, "whisper_text": whisper_text,
                "clip_sec": round(len(audio) / rate, 2), "full_sec": round(sf.info(str(voice.path)).duration, 2)}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return Reference(text, clip, meta["clip_sec"], meta["full_sec"], codes)

    def prepare(self, voice: Voice, engine, retranscribe: bool = False) -> Reference:
        """Transcribe with Whisper, cut a short clip and encode it (about 30 s the first time)."""
        with self._lock:
            cached = None if retranscribe else self.load(voice)
            if cached:
                return cached
            audio, rate = _read_mono(voice.path)
            segments = engine.transcribe(voice.path)
            if not segments:
                raise ValueError("Whisper 聽不到人聲，請換一段參考音，或直接填寫逐字稿後按「儲存逐字稿」")
            end, count = clip_end(segments, len(audio) / rate)
            text = "".join(s.text for s in segments[:count])
            return self._write(voice, audio[: int(end * rate)], rate, text, text, engine)

    def save_text(self, voice: Voice, text: str, engine) -> Reference:
        """Store an edited transcript. Without a prepared clip, the whole file becomes the clip."""
        text = text.strip()
        if not text:
            raise ValueError("逐字稿不能是空的")
        with self._lock:
            cached = self.load(voice)
            if cached:
                meta_path = self._paths(voice)[0]
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta_path.write_text(json.dumps({**meta, "text": text}, ensure_ascii=False, indent=1), encoding="utf-8")
                return Reference(text, cached.clip, cached.clip_sec, cached.full_sec, cached.codes)
            audio, rate = _read_mono(voice.path)
            if len(audio) / rate > MANUAL_MAX_SEC:
                raise ValueError(f"音檔超過 {MANUAL_MAX_SEC:.0f} 秒，請按「重新轉錄」自動切短，或匯入較短的音檔")
            return self._write(voice, audio, rate, text, "", engine)

    # ---------- adding voices ----------
    def _new_path(self, name: str, replace: bool = False) -> Path:
        path = self.user_dir / f"{clean_name(name)}.wav"
        if path.exists() and not replace:
            raise DuplicateName(f"已有同名聲音：{path.stem}")
        self.user_dir.mkdir(parents=True, exist_ok=True)
        return path

    def import_file(self, src: Path, name: str, replace: bool = False) -> Voice:
        """Convert any audio/video file to 44.1 kHz mono WAV with ffmpeg. replace overwrites a same-named
        voice; its new fingerprint makes the next line prepare the reference again."""
        dst = self._new_path(name, replace)
        part = dst.with_suffix(".part")
        result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-vn",
                                 "-ac", "1", "-ar", "44100", "-f", "wav", str(part)],
                                capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode != 0:
            part.unlink(missing_ok=True)
            raise ValueError(f"無法讀取音檔：{result.stderr.decode('utf-8', 'replace').strip()[:300]}")
        part.replace(dst)
        return Voice(f"user:{dst.stem}", dst.stem, self.sources["user"][0], dst)

    # ---------- removing voices ----------
    def is_user_voice(self, voice: Voice) -> bool:
        return voice.id.startswith("user:") and voice.path is not None

    def delete(self, voice: Voice) -> None:
        """Delete an imported or recorded voice and its prepared reference. Scanned folders are read-only."""
        if not self.is_user_voice(voice):
            raise ValueError("只能刪除「我的聲音」裡匯入或錄音的聲音")
        with self._lock:
            voice.path.unlink(missing_ok=True)
            for path in self._paths(voice):
                path.unlink(missing_ok=True)

    def save_recording(self, samples: np.ndarray, rate: int, name: str) -> Voice:
        dst = self._new_path(name)
        sf.write(str(dst), samples, rate)
        return Voice(f"user:{dst.stem}", dst.stem, self.sources["user"][0], dst)
