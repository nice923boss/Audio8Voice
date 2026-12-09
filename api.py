"""Local HTTP API (127.0.0.1 only) for OpenCatVoice and Video Console.

OpenCatVoice reads with the voice selected in this GUI. Video Console names the voice and speed of each
line itself, prepares new voices ahead of time with /prepare, and can switch the GUI's role with /select."""

import logging
import time
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from engine import change_speed, wav_bytes
from voices import DuplicateName

log = logging.getLogger("audio8voice.api")
READY_WAIT_SEC = 120


class SynthesizeRequest(BaseModel):
    text: str
    voice: str | None = None
    # OpenCatVoice leaves this at 1.0 and applies its own speed (GAPS #12)
    speed: float = Field(1.0, ge=0.5, le=2.0)


class VoiceRequest(BaseModel):
    voice: str


class ImportRequest(BaseModel):
    path: str
    name: str
    replace: bool = False


class SelectRequest(BaseModel):
    voice: str | None = None
    preset: str | None = None


def create_app(engine, library, get_voice_id: Callable[[], str], on_event: Callable[[dict], None],
               get_presets: Callable[[], list[dict]] = list,
               select: Callable[[str | None, str | None], dict] | None = None) -> FastAPI:
    """select(voice, preset) switches the GUI on its own thread; it raises LookupError for an unknown
    voice or preset and RuntimeError while the GUI is busy."""
    app = FastAPI(title="Audio8Voice")

    def require_voice(voice_id: str):
        voice = library.get(voice_id)
        if voice is None:
            raise HTTPException(404, f"找不到聲音：{voice_id}")
        return voice

    def wait_ready() -> None:
        if not engine.ready.wait(READY_WAIT_SEC):
            raise HTTPException(503, "模型還在載入，請稍後再試")

    @app.get("/health")
    def health() -> dict:
        voice = library.get(get_voice_id())
        return {"ready": engine.ready.is_set() and engine.status == "就緒", "status": engine.status,
                "voice": get_voice_id(), "voice_name": voice.name if voice else None}

    @app.get("/voices")
    def voices() -> list[dict]:
        return [{"id": v.id, "name": v.name, "group": v.group, "prepared": library.is_prepared(v)}
                for v in library.list()]

    @app.post("/prepare")
    def prepare(req: VoiceRequest) -> dict:
        """Transcribe and encode a voice's reference now (about 30 s the first time), so its first line is quick."""
        voice = require_voice(req.voice)
        wait_ready()
        start = time.perf_counter()
        try:
            ref = library.prepare(voice, engine) if voice.path else None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            log.exception("prepare failed")
            raise HTTPException(503, f"準備參考音失敗：{exc}") from exc
        return {"id": voice.id, "name": voice.name, "prepared": True, "text": ref.text if ref else "",
                "sec": round(time.perf_counter() - start, 2)}

    @app.post("/import")
    def import_voice(req: ImportRequest) -> dict:
        """Add a voice from a local audio or video file (Video Console sends a lecturer's own voice)."""
        src = Path(req.path)
        if not src.is_file():
            raise HTTPException(404, f"找不到檔案：{req.path}")
        try:
            voice = library.import_file(src, req.name, replace=req.replace)
        except DuplicateName as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"id": voice.id, "name": voice.name, "group": voice.group, "prepared": library.is_prepared(voice)}

    @app.post("/synthesize")
    def synthesize(req: SynthesizeRequest) -> Response:
        voice = require_voice(req.voice or get_voice_id())
        wait_ready()
        start = time.perf_counter()
        try:
            ref = library.prepare(voice, engine) if voice.path else None
            wave = engine.synthesize(req.text, ref.codes if ref else None, ref.text if ref else "")
            wave = change_speed(wave, engine.sample_rate, round(req.speed, 2))
        except ValueError as exc:
            on_event({"voice": voice.name, "chars": len(req.text), "error": str(exc)})
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            log.exception("synthesize failed")
            on_event({"voice": voice.name, "chars": len(req.text), "error": str(exc)})
            raise HTTPException(503, f"合成失敗：{exc}") from exc
        audio_sec = len(wave) / engine.sample_rate
        on_event({"voice": voice.name, "chars": len(req.text), "sec": time.perf_counter() - start,
                  "audio_sec": audio_sec})
        return Response(wav_bytes(wave, engine.sample_rate), media_type="audio/wav")

    @app.get("/presets")
    def presets() -> list[dict]:
        out = []
        for p in get_presets():
            voice = library.get(p["voice"])
            out.append({**p, "voice_name": voice.name if voice else None})
        return out

    @app.post("/select")
    def select_role(req: SelectRequest) -> dict:
        """Make a voice, or a preset's voice and speed, the GUI's current one (OpenCatVoice follows it)."""
        if select is None:
            raise HTTPException(501, "這個介面不支援切換聲音")
        if bool(req.voice) == bool(req.preset):
            raise HTTPException(400, "請指定 voice 或 preset 其中一個")
        try:
            return select(req.voice, req.preset)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app
