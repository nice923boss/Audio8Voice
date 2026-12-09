import io

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeEngine
from fastapi.testclient import TestClient

import api
from voices import BUILTIN_ID, Library

PRESETS = [{"name": "旁白", "voice": "shared:阿明", "speed": 1.2},
           {"name": "孤兒", "voice": "user:沒有", "speed": 1.0}]


def make_library(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    t = np.arange(44100 * 10) / 44100
    sf.write(str(shared / "阿明.wav"), (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 44100)
    return Library({"shared": ("共用", shared), "user": ("我的", tmp_path / "user")}, refs_dir=tmp_path / "refs")


@pytest.fixture
def env(tmp_path):
    engine, events, current = FakeEngine(), [], {"voice": BUILTIN_ID}
    client = TestClient(api.create_app(engine, make_library(tmp_path), lambda: current["voice"], events.append))
    return client, engine, events, current


@pytest.fixture
def roles(tmp_path):
    """The API wired like app.py: role presets plus a GUI select callback."""
    current, state = {"voice": BUILTIN_ID}, {"busy": False}

    def select(voice, preset):
        if preset:
            match = next((p for p in PRESETS if p["name"] == preset), None)
            if match is None:
                raise LookupError(f"找不到角色預設：{preset}")
            voice = match["voice"]
        if voice not in (BUILTIN_ID, "shared:阿明"):
            raise LookupError(f"找不到聲音：{voice}")
        if state["busy"]:
            raise RuntimeError("Audio8 正在處理其他工作，請稍後再切換")
        current["voice"] = voice
        return {"voice": voice, "preset": preset}

    app = api.create_app(FakeEngine(), make_library(tmp_path), lambda: current["voice"], [].append,
                         get_presets=lambda: PRESETS, select=select)
    return TestClient(app), current, state


def test_health_and_voices(env):
    client, _, _, current = env
    current["voice"] = "shared:阿明"
    assert client.get("/health").json() == {"ready": True, "status": "就緒", "voice": "shared:阿明",
                                            "voice_name": "阿明"}
    assert [v["id"] for v in client.get("/voices").json()] == [BUILTIN_ID, "shared:阿明"]


def test_synthesize_builtin_returns_wav(env):
    client, engine, events, _ = env
    r = client.post("/synthesize", json={"text": "你好"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    audio, rate = sf.read(io.BytesIO(r.content))
    assert rate == 44100 and len(audio) == 44100
    assert engine.synth_calls == [("你好", None, "")]
    assert events[-1]["voice"] == "模型預設聲音（不仿聲）" and "error" not in events[-1]


def test_synthesize_current_reference_voice_prepares_it(env):
    client, engine, _, current = env
    current["voice"] = "shared:阿明"
    assert client.post("/synthesize", json={"text": "測試"}).status_code == 200
    text, codes, ref_text = engine.synth_calls[-1]
    assert codes.shape == (10, 7) and ref_text == "第一句。第二句。"
    assert engine.transcribed == 1


def test_request_voice_overrides_current(env):
    client, engine, _, _ = env
    client.post("/synthesize", json={"text": "測試", "voice": "shared:阿明"})
    assert engine.synth_calls[-1][1] is not None


def test_unknown_voice_is_404_and_empty_text_is_400(env):
    client, _, events, _ = env
    assert client.post("/synthesize", json={"text": "嗨", "voice": "user:沒有"}).status_code == 404
    r = client.post("/synthesize", json={"text": "  "})
    assert r.status_code == 400 and "沒有可朗讀的文字" in r.json()["detail"]
    assert "error" in events[-1]


def test_engine_failure_is_503(env):
    client, engine, _, _ = env
    engine.synthesize = lambda *a: (_ for _ in ()).throw(RuntimeError("載入失敗：CUDA out of memory"))
    r = client.post("/synthesize", json={"text": "嗨"})
    assert r.status_code == 503 and "CUDA out of memory" in r.json()["detail"]


def test_synthesize_speed_shortens_audio_and_is_range_checked(env):
    client, engine, _, _ = env
    t = np.arange(44100 * 2) / 44100
    engine.synthesize = lambda *a: (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio, _ = sf.read(io.BytesIO(client.post("/synthesize", json={"text": "嗨", "speed": 2.0}).content))
    assert len(audio) / 44100 == pytest.approx(1.0, rel=0.03)  # real ffmpeg atempo
    assert client.post("/synthesize", json={"text": "嗨", "speed": 3}).status_code == 422


def test_prepare_marks_voice_prepared_once(env):
    client, engine, _, _ = env
    prepared = {v["id"]: v["prepared"] for v in client.get("/voices").json()}
    assert prepared == {BUILTIN_ID: True, "shared:阿明": False}
    r = client.post("/prepare", json={"voice": "shared:阿明"})
    assert r.status_code == 200 and r.json()["text"] == "第一句。第二句。" and r.json()["prepared"]
    assert client.get("/voices").json()[1]["prepared"]
    client.post("/prepare", json={"voice": "shared:阿明"})
    assert engine.transcribed == 1  # cached the second time
    assert client.post("/prepare", json={"voice": "user:沒有"}).status_code == 404


def test_prepare_failure_codes(env):
    client, engine, _, _ = env
    engine.segments = []
    r = client.post("/prepare", json={"voice": "shared:阿明"})
    assert r.status_code == 400 and "Whisper" in r.json()["detail"]
    engine.transcribe = lambda path: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    assert client.post("/prepare", json={"voice": "shared:阿明"}).status_code == 503


def test_presets_carry_voice_names(roles):
    client, _, _ = roles
    assert client.get("/presets").json() == [{**PRESETS[0], "voice_name": "阿明"}, {**PRESETS[1], "voice_name": None}]


def test_select_by_preset_or_voice(roles):
    client, current, state = roles
    assert client.post("/select", json={"preset": "旁白"}).json()["voice"] == "shared:阿明"
    assert current["voice"] == "shared:阿明"
    assert client.post("/select", json={"voice": BUILTIN_ID}).status_code == 200
    assert current["voice"] == BUILTIN_ID
    assert client.post("/select", json={"preset": "沒有這個"}).status_code == 404
    assert client.post("/select", json={"preset": "孤兒"}).status_code == 404
    assert client.post("/select", json={}).status_code == 400
    assert client.post("/select", json={"voice": BUILTIN_ID, "preset": "旁白"}).status_code == 400
    state["busy"] = True
    r = client.post("/select", json={"preset": "旁白"})
    assert r.status_code == 409 and "稍後" in r.json()["detail"]


def test_select_without_gui_is_501_and_presets_empty(env):
    client = env[0]
    assert client.post("/select", json={"voice": BUILTIN_ID}).status_code == 501
    assert client.get("/presets").json() == []


def test_import_adds_user_voice_and_replace_overwrites(env, tmp_path):
    client, _, _, _ = env
    src = tmp_path / "講師.wav"
    t = np.arange(22050 * 3) / 22050
    sf.write(str(src), (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), 22050)
    r = client.post("/import", json={"path": str(src), "name": "VC-講師:1"})
    assert r.status_code == 200
    assert r.json() == {"id": "user:VC-講師1", "name": "VC-講師1", "group": "我的", "prepared": False}
    info = sf.info(str(tmp_path / "user" / "VC-講師1.wav"))
    assert info.samplerate == 44100 and info.channels == 1 and abs(info.duration - 3) < 0.05
    assert "user:VC-講師1" in [v["id"] for v in client.get("/voices").json()]

    assert client.post("/import", json={"path": str(src), "name": "VC-講師1"}).status_code == 409
    sf.write(str(src), np.zeros(22050, dtype=np.float32), 22050)
    assert client.post("/import", json={"path": str(src), "name": "VC-講師1", "replace": True}).status_code == 200
    assert abs(sf.info(str(tmp_path / "user" / "VC-講師1.wav")).duration - 1) < 0.05
    assert not list((tmp_path / "user").glob("*.part"))


def test_import_missing_or_unreadable_file(env, tmp_path):
    client, _, _, _ = env
    assert client.post("/import", json={"path": str(tmp_path / "沒有.wav"), "name": "x"}).status_code == 404
    bad = tmp_path / "壞.wav"
    bad.write_bytes(b"not audio")
    r = client.post("/import", json={"path": str(bad), "name": "壞"})
    assert r.status_code == 400 and "無法讀取音檔" in r.json()["detail"]
    assert not list((tmp_path / "user").glob("*"))
