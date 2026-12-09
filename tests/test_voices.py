import os

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeEngine

from transcribe import Segment
from voices import BUILTIN_ID, USER_DIR, Library, clean_name, folder_key, voice_sources


def _tone(path, sec, rate=24000, channels=1):
    t = np.arange(int(sec * rate)) / rate
    wave = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    sf.write(str(path), np.stack([wave] * channels, axis=1) if channels > 1 else wave, rate)
    return path


@pytest.fixture
def lib(tmp_path):
    shared, user = tmp_path / "shared", tmp_path / "user"
    shared.mkdir()
    _tone(shared / "小雨.wav", 20)
    _tone(shared / "人事.wav", 3.6, rate=48000, channels=2)
    return Library({"shared": ("共用", shared), "user": ("我的", user)}, refs_dir=tmp_path / "refs")


def test_list_puts_builtin_first_then_sources(lib):
    ids = [v.id for v in lib.list()]
    assert ids == [BUILTIN_ID, "shared:人事", "shared:小雨"]
    assert lib.get(BUILTIN_ID).path is None
    assert lib.get("shared:不存在") is None


def test_prepare_cuts_clip_at_last_segment_within_12_seconds(lib):
    engine = FakeEngine()
    ref = lib.prepare(lib.get("shared:小雨"), engine)
    assert ref.text == "第一句。第二句。"
    assert ref.clip_sec == pytest.approx(9.15, abs=0.01)
    assert ref.full_sec == pytest.approx(20.0, abs=0.01)
    assert sf.info(str(ref.clip)).duration == pytest.approx(9.15, abs=0.01)
    assert ref.codes.shape == (10, 7)


def test_prepare_keeps_first_segment_even_if_long(lib):
    engine = FakeEngine([Segment(0.0, 15.0, "很長的一句。"), Segment(15.0, 19.0, "下一句。")])
    ref = lib.prepare(lib.get("shared:小雨"), engine)
    assert ref.text == "很長的一句。"
    assert ref.clip_sec == pytest.approx(15.15, abs=0.01)


def test_prepare_uses_cache_until_source_changes(lib, tmp_path):
    engine = FakeEngine()
    voice = lib.get("shared:小雨")
    lib.prepare(voice, engine)
    lib.prepare(voice, engine)
    assert engine.transcribed == 1
    _tone(voice.path, 10)  # replaced file: different size and mtime
    assert lib.load(voice) is None
    lib.prepare(voice, engine)
    assert engine.transcribed == 2


def test_prepare_without_speech_raises(lib):
    with pytest.raises(ValueError, match="聽不到人聲"):
        lib.prepare(lib.get("shared:小雨"), FakeEngine([]))


def test_save_text_edits_transcript_without_reencoding(lib):
    engine = FakeEngine()
    voice = lib.get("shared:小雨")
    lib.prepare(voice, engine)
    lib.save_text(voice, "  改過的逐字稿。 ", engine)
    assert lib.load(voice).text == "改過的逐字稿。"
    assert len(engine.encoded) == 1


def test_save_text_without_cache_uses_whole_short_file(lib):
    engine = FakeEngine()
    voice = lib.get("shared:人事")
    ref = lib.save_text(voice, "人事部的公告。", engine)
    assert engine.transcribed == 0
    assert ref.clip_sec == pytest.approx(3.6, abs=0.01)
    assert lib.load(voice).text == "人事部的公告。"


def test_save_text_without_cache_rejects_long_file(lib, tmp_path):
    _tone(tmp_path / "shared" / "長檔.wav", 31)
    with pytest.raises(ValueError, match="超過 30 秒"):
        lib.save_text(lib.get("shared:長檔"), "文字", FakeEngine())


def test_import_converts_to_44k_mono_with_ffmpeg(lib, tmp_path):
    src = _tone(tmp_path / "外部.wav", 2, rate=32000, channels=2)
    voice = lib.import_file(src, "新聲音")
    info = sf.info(str(voice.path))
    assert (voice.id, info.samplerate, info.channels) == ("user:新聲音", 44100, 1)
    assert lib.get("user:新聲音") is not None
    with pytest.raises(ValueError, match="同名"):
        lib.import_file(src, "新聲音")


def test_import_rejects_non_audio(lib, tmp_path):
    bad = tmp_path / "不是音檔.wav"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="無法讀取音檔"):
        lib.import_file(bad, "壞檔")
    assert not os.path.exists(lib.user_dir / "壞檔.wav")


def test_save_recording_and_clean_name(lib):
    voice = lib.save_recording(np.zeros(44100 * 4, dtype=np.float32), 44100, ' 我的:錄音?')
    assert voice.id == "user:我的錄音"
    assert sf.info(str(voice.path)).duration == pytest.approx(4.0)
    with pytest.raises(ValueError):
        clean_name(' :*? ')


def test_voice_sources_lists_chosen_folders_by_path_plus_user(tmp_path):
    a, b = tmp_path / "甲", tmp_path / "乙"
    for folder, name in [(a, "阿明"), (b, "小美")]:
        folder.mkdir()
        _tone(folder / f"{name}.wav", 2)
    sources = voice_sources([str(a), str(b)])
    assert list(sources)[-1] == "user" and sources["user"][1] == USER_DIR
    lib = Library(sources, refs_dir=tmp_path / "refs")
    groups = {v.name: (v.id, v.group) for v in lib.list()}
    assert groups["阿明"] == (f"{folder_key(a)}:阿明", str(a))
    assert groups["小美"] == (f"{folder_key(b)}:小美", str(b))
    assert list(voice_sources([])) == ["user"]  # no folder is scanned unless chosen in settings


def test_folder_key_ignores_order_and_case(tmp_path):
    folder = tmp_path / "Voices"
    assert folder_key(folder) == folder_key(tmp_path / "voices")
    assert folder_key(folder) != folder_key(tmp_path / "其他")
    assert list(voice_sources([str(tmp_path / "x"), str(folder)])) == [folder_key(tmp_path / "x"), folder_key(folder), "user"]


def test_delete_removes_user_voice_and_its_reference(lib, tmp_path):
    engine = FakeEngine()
    voice = lib.import_file(_tone(tmp_path / "外部.wav", 2), "要刪的")
    lib.prepare(voice, engine)
    refs = list((tmp_path / "refs" / "user").glob("要刪的*"))
    assert len(refs) == 3
    lib.delete(voice)
    assert lib.get("user:要刪的") is None
    assert not voice.path.exists() and not any(p.exists() for p in refs)


def test_delete_refuses_scanned_and_builtin_voices(lib):
    for voice_id in ("shared:小雨", BUILTIN_ID):
        with pytest.raises(ValueError, match="只能刪除"):
            lib.delete(lib.get(voice_id))
    assert lib.get("shared:小雨").path.exists()
