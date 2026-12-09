import pytest

import fakes  # noqa: F401  (sets sys.path)
import presets


def test_clean_drops_malformed_duplicates_and_clamps_speed():
    raw = [{"name": " 旁白 ", "voice": "a:x", "speed": 3}, {"name": "旁白", "voice": "a:y"}, {"name": "", "voice": "a:z"},
           {"name": "無聲音"}, "壞掉", {"name": "小明", "voice": "a:m", "speed": "abc"}]
    assert presets.clean(raw) == [{"name": "旁白", "voice": "a:x", "speed": 2.0},
                                  {"name": "小明", "voice": "a:m", "speed": 1.0}]
    assert presets.clean(None) == [] and presets.clean({"name": "x"}) == []


def test_upsert_replaces_in_place_and_returns_new_list():
    items = [{"name": "旁白", "voice": "a:x", "speed": 1.0}, {"name": "小明", "voice": "a:m", "speed": 1.0}]
    out = presets.upsert(items, "旁白", "a:y", 0.85)
    assert out[0] == {"name": "旁白", "voice": "a:y", "speed": 0.8} and out[1] == items[1]
    assert items[0]["voice"] == "a:x"  # original untouched
    assert presets.upsert(items, "小華", "a:h", 1.2)[-1]["name"] == "小華"


def test_upsert_rejects_blank_name_and_too_many():
    with pytest.raises(ValueError, match="空的"):
        presets.upsert([], "  ", "a:x", 1.0)
    full = [{"name": str(i), "voice": "a:x", "speed": 1.0} for i in range(presets.MAX_PRESETS)]
    with pytest.raises(ValueError, match="最多"):
        presets.upsert(full, "新的", "a:x", 1.0)
    assert len(presets.upsert(full, "0", "a:y", 1.0)) == presets.MAX_PRESETS  # replacing is still fine


def test_remove_and_label():
    items = [{"name": "旁白", "voice": "a:x", "speed": 1.0}]
    assert presets.remove(items, "旁白") == [] and presets.remove(items, "沒有") == items
    assert presets.label(0, items[0], "小雨") == "1. 旁白（小雨，1.0 倍）"
    assert presets.label(9, items[0], None) == "旁白（找不到聲音，1.0 倍）"
