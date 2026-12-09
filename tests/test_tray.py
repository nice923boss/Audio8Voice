from types import SimpleNamespace

import fakes  # noqa: F401  (sets sys.path)
import tray
from voices import BUILTIN_ID, Voice


class FakeApp:
    def __init__(self):
        self.voices = {v.id: v for v in (
            Voice(BUILTIN_ID, "模型預設聲音（不仿聲）", "內建", None),
            Voice("shared:小雨", "小雨", "共用聲音", "小雨.wav"),
            Voice("user:A&B", "A&B", "我的聲音（匯入、錄音）", "A&B.wav"))}
        self.cfg = {"voice": BUILTIN_ID, "speed": 1.0, "presets": []}
        self.busy = False
        self.result_var = SimpleNamespace(get=lambda: "準備參考音中…")
        self.shown = 0

    def select_voice(self, voice_id):
        if self.busy:
            return False
        self.cfg = {**self.cfg, "voice": voice_id}
        return True

    def apply_preset(self, name):
        preset = next(p for p in self.cfg["presets"] if p["name"] == name)
        if not self.select_voice(preset["voice"]):
            return False
        self.cfg = {**self.cfg, "speed": preset["speed"]}
        return True

    def show(self):
        self.shown += 1


def make_tray():
    t = tray.Tray(FakeApp(), "Audio8 仿聲")
    t.notes = []
    t.notify = t.notes.append
    return t


def by_text(items):
    return {i.text: i for i in items if i.text}


def test_menu_lists_builtin_on_top_and_groups_as_submenus():
    t = make_tray()
    items = by_text(t._menu_items())
    assert items["模型預設聲音（不仿聲）"].checked
    assert set(items) >= {"開啟主視窗", "共用聲音", "我的聲音（匯入、錄音）", "結束（API 一併關閉）"}
    sub = by_text(items["我的聲音（匯入、錄音）"].submenu.items)
    assert list(sub) == ["A&&B"]  # "&" escaped for Win32 menus


def test_clicking_voice_switches_on_tk_thread_only():
    t = make_tray()
    sub = by_text(by_text(t._menu_items())["共用聲音"].submenu.items)
    sub["小雨"](t.icon)  # click only queues the action
    assert t.app.cfg["voice"] == BUILTIN_ID
    t.drain()
    assert t.app.cfg["voice"] == "shared:小雨"
    assert by_text(by_text(t._menu_items())["共用聲音"].submenu.items)["小雨"].checked


def test_switch_while_busy_notifies():
    t = make_tray()
    t.app.busy = True
    t._switch("shared:小雨")
    assert t.app.cfg["voice"] == BUILTIN_ID
    assert "稍後" in t.notes[-1]


def test_presets_listed_on_top_and_switch_voice_and_speed():
    t = make_tray()
    t.app.cfg = {**t.app.cfg, "presets": [{"name": "旁白", "voice": "shared:小雨", "speed": 1.2},
                                          {"name": "孤兒", "voice": "user:gone", "speed": 1.0}]}
    texts = [i.text for i in t._menu_items()]
    head = texts.index("角色預設（點選即切換聲音與語速）")
    assert texts[head + 1:head + 3] == ["1. 旁白（小雨，1.2 倍）", "2. 孤兒（找不到聲音，1.0 倍）"]
    assert head < texts.index("點選即切換目前聲音（OpenCatVoice 同步）")
    by_text(t._menu_items())["1. 旁白（小雨，1.2 倍）"](t.icon)
    assert t.app.cfg["voice"] == BUILTIN_ID  # queued, not run on the pystray thread
    t.drain()
    assert (t.app.cfg["voice"], t.app.cfg["speed"]) == ("shared:小雨", 1.2)
    items = by_text(t._menu_items())
    assert items["1. 旁白（小雨，1.2 倍）"].checked and not items["模型預設聲音（不仿聲）"].checked


def test_no_preset_header_without_presets():
    assert "角色預設（點選即切換聲音與語速）" not in by_text(make_tray()._menu_items())


def test_tooltip_is_truncated():
    t = make_tray()
    t.set_tip("x" * 300)
    assert len(t.icon.title) == tray.MAX_TIP and t.icon.title.endswith("…")
