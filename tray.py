"""System tray icon: switch the current reference voice without opening the window."""
import queue

import pystray
from PIL import Image, ImageDraw

import presets

WM_RBUTTONUP = 0x0205
POLL_MS = 100
MAX_TIP = 120  # Windows truncates tray tooltips at 128 characters


def make_icon_image(size=256):
    """White sound-wave bars on a teal rounded square."""
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8, 8, 248, 248), radius=56, fill="#00897B")
    for x, h in zip(range(48, 209, 40), (50, 110, 160, 110, 50), strict=True):
        d.rounded_rectangle((x - 14, 128 - h // 2, x + 14, 128 + h // 2), radius=14, fill="white")
    return img.resize((size, size), Image.LANCZOS)


def menu_label(text):
    # "&" marks a mnemonic in Win32 menus; double it to show it literally.
    return text.replace("&", "&&")


class _Icon(pystray.Icon):
    """pystray builds the Win32 menu once; rebuild it on every right-click so the list is live."""

    def _on_notify(self, wparam, lparam):
        if lparam == WM_RBUTTONUP:
            self._update_menu()
        super()._on_notify(wparam, lparam)


class Tray:
    """Runs pystray on its own thread; every action is queued and executed on the Tk thread."""

    def __init__(self, app, title):
        self.app = app
        self.title = title
        self.actions = queue.Queue()
        self.running = False
        self.icon = _Icon("audio8voice", make_icon_image(64), title, menu=pystray.Menu(self._menu_items))

    def _post(self, fn):
        return lambda: self.actions.put(fn)

    def _voice_item(self, voice):
        return pystray.MenuItem(menu_label(voice.name), self._post(lambda: self._switch(voice.id)),
                                checked=lambda _item, vid=voice.id: self.app.cfg["voice"] == vid, radio=True)

    def _preset_item(self, index, preset, voices):
        voice = voices.get(preset["voice"])
        return pystray.MenuItem(menu_label(presets.label(index, preset, voice.name if voice else None)),
                                self._post(lambda: self._apply(preset["name"])),
                                checked=lambda _item: self.app.cfg["voice"] == preset["voice"]
                                and self.app.cfg["speed"] == preset["speed"], radio=True)

    def _menu_items(self):
        groups: dict[str, list] = {}
        top = []
        voices = dict(self.app.voices)  # snapshot: the Tk thread may rebuild the dict
        for voice in voices.values():
            if voice.path is None:
                top.append(self._voice_item(voice))
            else:
                groups.setdefault(voice.group, []).append(self._voice_item(voice))
        roles = [self._preset_item(i, p, voices) for i, p in enumerate(self.app.cfg["presets"])]
        items = [pystray.MenuItem("開啟主視窗", self._post(self.app.show), default=True), pystray.Menu.SEPARATOR]
        if roles:
            items += [pystray.MenuItem("角色預設（點選即切換聲音與語速）", None, enabled=False), *roles,
                      pystray.Menu.SEPARATOR]
        items += [pystray.MenuItem("點選即切換目前聲音（OpenCatVoice 同步）", None, enabled=False), *top]
        items += [pystray.MenuItem(menu_label(group), pystray.Menu(*voices)) for group, voices in groups.items()]
        items += [pystray.Menu.SEPARATOR, pystray.MenuItem("結束（API 一併關閉）", self._post(self.quit))]
        return items

    def _switch(self, voice_id):
        self._report(self.app.select_voice(voice_id))

    def _apply(self, name):
        self._report(self.app.apply_preset(name))

    def _report(self, switched):
        if not switched:
            self.notify("正在處理其他工作，或找不到這個聲音，請稍後再切換")
        elif self.app.busy:  # first use of this voice: transcription started in the background
            self.notify(self.app.result_var.get())

    def notify(self, message):
        self.icon.notify(message, self.title)

    def set_tip(self, text):
        tip = text if len(text) <= MAX_TIP else text[:MAX_TIP - 1] + "…"
        if self.icon.title != tip:
            self.icon.title = tip

    def start(self):
        self.running = True
        self.icon.run_detached()
        self.app.root.after(POLL_MS, self.drain)

    def drain(self):
        while not self.actions.empty():
            self.actions.get_nowait()()
        if self.running:
            self.app.root.after(POLL_MS, self.drain)

    def quit(self):
        self.running = False
        self.icon.stop()
        self.app.quit()
