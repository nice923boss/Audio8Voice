"""Audio8 Voice: pick a reference voice, preview Audio8-TTS voice cloning, serve it on 127.0.0.1."""
import ctypes
import json
import logging
import queue
import threading
import time
import tkinter as tk
from concurrent.futures import Future
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import sounddevice as sd
import soundfile as sf
import uvicorn
from PIL import ImageTk

import api
import presets
import tray
from engine import Engine, change_speed, parse_speed
from recorder import RATE as RECORD_RATE
from recorder import Recorder
from voices import BUILTIN_ID, DATA_DIR, USER_DIR, Library, Voice, voice_sources

CONFIG_PATH = DATA_DIR / "config.json"
PORT = 18301
APP_TITLE = "Audio8 仿聲"
PREVIEW_TEXT = "你好，這是 Audio8 仿聲的試聽。今天天氣很好，我們一起去公園散步吧。"
FONT = ("Microsoft JhengHei UI", 10)
MIN_RECORD_SEC = 3.0
MAX_LOG_LINES = 200

log = logging.getLogger("audio8voice")


def load_config() -> dict:
    # voice_dirs: folders whose .wav files are listed; speed: GUI synthesis only (API callers pass their own);
    # presets: role presets, see presets.py
    defaults = {"voice": BUILTIN_ID, "voice_dirs": [], "speed": 1.0, "presets": []}
    try:
        cfg = {**defaults, **json.loads(CONFIG_PATH.read_text(encoding="utf-8"))}
    except FileNotFoundError:
        return defaults
    return {**cfg, "presets": presets.clean(cfg["presets"])}


def save_config(cfg: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


def describe(event: dict) -> str:
    head = f"{time.strftime('%H:%M:%S')}  {event['voice']}，{event['chars']} 字"
    if "error" in event:
        return f"{head}，失敗：{event['error']}"
    return f"{head}，音訊 {event['audio_sec']:.1f} 秒，耗時 {event['sec']:.1f} 秒"


class App:
    def __init__(self, root: tk.Tk, cfg: dict) -> None:
        self.root = root
        self.cfg = cfg
        self.events: queue.Queue = queue.Queue()
        self.engine = Engine()
        self.library = Library(voice_sources(cfg["voice_dirs"]))
        self.recorder = Recorder()
        self.voices: dict[str, Voice] = {}
        self.last_wave = None
        self.busy = False
        self.tray: tray.Tray | None = None
        self._build_ui()
        self._refresh_voices()
        self._start_server()
        self.root.after(200, self._poll)

    # ---------- UI ----------
    def _build_ui(self) -> None:
        r = self.root
        r.title(APP_TITLE)
        r.geometry("980x700")
        r.option_add("*Font", FONT)
        style = ttk.Style()
        style.configure("Treeview", rowheight=26, font=FONT)

        tk.Label(r, text="製作者：黃政文", fg="#999", font=("Microsoft JhengHei UI", 8)).pack(side="bottom", anchor="e", padx=12, pady=(0, 6))
        self.status_var = tk.StringVar()
        tk.Label(r, textvariable=self.status_var, anchor="w", fg="#555").pack(side="bottom", fill="x", padx=12)
        self.current_var = tk.StringVar()
        tk.Label(r, textvariable=self.current_var, anchor="w", font=("Microsoft JhengHei UI", 11, "bold")).pack(fill="x", padx=12, pady=(10, 4))

        role = ttk.Frame(r)
        role.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(role, text="角色預設").pack(side="left")
        self.preset_var = tk.StringVar()
        self.preset_box = ttk.Combobox(role, textvariable=self.preset_var, state="readonly", width=36)
        self.preset_box.pack(side="left", padx=8)
        self.preset_box.bind("<<ComboboxSelected>>", self._on_preset)
        ttk.Button(role, text="存成預設…", command=self._save_preset).pack(side="left")
        ttk.Button(role, text="刪除", command=self._delete_preset).pack(side="left", padx=6)
        ttk.Label(role, text="選取即切換聲音與語速；Ctrl+1～9 快速切換前 9 個", foreground="#666").pack(side="left")
        for n in range(1, 10):
            r.bind(f"<Control-Key-{n}>", lambda _e, i=n - 1: self._apply_index(i))

        body = ttk.PanedWindow(r, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=4)

        left = ttk.Frame(body)
        body.add(left, weight=1)
        tree_box = ttk.Frame(left)
        tree_box.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tree_box, show="tree", selectmode="extended")
        bar = ttk.Scrollbar(tree_box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=(6, 0))
        self.import_btn = ttk.Button(btns, text="匯入音檔…", command=self._import)
        self.import_btn.pack(side="left")
        self.record_btn = ttk.Button(btns, text="錄音", command=self._toggle_record)
        self.record_btn.pack(side="left", padx=6)
        ttk.Button(btns, text="重新整理", command=self._refresh_voices).pack(side="left")
        btns2 = ttk.Frame(left)
        btns2.pack(fill="x", pady=(6, 0))
        ttk.Button(btns2, text="設定掃描資料夾…", command=self._edit_folders).pack(side="left")
        self.delete_btn = ttk.Button(btns2, text="刪除聲音", command=self._delete_voice, state="disabled")
        self.delete_btn.pack(side="left", padx=6)
        self.tree.bind("<Delete>", lambda _e: self._delete_voice())
        tk.Label(left, text="錄音：請念一段 5～12 秒、清楚無雜音的句子", fg="#777", anchor="w").pack(fill="x", pady=(4, 0))
        tk.Label(left, text="Ctrl／Shift 點選可多選，一次刪除", fg="#777", anchor="w").pack(fill="x")

        right = ttk.Frame(body)
        body.add(right, weight=3)
        ref_box = ttk.LabelFrame(right, text="參考音")
        ref_box.pack(fill="x", padx=(10, 0))
        self.ref_info = tk.StringVar()
        tk.Label(ref_box, textvariable=self.ref_info, anchor="w", fg="#555", justify="left", wraplength=640).pack(fill="x", padx=8, pady=(4, 0))
        self.ref_text = tk.Text(ref_box, height=4, wrap="char")
        self.ref_text.pack(fill="x", padx=8, pady=4)
        ref_btns = ttk.Frame(ref_box)
        ref_btns.pack(fill="x", padx=8, pady=(0, 8))
        self.save_text_btn = ttk.Button(ref_btns, text="儲存逐字稿", command=self._save_text)
        self.save_text_btn.pack(side="left")
        self.retranscribe_btn = ttk.Button(ref_btns, text="重新轉錄", command=self._retranscribe)
        self.retranscribe_btn.pack(side="left", padx=6)
        self.play_ref_btn = ttk.Button(ref_btns, text="播放參考片段", command=self._play_ref)
        self.play_ref_btn.pack(side="left")

        syn_box = ttk.LabelFrame(right, text="合成")
        syn_box.pack(fill="both", expand=True, padx=(10, 0), pady=(8, 0))
        self.input = tk.Text(syn_box, height=7, wrap="char")
        self.input.insert("1.0", PREVIEW_TEXT)
        self.input.pack(fill="both", expand=True, padx=8, pady=(8, 4))
        spd = ttk.Frame(syn_box)
        spd.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(spd, text="語速").pack(side="left")
        self.speed_var = tk.StringVar(value=f"{self.cfg['speed']:.1f}")
        speed_box = ttk.Spinbox(spd, from_=0.5, to=2.0, increment=0.1, format="%.1f", width=5,
                                textvariable=self.speed_var, command=self._on_speed)
        speed_box.pack(side="left", padx=8)
        speed_box.bind("<Return>", self._on_speed)
        speed_box.bind("<FocusOut>", self._on_speed)
        ttk.Label(spd, text="倍（0.5～2.0，套用在這裡的合成與另存 WAV；OpenCatVoice 用它自己的語速，Video Console 用人物表的語速）",
                  foreground="#666").pack(side="left")
        syn_btns = ttk.Frame(syn_box)
        syn_btns.pack(fill="x", padx=8)
        self.synth_btn = ttk.Button(syn_btns, text="合成並播放", command=self._synthesize)
        self.synth_btn.pack(side="left")
        ttk.Button(syn_btns, text="停止播放", command=sd.stop).pack(side="left", padx=6)
        self.save_wav_btn = ttk.Button(syn_btns, text="另存 WAV…", command=self._save_wav, state="disabled")
        self.save_wav_btn.pack(side="left")
        self.result_var = tk.StringVar()
        tk.Label(syn_box, textvariable=self.result_var, anchor="w", fg="#555").pack(fill="x", padx=8, pady=(4, 8))

        log_box = ttk.LabelFrame(right, text="API 請求紀錄（OpenCatVoice 選「Audio8」時會出現在這裡）")
        log_box.pack(fill="x", padx=(10, 0), pady=(8, 0))
        self.log_text = tk.Text(log_box, height=6, state="disabled", wrap="char", fg="#333")
        self.log_text.pack(fill="x", padx=8, pady=8)

        self.action_buttons = [self.import_btn, self.record_btn, self.save_text_btn, self.retranscribe_btn, self.synth_btn,
                               self.delete_btn]

    def _append_log(self, line: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > MAX_LOG_LINES:
            self.log_text.delete("1.0", f"{lines - MAX_LOG_LINES}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ---------- background work ----------
    def _bg(self, busy_text: str, fn, on_done) -> None:
        """Run fn off the GUI thread; on_done(result) runs back on the GUI thread."""
        self.busy = True
        for b in self.action_buttons:
            b.configure(state="disabled")
        self.result_var.set(busy_text)

        def work():
            try:
                result = fn()
                self.events.put(("done", (on_done, result)))
            except Exception as exc:
                log.exception("background task failed")
                self.events.put(("error", str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def _idle(self) -> None:
        self.busy = False
        for b in self.action_buttons:
            b.configure(state="normal")
        self._show_reference()

    def _start_server(self) -> None:
        app = api.create_app(self.engine, self.library, lambda: self.cfg["voice"], lambda e: self.events.put(("request", e)),
                             get_presets=lambda: self.cfg["presets"],
                             select=lambda v, p: self._on_gui_thread(lambda: self._select_for_api(v, p)))
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
        self.server_since = time.monotonic()
        threading.Thread(target=self.server.run, daemon=True).start()

    def _update_status(self) -> None:
        if self.server.started:
            api_state = f"API：http://127.0.0.1:{PORT}"
        elif time.monotonic() - self.server_since < 5:
            api_state = "API 啟動中…"
        else:
            api_state = f"API 啟動失敗（埠 {PORT} 可能被占用，詳見 {DATA_DIR / 'app.log'}）"
        self.status_var.set(f"模型：{self.engine.status}  ·  {api_state}")

    # ---------- voices ----------
    def _refresh_voices(self, select: str | None = None) -> None:
        self.tree.delete(*self.tree.get_children())
        self.voices = {}
        groups: dict[str, str] = {}
        for v in self.library.list():
            if v.group not in groups:
                groups[v.group] = self.tree.insert("", "end", text=v.group, open=True)
            self.tree.insert(groups[v.group], "end", iid=v.id, text=v.name)
            self.voices[v.id] = v
        if select:
            self.cfg = {**self.cfg, "voice": select}
            save_config(self.cfg)
        if self.cfg["voice"] not in self.voices:
            self.cfg = {**self.cfg, "voice": BUILTIN_ID}
        self.tree.selection_set(self.cfg["voice"])
        self.tree.see(self.cfg["voice"])
        self._activate(self.voices[self.cfg["voice"]])

    def _edit_folders(self) -> None:
        """Dialog to choose which folders are scanned for reference .wav files."""
        win = tk.Toplevel(self.root)
        win.title("設定掃描資料夾")
        win.transient(self.root)
        win.grab_set()
        tk.Label(win, text=f"這些資料夾裡的 .wav 會列成參考音（不含子資料夾）。匯入與錄音的聲音存在 {USER_DIR}，固定會列出。",
                 wraplength=560, justify="left", anchor="w").pack(fill="x", padx=12, pady=(10, 4))
        box = tk.Listbox(win, height=8, width=72)
        box.pack(fill="both", expand=True, padx=12)

        def fill() -> None:
            box.delete(0, "end")
            for d in self.cfg["voice_dirs"]:
                box.insert("end", d if Path(d).is_dir() else f"{d}（找不到資料夾）")

        def save(dirs: list[str]) -> None:
            self.cfg = {**self.cfg, "voice_dirs": dirs}
            save_config(self.cfg)
            self.library.sources = voice_sources(dirs)
            self._refresh_voices()
            fill()

        def add() -> None:
            folder = filedialog.askdirectory(title="選擇放參考音 .wav 的資料夾", parent=win)
            if folder and str(Path(folder)) not in self.cfg["voice_dirs"]:
                save([*self.cfg["voice_dirs"], str(Path(folder))])

        def remove() -> None:
            sel = box.curselection()
            if sel:
                save([d for i, d in enumerate(self.cfg["voice_dirs"]) if i != sel[0]])

        btns = ttk.Frame(win)
        btns.pack(fill="x", padx=12, pady=10)
        ttk.Button(btns, text="新增資料夾…", command=add).pack(side="left")
        ttk.Button(btns, text="移除選取", command=remove).pack(side="left", padx=6)
        ttk.Button(btns, text="關閉", command=win.destroy).pack(side="right")
        fill()

    def _on_select(self, _event: object) -> None:
        sel = self.tree.selection()
        # Multi-selection is only for batch delete; a single click still switches the current voice.
        if len(sel) == 1 and sel[0] in self.voices and sel[0] != self.cfg["voice"]:
            if not self.select_voice(sel[0]):
                self.tree.selection_set(self.cfg["voice"])
        self._update_delete_btn()

    def _selected_user_voices(self) -> list[Voice]:
        return [self.voices[i] for i in self.tree.selection()
                if i in self.voices and self.library.is_user_voice(self.voices[i])]

    def _update_delete_btn(self) -> None:
        targets = [] if self.busy else self._selected_user_voices()
        self.delete_btn.configure(state="normal" if targets else "disabled",
                                  text=f"刪除聲音（{len(targets)}）" if len(targets) > 1 else "刪除聲音")

    def select_voice(self, voice_id: str) -> bool:
        """Make voice_id the current voice (GUI and API). False while another task is running."""
        if voice_id == self.cfg["voice"]:
            return True
        if self.busy or voice_id not in self.voices:
            return False
        self.cfg = {**self.cfg, "voice": voice_id}
        save_config(self.cfg)
        self.tree.selection_set(voice_id)
        self.tree.see(voice_id)
        self._activate(self.voices[voice_id])
        return True

    # ---------- role presets ----------
    def apply_preset(self, name: str) -> bool:
        """Switch to a preset's voice and speed. False while another task runs or when its voice is gone."""
        preset = presets.find(self.cfg["presets"], name)
        if preset is None or not self.select_voice(preset["voice"]):
            return False
        self._set_speed(preset["speed"])
        return True

    def _apply_index(self, index: int) -> None:
        if index < len(self.cfg["presets"]) and not self.apply_preset(self.cfg["presets"][index]["name"]):
            self.result_var.set("無法切換：正在處理其他工作，或這個角色的聲音已不存在")

    def _on_preset(self, _event: object) -> None:
        self._apply_index(self.preset_box.current())
        self._refresh_presets()

    def _refresh_presets(self) -> None:
        """Combobox labels, showing the preset that matches the current voice and speed (if any)."""
        items = self.cfg["presets"]
        labels = [presets.label(i, p, v.name if (v := self.voices.get(p["voice"])) else None) for i, p in enumerate(items)]
        self.preset_box.configure(values=labels)
        match = next((i for i, p in enumerate(items)
                      if p["voice"] == self.cfg["voice"] and p["speed"] == self.cfg["speed"]), None)
        self.preset_var.set(labels[match] if match is not None else "")

    def _save_presets(self, items: list[dict]) -> None:
        self.cfg = {**self.cfg, "presets": items}
        save_config(self.cfg)
        self._refresh_presets()

    def _save_preset(self) -> None:
        self._on_speed()
        current = next((p["name"] for p in self.cfg["presets"] if p["voice"] == self.cfg["voice"]), self._current().name)
        name = simpledialog.askstring("存成角色預設", f"把「{self._current().name}，{self.cfg['speed']:.1f} 倍」存成角色。\n"
                                      "角色名稱（同名會覆蓋）：", initialvalue=current, parent=self.root)
        if not name:
            return
        try:
            self._save_presets(presets.upsert(self.cfg["presets"], name, self.cfg["voice"], self.cfg["speed"]))
        except ValueError as exc:
            messagebox.showwarning("無法儲存", str(exc), parent=self.root)

    def _delete_preset(self) -> None:
        index = self.preset_box.current()
        if index < 0:
            messagebox.showinfo("刪除角色預設", "請先在下拉選單選一個角色", parent=self.root)
            return
        name = self.cfg["presets"][index]["name"]
        if messagebox.askyesno("刪除角色預設", f"刪除角色「{name}」？（聲音檔不受影響）", parent=self.root):
            self._save_presets(presets.remove(self.cfg["presets"], name))

    def _on_gui_thread(self, fn):
        """Run fn on the Tk thread from an API worker thread and return its result (or raise its error)."""
        fut: Future = Future()
        self.events.put(("call", (fn, fut)))
        return fut.result(timeout=10)

    def _select_for_api(self, voice_id: str | None, preset_name: str | None) -> dict:
        if preset_name:
            preset = presets.find(self.cfg["presets"], preset_name)
            if preset is None:
                raise LookupError(f"找不到角色預設：{preset_name}")
            voice_id = preset["voice"]
        if voice_id not in self.voices:
            raise LookupError(f"找不到聲音：{voice_id}")
        if not (self.apply_preset(preset_name) if preset_name else self.select_voice(voice_id)):
            raise RuntimeError("Audio8 正在處理其他工作，請稍後再切換")
        self._append_log(f"{time.strftime('%H:%M:%S')}  API 切換為：{preset_name or self._current().name}")
        return {"voice": voice_id, "voice_name": self._current().name, "speed": self.cfg["speed"], "preset": preset_name}

    def _activate(self, voice: Voice) -> None:
        self.current_var.set(f"目前聲音（OpenCatVoice 也用這個）：{voice.name}")
        self._refresh_presets()
        if voice.path is not None and not self.busy and self.library.load(voice) is None:
            self._bg("準備參考音中（Whisper 轉錄、切片、編碼，第一次約 30 秒）…",
                     lambda: self.library.prepare(voice, self.engine), lambda _ref: self.result_var.set("參考音準備完成"))
        else:
            self._show_reference()

    def _current(self) -> Voice:
        return self.voices[self.cfg["voice"]]

    def _show_reference(self) -> None:
        voice = self._current()
        ref = self.library.load(voice) if voice.path else None
        self.ref_text.delete("1.0", "end")
        if voice.path is None:
            self.ref_info.set("模型預設聲音，不需要參考音")
        elif ref is None:
            self.ref_info.set("尚未準備（轉錄失敗時可直接填寫逐字稿再按「儲存逐字稿」）")
        else:
            self.ref_info.set(f"參考片段 {ref.clip_sec:.1f} 秒（原檔 {ref.full_sec:.1f} 秒）。逐字稿要和片段念的內容一字不差，聽錯可直接修改後儲存")
            self.ref_text.insert("1.0", ref.text)
        state = "disabled" if voice.path is None or self.busy else "normal"
        for b in (self.save_text_btn, self.retranscribe_btn):
            b.configure(state=state)
        self.play_ref_btn.configure(state="normal" if ref else "disabled")
        self._update_delete_btn()

    def _save_text(self) -> None:
        voice, text = self._current(), self.ref_text.get("1.0", "end").strip()
        self._bg("儲存逐字稿中…", lambda: self.library.save_text(voice, text, self.engine),
                 lambda _ref: self.result_var.set("逐字稿已儲存"))

    def _retranscribe(self) -> None:
        voice = self._current()
        self._bg("重新轉錄中（約 30 秒）…", lambda: self.library.prepare(voice, self.engine, retranscribe=True),
                 lambda _ref: self.result_var.set("重新轉錄完成"))

    def _play_ref(self) -> None:
        ref = self.library.load(self._current())
        if ref:
            self._play(*sf.read(str(ref.clip), dtype="float32"))

    def _play(self, wave, rate: int) -> None:
        """Play from memory (nothing is written to disk); a new playback replaces the current one."""
        try:
            sd.play(wave, rate)
        except sd.PortAudioError as exc:
            log.exception("playback failed")
            self.result_var.set(f"無法播放（請檢查喇叭或耳機）：{exc}")

    # ---------- adding voices ----------
    def _ask_name(self, title: str, default: str) -> str | None:
        name = simpledialog.askstring(title, "聲音名稱：", initialvalue=default, parent=self.root)
        return name.strip() if name and name.strip() else None

    def _import(self) -> None:
        path = filedialog.askopenfilename(title="選擇參考音檔", filetypes=[
            ("音訊或影片", "*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.wma *.mp4 *.mov"), ("全部檔案", "*.*")])
        if not path:
            return
        name = self._ask_name("匯入音檔", Path(path).stem)
        if name:
            self._bg("匯入中…", lambda: self.library.import_file(Path(path), name),
                     lambda v: self._refresh_voices(select=v.id))

    def _toggle_record(self) -> None:
        if not self.recorder.recording:
            try:
                self.recorder.start()
            except Exception as exc:
                log.exception("recording failed to start")
                messagebox.showerror("無法錄音", f"找不到可用的麥克風：{exc}", parent=self.root)
                return
            for b in self.action_buttons:
                if b is not self.record_btn:
                    b.configure(state="disabled")
            self.busy = True
            return
        samples = self.recorder.stop()
        self.record_btn.configure(text="錄音")
        self._idle()
        if len(samples) / RECORD_RATE < MIN_RECORD_SEC:
            messagebox.showwarning("錄音太短", f"至少要 {MIN_RECORD_SEC:.0f} 秒，建議 5～12 秒", parent=self.root)
            return
        name = self._ask_name("儲存錄音", f"錄音_{datetime.now():%m%d_%H%M}")
        if name:
            self._bg("儲存錄音中…", lambda: self.library.save_recording(samples, RECORD_RATE, name),
                     lambda v: self._refresh_voices(select=v.id))

    def _delete_voice(self) -> None:
        targets = self._selected_user_voices()
        if self.busy or not targets:
            return
        ids = {v.id for v in targets}
        names = [v.name for v in targets]
        shown = "、".join(names[:10]) + (f" 等 {len(names)} 個" if len(names) > 10 else "")
        roles = [p["name"] for p in self.cfg["presets"] if p["voice"] in ids]
        note = f"\n\n使用這些聲音的角色預設（{'、'.join(roles)}）會保留，但會顯示「找不到聲音」。" if roles else ""
        if not messagebox.askyesno("刪除聲音", f"刪除「{shown}」？\n音檔與準備好的參考片段會一起刪除，無法復原。{note}",
                                   icon="warning", parent=self.root):
            return
        failed: list[str] = []
        for voice in targets:
            try:
                self.library.delete(voice)
            except OSError as exc:
                log.exception("delete voice failed: %s", voice.id)
                failed.append(f"{voice.name}：{exc}")
        self._refresh_voices(select=BUILTIN_ID if self.cfg["voice"] in ids else None)
        self.result_var.set(f"已刪除聲音：{len(targets) - len(failed)} 個" if len(targets) > 1
                            else f"已刪除聲音：{targets[0].name}")
        if failed:
            messagebox.showerror("刪除失敗", "以下聲音無法刪除：\n" + "\n".join(failed), parent=self.root)

    # ---------- synthesis ----------
    def _on_speed(self, _event: object = None) -> None:
        self._set_speed(parse_speed(self.speed_var.get(), self.cfg["speed"]))

    def _set_speed(self, speed: float) -> None:
        self.speed_var.set(f"{speed:.1f}")
        if speed != self.cfg["speed"]:
            self.cfg = {**self.cfg, "speed": speed}
            save_config(self.cfg)
            self._refresh_presets()

    def _synthesize(self) -> None:
        self._on_speed()  # pick up a typed value that hasn't lost focus yet
        voice, text = self._current(), self.input.get("1.0", "end").strip() or PREVIEW_TEXT
        speed = self.cfg["speed"]

        def work():
            start = time.perf_counter()
            ref = self.library.prepare(voice, self.engine) if voice.path else None
            wave = self.engine.synthesize(text, ref.codes if ref else None, ref.text if ref else "")
            return change_speed(wave, self.engine.sample_rate, speed), speed, time.perf_counter() - start

        self._bg(f"合成中（{voice.name}）…", work, self._play_result)

    def _play_result(self, result) -> None:
        wave, speed, sec = result
        rate = self.engine.sample_rate
        self.last_wave = wave
        audio_sec = len(wave) / rate
        self.result_var.set(f"音訊 {audio_sec:.1f} 秒（語速 {speed:.1f} 倍），耗時 {sec:.1f} 秒"
                            f"（RTF {sec / max(audio_sec, 0.01):.2f}）")
        self.save_wav_btn.configure(state="normal")
        self._play(wave, rate)

    def _save_wav(self) -> None:
        path = filedialog.asksaveasfilename(title="另存 WAV", defaultextension=".wav", filetypes=[("WAV", "*.wav")],
                                            initialfile=f"{self._current().name}_{datetime.now():%m%d_%H%M%S}.wav")
        if path:
            sf.write(path, self.last_wave, self.engine.sample_rate, subtype="PCM_16")
            self.result_var.set(f"已存檔：{path}")

    # ---------- event loop ----------
    def _poll(self) -> None:
        while not self.events.empty():
            kind, payload = self.events.get_nowait()
            if kind == "done":
                on_done, result = payload
                self._idle()
                on_done(result)
            elif kind == "error":
                self._idle()
                self.result_var.set(f"失敗：{payload}")
            elif kind == "request":
                self._append_log(describe(payload))
                continue
            elif kind == "call":  # API /select, see _on_gui_thread
                fn, fut = payload
                try:
                    fut.set_result(fn())
                except Exception as exc:
                    fut.set_exception(exc)
                continue
            if self.tray and self.root.state() == "withdrawn":
                self.tray.notify(self.result_var.get())
        self._update_status()
        if self.tray:
            self.tray.set_tip(f"{APP_TITLE}：{self._current().name}\n模型：{self.engine.status}")
        if self.recorder.recording:
            self.record_btn.configure(text=f"停止錄音（{self.recorder.seconds():.0f} 秒）")
        self.root.after(200, self._poll)

    # ---------- window / shutdown ----------
    def show(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def quit(self) -> None:
        if self.recorder.recording:
            self.recorder.stop()
        sd.stop()
        self.server.should_exit = True
        self.root.destroy()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    icon = ImageTk.PhotoImage(tray.make_icon_image(64))
    root.iconphoto(True, icon)
    root.withdraw()  # start in the tray
    app = App(root, load_config())
    app.tray = tray.Tray(app, APP_TITLE)
    root.protocol("WM_DELETE_WINDOW", root.withdraw)
    app.tray.start()
    root.after(1500, lambda: app.tray.notify("已在系統匣執行，右鍵圖示可切換聲音；關閉視窗不會停止 API。"))
    root.mainloop()


if __name__ == "__main__":
    main()
