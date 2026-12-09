"""Role presets: a name bound to a voice and a speed, switched in one click (window, tray, Ctrl+1..9, API).

Stored as a list in data/config.json under "presets"; every function returns a new list."""

from engine import parse_speed

MAX_PRESETS = 30
MAX_NAME = 40


def clean(raw: object) -> list[dict]:
    """Presets read from the config file, dropping anything malformed or duplicated."""
    out: list[dict] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("voice"), str):
            continue
        name = str(item.get("name") or "").strip()[:MAX_NAME]
        if name and find(out, name) is None:
            out.append({"name": name, "voice": item["voice"], "speed": parse_speed(str(item.get("speed", 1.0)), 1.0)})
    return out[:MAX_PRESETS]


def find(presets: list[dict], name: str) -> dict | None:
    return next((p for p in presets if p["name"] == name), None)


def upsert(presets: list[dict], name: str, voice: str, speed: float) -> list[dict]:
    """Add a preset, or replace the one with the same name in place."""
    name = name.strip()[:MAX_NAME]
    if not name:
        raise ValueError("角色名稱不能是空的")
    item = {"name": name, "voice": voice, "speed": parse_speed(str(speed), 1.0)}
    if find(presets, name):
        return [item if p["name"] == name else p for p in presets]
    if len(presets) >= MAX_PRESETS:
        raise ValueError(f"角色預設最多 {MAX_PRESETS} 個")
    return [*presets, item]


def remove(presets: list[dict], name: str) -> list[dict]:
    return [p for p in presets if p["name"] != name]


def label(index: int, preset: dict, voice_name: str | None) -> str:
    """'1. 旁白（小雨，1.0 倍）'; the number is the Ctrl+number shortcut for the first nine."""
    head = f"{index + 1}. " if index < 9 else ""
    return f"{head}{preset['name']}（{voice_name or '找不到聲音'}，{preset['speed']:.1f} 倍）"
