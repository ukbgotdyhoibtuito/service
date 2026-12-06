"""설정·채팅 저장소 — JSON 파일, 원자적 쓰기."""
import json
import os
import re
import sys
import threading
import time
import uuid

_lock = threading.RLock()


def home():
    p = os.environ.get("LAIS_HOME")
    if not p:
        base = os.environ.get("APPDATA") if sys.platform == "win32" else os.path.expanduser("~")
        p = os.path.join(base or ".", "LocalAIStudio" if sys.platform == "win32" else ".local-ai-studio")
    for sub in ("", "models", "chats"):
        os.makedirs(os.path.join(p, sub), exist_ok=True)
    return p


def _path(*a):
    return os.path.join(home(), *a)


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


DEFAULTS = {"profile": "balanced", "system": "", "temperature": 0.7, "top_p": 0.9, "max_tokens": 2048,
            "last_model": "", "extra_models": [], "bench": {}}


def settings():
    with _lock:
        try:
            with open(_path("settings.json"), encoding="utf-8") as f:
                return {**DEFAULTS, **json.load(f)}
        except (OSError, ValueError):
            return dict(DEFAULTS)


def save_settings(patch):
    with _lock:
        s = settings()
        s.update({k: v for k, v in patch.items() if k in DEFAULTS})
        _write(_path("settings.json"), s)
        return s


_ID = re.compile(r"^[a-f0-9]{12}$")


def chat_list():
    out = []
    with _lock:
        for fn in os.listdir(_path("chats")):
            if fn.endswith(".json"):
                try:
                    with open(_path("chats", fn), encoding="utf-8") as f:
                        c = json.load(f)
                    out.append({"id": c["id"], "title": c.get("title", "새 채팅"), "updated": c.get("updated", 0)})
                except (OSError, ValueError, KeyError):
                    pass
    return sorted(out, key=lambda c: -c["updated"])


def chat_get(cid):
    if not _ID.match(cid or ""):
        return None
    try:
        with open(_path("chats", cid + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def chat_put(cid, data):
    cid = cid if _ID.match(cid or "") else uuid.uuid4().hex[:12]
    c = {"id": cid, "title": str(data.get("title") or "새 채팅")[:80], "messages": data.get("messages", []), "updated": time.time()}
    with _lock:
        _write(_path("chats", cid + ".json"), c)
    return c


def chat_delete(cid):
    if _ID.match(cid or ""):
        try:
            os.remove(_path("chats", cid + ".json"))
        except OSError:
            pass
