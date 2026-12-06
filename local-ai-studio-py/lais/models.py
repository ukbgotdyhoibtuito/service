"""모델 관리자 — 카탈로그, 설치 목록, 이어받기 다운로더, 내 PC 적합도."""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from . import gguf, store, tuner

GB = 1024 ** 3
_HERE = os.path.dirname(__file__)
OFFLINE = False
MOCK_VIRTUAL = os.environ.get("LAIS_BACKEND") == "mock"  # 모의 엔진일 때만 가짜 모델 하나 노출
_meta_cache = {}


def catalog():
    with open(os.path.join(_HERE, "catalog.json"), encoding="utf-8") as f:
        return json.load(f)


def models_dir():
    return os.path.join(store.home(), "models")


def installed():
    """설치된 GGUF 목록 (models 폴더 + 사용자가 추가한 경로)."""
    out, seen = [], set()
    paths = [os.path.join(models_dir(), f) for f in sorted(os.listdir(models_dir())) if f.endswith(".gguf")]
    paths += [p for p in store.settings()["extra_models"] if os.path.isfile(p)]
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        out.append({"id": os.path.basename(p), "path": p, "size": os.path.getsize(p),
                    "external": not p.startswith(models_dir())})
    return out


def meta_of(path):
    key = (path, os.path.getmtime(path))
    if key not in _meta_cache:
        _meta_cache[key] = gguf.read_meta(path)
    return _meta_cache[key]


def fit_for_catalog(entry, hw, gpu_ok=True):
    """카탈로그 항목이 내 PC에서 어떨지 (파일을 받기 전에 판단)."""
    meta = {"size": int(entry["gb"] * GB), "layers": entry["layers"], "ctx_max": entry["ctx_max"], "embd": 0,
            "heads": 0, "kv_heads": entry["kv_heads"], "k_len": entry["head_dim"], "v_len": entry["head_dim"]}
    p = tuner.plan(meta, hw, "balanced", gpu_ok=gpu_ok)
    return {"rating": p["rating"], "est_tps": p["est_tps"], "mode": p["mode"]}


def recommend(entries, hw, gpu_ok=True):
    """'쾌적'이면서 가장 큰 모델 하나를 추천 (없으면 '보통' 중 가장 큰 것)."""
    for want in ("쾌적", "보통"):
        c = [e for e in entries if e["fit"]["rating"] == want]
        if c:
            return max(c, key=lambda e: e["gb"])["id"]
    return None


_SAFE = re.compile(r"^[\w.\-]+$")


class Downloader:
    """이어받기를 지원하는 다운로더. 진행 상황은 jobs로 폴링."""

    def __init__(self):
        self.jobs = {}
        self._lock = threading.Lock()

    def start(self, repo, file):
        if OFFLINE:
            raise RuntimeError("오프라인 모드라 다운로드할 수 없어요")
        if ".." in repo or not re.match(r"^[\w.\-]+/[\w.\-]+$", repo) or not _SAFE.match(file) or not file.endswith(".gguf"):
            raise ValueError("저장소 또는 파일 이름이 올바르지 않아요")
        with self._lock:
            j = self.jobs.get(file)
            if j and j["state"] == "running":
                return j
            j = self.jobs[file] = {"file": file, "repo": repo, "done": 0, "total": 0, "speed": 0.0,
                                   "state": "running", "error": "", "cancel": False}
        threading.Thread(target=self._run, args=(j,), daemon=True).start()
        return j

    def cancel(self, file):
        if file in self.jobs:
            self.jobs[file]["cancel"] = True

    def snapshot(self):
        return [{k: v for k, v in j.items() if k != "cancel"} for j in self.jobs.values()]

    def _run(self, j):
        dest = os.path.join(models_dir(), j["file"])
        part = dest + ".part"
        base = os.environ.get("LAIS_HF_BASE", "https://huggingface.co")
        url = f"{base}/{j['repo']}/resolve/main/{j['file']}"
        headers = {"User-Agent": "LocalAIStudio/1.0"}
        if os.environ.get("HF_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 206:
                    total = have + int(r.headers.get("Content-Length", 0))
                else:  # 서버가 이어받기를 안 받아 주면 처음부터
                    have, total = 0, int(r.headers.get("Content-Length", 0))
                j["total"], j["done"] = total, have
                t0, b0 = time.time(), have
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        if j["cancel"]:
                            j["state"] = "cancelled"
                            return
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        j["done"] += len(chunk)
                        dt = time.time() - t0
                        if dt >= 0.5:
                            j["speed"] = (j["done"] - b0) / dt
            if total and os.path.getsize(part) != total:
                raise IOError("받은 크기가 맞지 않아요. 다시 시도하면 이어받아요")
            gguf.read_meta(part)  # 제대로 된 GGUF인지 확인
            os.replace(part, dest)
            j["state"] = "done"
        except urllib.error.HTTPError as e:
            j["state"], j["error"] = "error", f"서버 응답 {e.code} — 파일 이름을 확인하거나 HF_TOKEN이 필요할 수 있어요"
        except Exception as e:  # noqa: BLE001
            j["state"], j["error"] = "error", str(e)


def delete(file):
    p = os.path.join(models_dir(), file)
    if _SAFE.match(file) and os.path.isfile(p):
        os.remove(p)
        return True
    s = store.settings()
    ex = [x for x in s["extra_models"] if os.path.basename(x) != file]
    if len(ex) != len(s["extra_models"]):
        store.save_settings({"extra_models": ex})
        return True
    return False


def add_local(path):
    path = os.path.abspath(os.path.expanduser(path))
    gguf.read_meta(path)  # 유효성 검사 (GGUFError를 그대로 올림)
    s = store.settings()
    if path not in s["extra_models"]:
        store.save_settings({"extra_models": s["extra_models"] + [path]})
    return path
