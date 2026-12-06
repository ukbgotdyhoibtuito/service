"""추론 엔진 — 튜너 설정으로 모델을 올리고(실패 시 자동 복구), 토큰을 스트리밍한다.

추론 커널은 llama-cpp-python(llama.cpp). `LAIS_BACKEND=mock`이면 모델 없이 UI·서버를 시험하는 모의 엔진.
"""
import os
import threading
import time

from . import hw as hwmod
from . import models, store, tuner

MOCK = os.environ.get("LAIS_BACKEND") == "mock"


def backend_info():
    if MOCK:
        return {"available": True, "gpu": False, "name": "mock", "version": "mock"}
    try:
        import llama_cpp
        return {"available": True, "gpu": bool(llama_cpp.llama_supports_gpu_offload()), "name": "llama.cpp",
                "version": getattr(llama_cpp, "__version__", "?")}
    except Exception as e:  # noqa: BLE001
        return {"available": False, "gpu": False, "name": "llama.cpp", "version": "", "error": str(e)}


class _MockLLM:
    def __init__(self, n_ctx):
        self.n_ctx = n_ctx

    def tokenize(self, b, add_bos=False):
        return list(range(max(1, len(b) // 3)))

    def create_chat_completion(self, messages, stream=True, max_tokens=64, **_):
        last = messages[-1]["content"]
        text = f"(모의 엔진) 받은 말: {last}\n\n실제 모델을 설치하면 여기에 진짜 답이 나와요. `코드`도 **굵게**도 잘 보이는지 확인해 보세요."
        for w in text.split(" ")[:max_tokens]:
            time.sleep(0.015)
            yield {"choices": [{"delta": {"content": w + " "}}]}


class Engine:
    def __init__(self):
        self.llm = None
        self.state = "idle"  # idle | loading | ready | error
        self.model = ""
        self.plan = None
        self.log = []
        self.error = ""
        self.load_s = 0.0
        self.meta = None
        self.hw = hwmod.probe()
        self.backend = backend_info()
        self._gen = threading.Lock()
        self._stop = threading.Event()
        self._load_lock = threading.Lock()

    # ---- 상태
    def status(self):
        return {"state": self.state, "model": self.model, "plan": self.plan, "log": self.log, "error": self.error,
                "load_s": round(self.load_s, 1), "backend": self.backend, "hw": hwmod.summary(self.hw)}

    # ---- 로드
    def load(self, path, profile=None):
        with self._load_lock:
            if self.state == "loading":
                raise RuntimeError("이미 불러오는 중이에요")
            self.state, self.error, self.log, self.model = "loading", "", [], os.path.basename(path)
        threading.Thread(target=self._load_worker, args=(path, profile or store.settings()["profile"]), daemon=True).start()

    def _load_worker(self, path, profile):
        t0 = time.time()
        try:
            self._unload_now()
            self.hw = hwmod.probe()  # RAM·VRAM 여유는 매번 새로 잼
            if MOCK and not os.path.isfile(path):
                meta = {"name": "mock", "size": 1 << 30, "layers": 24, "ctx_max": 8192, "embd": 2048, "heads": 16,
                        "kv_heads": 4, "k_len": 128, "v_len": 128}
            else:
                meta = models.meta_of(path)
            self.meta = meta
            p = tuner.plan(meta, self.hw, profile, gpu_ok=self.backend["gpu"])
            self.log = list(p["notes"])
            if not p["fits"]:
                self.log.append("메모리가 부족할 수 있지만 그래도 시도해요")
            while True:
                self.plan = p
                try:
                    self.llm = self._create(path, p)
                    break
                except Exception as e:  # noqa: BLE001
                    self.log.append(f"불러오기 실패: {str(e)[:120]}")
                    p = tuner.step_down(p, meta)
                    if p is None:
                        raise RuntimeError("모든 설정으로 시도했지만 불러오지 못했어요. 메모리가 모자랄 수 있어요") from e
                    self.log.append(p["notes"][-1])
            self._warm()
            self.load_s = time.time() - t0
            self.state = "ready"
            store.save_settings({"last_model": os.path.basename(path)})
        except Exception as e:  # noqa: BLE001
            self.state, self.error, self.llm = "error", str(e), None

    def _create(self, path, p):
        if MOCK:
            time.sleep(0.4)
            return _MockLLM(p["n_ctx"])
        import llama_cpp
        kw = dict(model_path=path, n_ctx=p["n_ctx"], n_gpu_layers=p["n_gpu_layers"], n_threads=p["n_threads"],
                  n_threads_batch=p["n_threads_batch"], n_batch=p["n_batch"], n_ubatch=p["n_ubatch"],
                  flash_attn=p["flash_attn"], use_mmap=p["use_mmap"], use_mlock=p["use_mlock"], verbose=False)
        if p["type_k"] == "q8_0":
            kw["type_k"] = kw["type_v"] = llama_cpp.GGML_TYPE_Q8_0
        return llama_cpp.Llama(**kw)

    def _warm(self):
        """첫 질문이 느리지 않도록 가중치를 메모리로 끌어오고 커널을 예열."""
        try:
            for _ in self.llm.create_chat_completion([{"role": "user", "content": "hi"}], stream=True, max_tokens=1):
                pass
        except Exception:  # noqa: BLE001
            pass

    def _unload_now(self):
        self.stop()
        with self._gen:
            self.llm = None
        import gc
        gc.collect()

    def unload(self):
        self._unload_now()
        self.state, self.model, self.plan = "idle", "", None

    # ---- 생성
    def stop(self):
        self._stop.set()

    def _fit(self, messages, max_tokens):
        """컨텍스트에 안 들어가면 시스템 메시지는 남기고 오래된 대화부터 뺀다."""
        limit = self.plan["n_ctx"] - max_tokens - 32
        cost = lambda m: len(self.llm.tokenize(str(m.get("content", "")).encode("utf-8", "ignore"), add_bos=False)) + 8  # noqa: E731
        system = [m for m in messages if m["role"] == "system"][:1]
        rest = [m for m in messages if m not in system]
        total = sum(cost(m) for m in system + rest)
        dropped = 0
        while total > limit and len(rest) > 1:
            total -= cost(rest.pop(0))
            dropped += 1
        return system + rest, dropped

    def stream(self, messages, temperature=0.7, top_p=0.9, max_tokens=2048):
        """{'delta': 글자} 를 계속 내보내고 마지막에 {'done': True, 'stats': {...}}."""
        if self.state != "ready" or self.llm is None:
            raise RuntimeError("모델이 준비되지 않았어요")
        max_tokens = max(1, min(int(max_tokens), self.plan["n_ctx"] // 2))
        with self._gen:
            self._stop.clear()
            msgs, dropped = self._fit(messages, max_tokens)
            t0, first, n = time.time(), None, 0
            for ch in self.llm.create_chat_completion(messages=msgs, stream=True, temperature=float(temperature),
                                                      top_p=float(top_p), max_tokens=max_tokens):
                if self._stop.is_set():
                    break
                piece = ch["choices"][0]["delta"].get("content")
                if piece:
                    if first is None:
                        first = time.time()
                    n += 1
                    yield {"delta": piece}
            end = time.time()
            tps = round((n - 1) / (end - first), 1) if first and n > 1 and end > first else 0.0
            if tps and not MOCK:
                b = store.settings()["bench"]
                b[self.model] = tps
                store.save_settings({"bench": b})
            yield {"done": True, "stats": {"tokens": n, "tps": tps, "ttft": round((first or end) - t0, 2),
                                           "dropped": dropped, "stopped": self._stop.is_set()}}


engine = Engine()
