"""로컬 서버 — 표준 라이브러리만 사용. 127.0.0.1 전용, SSE 스트리밍, OpenAI 호환 /v1/*."""
import json
import os
import socket
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import gguf, models, store, tuner
from .engine import engine

UI = os.path.join(os.path.dirname(__file__), "ui", "index.html")
downloader = models.Downloader()
_bad = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _installed_view():
    s = store.settings()
    out = []
    for m in models.installed():
        v = dict(m)
        try:
            meta = models.meta_of(m["path"])
            p = tuner.plan(meta, engine.hw, s["profile"], gpu_ok=engine.backend["gpu"])
            v.update(name=meta["name"], layers=meta["layers"], ctx_max=meta["ctx_max"], rating=p["rating"], est_tps=p["est_tps"])
        except gguf.GGUFError as e:
            v.update(name=m["id"], rating="불가", error=str(e))
        v["bench"] = s["bench"].get(m["id"])
        out.append(v)
    if models.MOCK_VIRTUAL and not out:
        out.append({"id": "mock-model.gguf", "path": "mock", "size": 1 << 30, "name": "Mock 모델", "rating": "쾌적", "est_tps": 99})
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LocalAIStudio"

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, *a):
        pass

    # ---- 공통
    def _host_ok(self):
        h = (self.headers.get("Host") or "").lower()
        port = self.server.server_address[1]
        if h not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return False
        o = self.headers.get("Origin")
        return not o or o in (f"http://127.0.0.1:{port}", f"http://localhost:{port}") or self.command == "GET"

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 32 * 1024 * 1024:
            raise ValueError("요청이 너무 커요")
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()) + b"\n\n")
        self.wfile.flush()

    def _dispatch(self):
        if not self._host_ok():
            return self._json({"error": "허용되지 않은 요청이에요"}, 403)
        try:
            return self._route()
        except _bad:
            pass
        except (ValueError, gguf.GGUFError, RuntimeError) as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"내부 오류: {e}"}, 500)

    do_GET = do_POST = do_PUT = do_DELETE = _dispatch

    # ---- 라우팅
    def _route(self):
        path, m = self.path.split("?")[0], self.command
        if m == "GET" and path in ("/", "/index.html"):
            b = open(UI, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(b)
        if m == "GET" and path == "/api/state":
            return self._json({"engine": engine.status(), "installed": _installed_view(), "settings": store.settings(),
                               "downloads": downloader.snapshot(), "hw": engine.hw, "offline": models.OFFLINE})
        if m == "GET" and path == "/api/catalog":
            es = models.catalog()
            have = {x["id"] for x in models.installed()}
            for e in es:
                e["fit"] = models.fit_for_catalog(e, engine.hw, engine.backend["gpu"])
                e["installed"] = e["file"] in have
            return self._json({"models": es, "recommended": models.recommend(es, engine.hw)})
        if m == "POST" and path == "/api/settings":
            return self._json(store.save_settings(self._body()))
        if m == "POST" and path == "/api/models/download":
            b = self._body()
            return self._json({"job": {k: v for k, v in downloader.start(b.get("repo", ""), b.get("file", "")).items() if k != "cancel"}})
        if m == "POST" and path == "/api/models/cancel":
            downloader.cancel(self._body().get("file", ""))
            return self._json({"ok": True})
        if m == "POST" and path == "/api/models/delete":
            return self._json({"ok": models.delete(self._body().get("file", ""))})
        if m == "POST" and path == "/api/models/add":
            return self._json({"path": models.add_local(self._body().get("path", ""))})
        if m == "POST" and path == "/api/load":
            b = self._body()
            target = next((x for x in _installed_view() if x["id"] == b.get("model")), None)
            if not target:
                raise ValueError("설치된 모델을 찾지 못했어요")
            engine.load(target["path"], b.get("profile"))
            return self._json({"ok": True})
        if m == "POST" and path == "/api/unload":
            engine.unload()
            return self._json({"ok": True})
        if m == "POST" and path == "/api/stop":
            engine.stop()
            return self._json({"ok": True})
        if m == "POST" and path == "/api/chat":
            return self._chat(self._body())
        if m == "GET" and path == "/api/chats":
            return self._json({"chats": store.chat_list()})
        if path.startswith("/api/chats/"):
            cid = path.rsplit("/", 1)[-1]
            if m == "GET":
                c = store.chat_get(cid)
                return self._json(c or {"error": "없는 채팅이에요"}, 200 if c else 404)
            if m == "PUT":
                return self._json(store.chat_put(cid, self._body()))
            if m == "DELETE":
                store.chat_delete(cid)
                return self._json({"ok": True})
        if path == "/v1/models" and m == "GET":
            return self._json({"object": "list", "data": [{"id": x["id"], "object": "model", "owned_by": "local"} for x in _installed_view()]})
        if path == "/v1/chat/completions" and m == "POST":
            return self._openai(self._body())
        self._json({"error": "없는 주소예요"}, 404)

    def _params(self, b):
        s = store.settings()
        msgs = [{"role": x["role"], "content": x["content"]} for x in b.get("messages", []) if x.get("role") in ("system", "user", "assistant")]
        if not msgs:
            raise ValueError("메시지가 비어 있어요")
        if s["system"] and msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": s["system"]})
        return msgs, dict(temperature=b.get("temperature", s["temperature"]), top_p=b.get("top_p", s["top_p"]),
                          max_tokens=b.get("max_tokens", s["max_tokens"]))

    def _chat(self, b):
        msgs, kw = self._params(b)
        if engine.state != "ready":
            raise RuntimeError("모델이 준비되지 않았어요. 먼저 모델을 불러오세요")
        self._sse_start()
        gen = engine.stream(msgs, **kw)
        try:
            for ev in gen:
                self._sse(ev)
        except _bad:
            engine.stop()  # 창을 닫거나 연결이 끊기면 생성도 즉시 멈춤
        finally:
            gen.close()

    def _openai(self, b):
        msgs, kw = self._params(b)
        if engine.state != "ready":
            raise RuntimeError("모델이 준비되지 않았어요")
        cid, now, model = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time()), engine.model
        head = {"id": cid, "created": now, "model": model}
        if b.get("stream"):
            self._sse_start()
            gen = engine.stream(msgs, **kw)
            try:
                for ev in gen:
                    if "delta" in ev:
                        self._sse({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}]})
                self._sse({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                self._sse(b"[DONE]")
            except _bad:
                engine.stop()
            finally:
                gen.close()
            return
        text, stats = "", {}
        for ev in engine.stream(msgs, **kw):
            text += ev.get("delta", "")
            stats = ev.get("stats", stats)
        self._json({**head, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": stats.get("tokens", 0)}})


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # 클라이언트가 먼저 끊은 연결은 조용히 무시
        import sys
        if not isinstance(sys.exc_info()[1], _bad):
            super().handle_error(request, client_address)


def make_server(port=0):
    return _Server(("127.0.0.1", port), Handler)
