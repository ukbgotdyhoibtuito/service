import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest

os.environ["LAIS_HOME"] = tempfile.mkdtemp()
os.environ["LAIS_BACKEND"] = "mock"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lais import server  # noqa: E402


class Srv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = server.make_server(0)
        cls.port = cls.s.server_address[1]
        threading.Thread(target=cls.s.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.s.shutdown()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Content-Type": "application/json", **(headers or {})}
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        return r.status, r.read()

    def jreq(self, *a, **k):
        st, b = self.req(*a, **k)
        return st, json.loads(b)

    def test_flow(self):
        st, b = self.req("GET", "/")
        self.assertEqual(st, 200)
        st, state = self.jreq("GET", "/api/state")
        self.assertEqual(state["engine"]["state"], "idle")
        self.assertEqual(state["installed"][0]["id"], "mock-model.gguf")
        # 채팅은 모델 없이는 거절
        st, e = self.jreq("POST", "/api/chat", {"messages": [{"role": "user", "content": "안녕"}]})
        self.assertEqual(st, 400)
        self.assertEqual(self.jreq("POST", "/api/load", {"model": "mock-model.gguf"})[0], 200)
        for _ in range(60):
            if self.jreq("GET", "/api/state")[1]["engine"]["state"] == "ready":
                break
            time.sleep(0.1)
        self.assertEqual(self.jreq("GET", "/api/state")[1]["engine"]["state"], "ready")
        # SSE 스트리밍
        st, raw = self.req("POST", "/api/chat", {"messages": [{"role": "user", "content": "안녕"}]})
        evs = [json.loads(l[6:]) for l in raw.decode().split("\n\n") if l.startswith("data: ")]
        self.assertEqual(st, 200)
        self.assertIn("안녕", "".join(e.get("delta", "") for e in evs))
        self.assertTrue(evs[-1]["done"])
        # OpenAI 호환 (비스트리밍)
        st, o = self.jreq("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("hi", o["choices"][0]["message"]["content"])
        # 채팅 저장
        st, c = self.jreq("PUT", "/api/chats/new", {"title": "t", "messages": [{"role": "user", "content": "a"}]})
        self.assertEqual(self.jreq("GET", "/api/chats/" + c["id"])[1]["title"], "t")
        self.assertEqual(self.jreq("GET", "/api/chats")[1]["chats"][0]["id"], c["id"])
        self.jreq("DELETE", "/api/chats/" + c["id"])
        self.assertEqual(self.jreq("GET", "/api/chats")[1]["chats"], [])

    def test_security(self):
        self.assertEqual(self.req("GET", "/api/state", headers={"Host": "evil.com"})[0], 403)  # DNS 리바인딩
        self.assertEqual(self.req("POST", "/api/stop", {}, {"Origin": "http://evil.com"})[0], 403)  # 다른 사이트의 요청
        self.assertEqual(self.req("GET", "/api/chats/../../etc/passwd")[0], 404)
        self.assertEqual(self.jreq("GET", "/api/catalog")[1]["models"][0]["fit"]["rating"] in ("쾌적", "보통", "느림", "불가"), True)


if __name__ == "__main__":
    unittest.main()
