import os
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_core import make_gguf  # noqa: E402

DATA = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = DATA.get(self.path.rsplit("/", 1)[-1])
        if body is None:
            return self.send_error(404)
        start = 0
        m = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
        if m:
            start = int(m.group(1))
        self.send_response(206 if m else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])


class Dl(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        os.environ["LAIS_HOME"] = self.home
        src = os.path.join(self.home, "src.gguf")
        make_gguf(src, pad=3 * 1024 * 1024)
        DATA["m.gguf"] = open(src, "rb").read()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        os.environ["LAIS_HF_BASE"] = f"http://127.0.0.1:{self.srv.server_port}"

    def tearDown(self):
        self.srv.shutdown()

    def wait(self, d, f):
        for _ in range(100):
            if d.jobs[f]["state"] != "running":
                break
            time.sleep(0.05)
        return d.jobs[f]

    def test_download_and_resume(self):
        from lais import models
        d = models.Downloader()
        # 앞부분만 받아 둔 .part가 있는 상황 → 이어받기
        part = os.path.join(models.models_dir(), "m.gguf.part")
        open(part, "wb").write(DATA["m.gguf"][:1000])
        d.start("a/b", "m.gguf")
        j = self.wait(d, "m.gguf")
        self.assertEqual(j["state"], "done", j["error"])
        self.assertEqual(open(os.path.join(models.models_dir(), "m.gguf"), "rb").read(), DATA["m.gguf"])
        self.assertEqual([m["id"] for m in models.installed()], ["m.gguf"])
        self.assertTrue(models.delete("m.gguf"))

    def test_404_reports_error_and_bad_names_rejected(self):
        from lais import models
        d = models.Downloader()
        d.start("a/b", "nope.gguf")
        self.assertEqual(self.wait(d, "nope.gguf")["state"], "error")
        for repo, f in (("../x", "a.gguf"), ("a/b", "../a.gguf"), ("a/b", "a.bin")):
            with self.assertRaises(ValueError):
                d.start(repo, f)


if __name__ == "__main__":
    unittest.main()
