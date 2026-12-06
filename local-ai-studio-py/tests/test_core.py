import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lais import gguf, hw, tuner  # noqa: E402

GB = 1024 ** 3


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, arch="llama", layers=32, embd=4096, heads=32, kv_heads=8, ctx=8192, pad=0):
    """시험용 합성 GGUF (문자열 배열 포함, 헤더만)."""
    kvs = [("general.architecture", 8, _s(arch)), ("general.name", 8, _s("테스트-7B")),
           (f"{arch}.block_count", 4, struct.pack("<I", layers)),
           (f"{arch}.context_length", 4, struct.pack("<I", ctx)),
           (f"{arch}.embedding_length", 4, struct.pack("<I", embd)),
           (f"{arch}.attention.head_count", 4, struct.pack("<I", heads)),
           (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", kv_heads)),
           ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + _s("a") + _s("bb") + _s("ccc")),
           ("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 4) + struct.pack("<4f", 1, 2, 3, 4))]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, t, v in kvs:
            f.write(_s(k) + struct.pack("<I", t) + v)
        f.write(b"\0" * pad)


def fake_hw(vram=0, ram=16, cores=8, kind="cuda", apple=False):
    h = {"cpu": {"name": "T", "logical": cores * 2, "physical": cores, "isa": ["avx2"]},
         "ram": {"total": ram * GB, "avail": int(ram * GB * 0.8)}, "gpus": [], "accel": None}
    if vram:
        h["accel"] = {"kind": kind, "budget": int(vram * GB), "name": "G"}
    return h


class Core(unittest.TestCase):
    def test_gguf_parse(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            make_gguf(p, pad=1000)
            m = gguf.read_meta(p)
            self.assertEqual((m["layers"], m["embd"], m["kv_heads"], m["k_len"], m["ctx_max"]), (32, 4096, 8, 128, 8192))
            self.assertEqual(m["name"], "테스트-7B")
            # 32층 * 8헤드 * (128+128) * 2바이트 = 128KB/토큰
            self.assertEqual(gguf.kv_bytes_per_token(m), 32 * 8 * 256 * 2)

    def test_gguf_rejects_garbage(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.gguf")
            open(p, "wb").write(b"NOPE" + b"\0" * 64)
            with self.assertRaises(gguf.GGUFError):
                gguf.read_meta(p)

    def test_hw_probe(self):
        h = hw.probe()
        self.assertGreaterEqual(h["cpu"]["logical"], h["cpu"]["physical"] >= 1 and 1)
        self.assertGreater(h["ram"]["total"], 0)
        self.assertIn("RAM", hw.summary(h))

    def _meta(self, size_gb, layers=32):
        return {"size": int(size_gb * GB), "layers": layers, "ctx_max": 32768, "embd": 4096, "heads": 32,
                "kv_heads": 8, "k_len": 128, "v_len": 128}

    def test_full_gpu(self):
        p = tuner.plan(self._meta(4.5), fake_hw(vram=12), "balanced")
        self.assertEqual((p["mode"], p["n_gpu_layers"], p["rating"]), ("gpu", -1, "쾌적"))
        self.assertEqual(p["n_ctx"], 8192)

    def test_hybrid_when_vram_small(self):
        p = tuner.plan(self._meta(9), fake_hw(vram=6, ram=32), "balanced")
        self.assertEqual(p["mode"], "hybrid")
        self.assertTrue(2 <= p["n_gpu_layers"] < 32)

    def test_shrinks_ctx_for_full_gpu(self):
        p = tuner.plan(self._meta(6), fake_hw(vram=8), "balanced")
        self.assertEqual(p["mode"], "gpu")
        self.assertEqual(p["n_ctx"], 4096)

    def test_cpu_only_and_unfit(self):
        p = tuner.plan(self._meta(4.5), fake_hw(ram=16), "balanced")
        self.assertEqual(p["mode"], "cpu")
        self.assertEqual(p["n_threads"], 8)
        self.assertTrue(p["fits"])
        bad = tuner.plan(self._meta(30), fake_hw(ram=8), "balanced")
        self.assertFalse(bad["fits"])
        self.assertEqual(bad["rating"], "불가")

    def test_no_gpu_backend_falls_back(self):
        p = tuner.plan(self._meta(4.5), fake_hw(vram=12), gpu_ok=False)
        self.assertEqual(p["mode"], "cpu")

    def test_step_down_ladder_terminates(self):
        m = self._meta(4.5)
        p = tuner.plan(m, fake_hw(vram=12))
        seen = 0
        while p and seen < 20:
            p = tuner.step_down(p, m)
            seen += 1
        self.assertIsNone(p)
        self.assertLess(seen, 20)


if __name__ == "__main__":
    unittest.main()
