"""GGUF 헤더 리더 — 모델을 로드하지 않고 메타데이터만 읽는다 (의존성 없음)."""
import os
import struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_SIZE = {k: struct.calcsize(v) for k, v in _SCALAR.items()}
_WANT_SUFFIX = ("block_count", "context_length", "embedding_length", "head_count", "head_count_kv",
                "key_length", "value_length", "expert_count", "sliding_window")


class GGUFError(Exception):
    pass


def _read(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise GGUFError("파일이 중간에 끊겼어요")
    return struct.unpack(fmt, b)[0]


def _string(f, keep=True):
    n = _read(f, "<Q")
    if n > 1 << 24:
        raise GGUFError("문자열 길이가 비정상이에요")
    if keep:
        return f.read(n).decode("utf-8", "replace")
    f.seek(n, 1)
    return None


def _value(f, t, keep=True):
    if t in _SCALAR:
        if keep:
            return _read(f, _SCALAR[t])
        f.seek(_SIZE[t], 1)
        return None
    if t == 8:
        return _string(f, keep)
    if t == 9:
        et = _read(f, "<I")
        n = _read(f, "<Q")
        if et in _SIZE:  # 숫자 배열은 한 번에 건너뜀
            f.seek(_SIZE[et] * n, 1)
        else:
            for _ in range(n):
                _value(f, et, False)
        return None
    raise GGUFError(f"알 수 없는 값 형식 {t}")


def read_meta(path):
    """모델 구조 요약 dict를 돌려준다. 실패하면 GGUFError."""
    size = os.path.getsize(path)
    with open(path, "rb", buffering=1 << 16) as f:
        if f.read(4) != b"GGUF":
            raise GGUFError("GGUF 파일이 아니에요")
        ver = _read(f, "<I")
        if ver < 2:
            raise GGUFError(f"지원하지 않는 GGUF 버전 {ver}")
        _read(f, "<Q")  # tensor_count
        kv = _read(f, "<Q")
        raw = {}
        for _ in range(kv):
            key = _string(f)
            t = _read(f, "<I")
            keep = key in ("general.architecture", "general.name", "general.file_type") or key.endswith(_WANT_SUFFIX)
            v = _value(f, t, keep)
            if keep and v is not None:
                raw[key] = v
    arch = raw.get("general.architecture", "")

    def g(suffix, default=0):
        v = raw.get(f"{arch}.{suffix}", default)
        return default if v is None else v

    layers = int(g("block_count"))
    embd = int(g("embedding_length"))
    heads = int(g("attention.head_count", 1)) or 1
    kv_heads = int(g("attention.head_count_kv", heads)) or heads
    k_len = int(g("attention.key_length", 0)) or (embd // heads if heads else 0)
    v_len = int(g("attention.value_length", 0)) or k_len
    if not layers or not embd:
        raise GGUFError("모델 구조 정보를 읽지 못했어요")
    return {
        "name": raw.get("general.name", os.path.basename(path)),
        "arch": arch, "size": size, "layers": layers, "ctx_max": int(g("context_length", 4096)) or 4096,
        "embd": embd, "heads": heads, "kv_heads": kv_heads, "k_len": k_len, "v_len": v_len,
        "experts": int(g("expert_count", 0)),
    }


def kv_bytes_per_token(meta, kv_type="f16"):
    """토큰 하나당 KV 캐시 바이트 수 (전체 레이어 합)."""
    per = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}[kv_type]
    return meta["layers"] * meta["kv_heads"] * (meta["k_len"] + meta["v_len"]) * per
