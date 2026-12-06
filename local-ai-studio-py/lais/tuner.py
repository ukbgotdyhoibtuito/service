"""자동 튜너 — 모델 구조(GGUF)와 내 하드웨어로 최적 실행 설정을 계산하고, 이유를 설명한다."""
from .gguf import kv_bytes_per_token

GB = 1024 ** 3
PROFILES = {"speed": 4096, "balanced": 8192, "long": 32768}
# 메모리 대역폭 대략값(GB/s). 생성 속도는 대역폭 ÷ 모델 크기에 가깝다 — 어디까지나 추정
_BW = {"metal": 110.0, "cuda": 300.0}


def _est_tps(size, mode, frac_gpu, hw):
    cpu_bw = 50.0 if hw["cpu"]["physical"] >= 8 else 32.0
    acc = hw["accel"]["kind"] if hw["accel"] else None
    gpu_bw = _BW.get(acc, 0)
    gb = max(size / GB, 0.1)
    # 레이어별 시간을 더해 조화 결합
    t = (frac_gpu * gb / gpu_bw if gpu_bw else 0) + ((1 - frac_gpu) * gb / cpu_bw)
    return round(0.6 / t, 1) if t else 0.0


def plan(meta, hw, profile="balanced", ctx=None, gpu_ok=True):
    notes = []
    size, layers = meta["size"], meta["layers"]
    target = ctx or PROFILES.get(profile, 8192)
    n_ctx = max(512, min(target, meta["ctx_max"]))
    if n_ctx < target and not ctx:
        notes.append(f"이 모델의 최대 컨텍스트가 {meta['ctx_max']}라서 그만큼만 써요")
    acc = hw["accel"]
    if acc and not gpu_ok:
        notes.append("설치된 엔진이 GPU 가속을 지원하지 않아 CPU로 실행해요 (install.py를 다시 실행하면 GPU용으로 설치돼요)")
        acc = None
    ram_avail = hw["ram"]["avail"] or 8 * GB
    cpu_ok_isa = bool(set(hw["cpu"]["isa"]) & {"avx2", "avx512f", "neon"}) or not hw["cpu"]["isa"]
    flash = bool(acc) or cpu_ok_isa

    def kv_total(c, t):
        return kv_bytes_per_token(meta, t) * c

    # --- KV 캐시 종류: 여유가 빠듯하면 8비트로 줄여 메모리 절약(속도 영향 거의 없음)
    pool = acc["budget"] if acc else ram_avail
    kv_type = "f16"
    if flash and kv_total(n_ctx, "f16") > 0.2 * pool:
        kv_type = "q8_0"
        notes.append("컨텍스트 메모리를 8비트로 압축해요 (품질 영향 거의 없음)")

    overhead = 0.5 * GB
    n_gpu, mode = 0, "cpu"
    if acc:
        budget = acc["budget"] * 0.92 - overhead
        c = n_ctx
        # 전부 GPU에 올릴 수 있을 때까지 컨텍스트를 줄여 본다 (전부 GPU가 훨씬 빠름)
        while size + kv_total(c, kv_type) > budget and c > max(4096, 0) and c > n_ctx // 4:
            c //= 2
        if size + kv_total(c, kv_type) <= budget:
            if c < n_ctx:
                notes.append(f"모델 전체를 GPU에 올리려고 컨텍스트를 {n_ctx} → {c}로 줄였어요")
            n_ctx, n_gpu, mode = c, -1, "gpu"
        else:
            per_layer = size * 0.95 / layers + kv_total(n_ctx, kv_type) / layers
            n = int((budget - size * 0.05) / per_layer)
            n = max(0, min(layers - 1, n))
            if n >= 2:
                n_gpu, mode = n, "hybrid"
                notes.append(f"GPU 메모리가 모자라 {layers}개 층 중 {n}개만 GPU에 올리고 나머지는 CPU가 처리해요")
            else:
                notes.append("GPU 메모리가 너무 작아 CPU로 실행해요")
    frac = 1.0 if mode == "gpu" else (n_gpu / layers if mode == "hybrid" else 0.0)

    # --- CPU 쪽 메모리 점검 (mmap이라 모자라면 디스크 스왑으로 매우 느려짐)
    def cpu_need(c):
        return size * (1 - frac) + kv_total(c, kv_type) * (1 - frac)

    fits = True
    if mode != "gpu":
        while cpu_need(n_ctx) > ram_avail * 0.9 and n_ctx > 2048:
            n_ctx //= 2
            notes.append(f"RAM이 빠듯해서 컨텍스트를 {n_ctx}로 줄였어요")
        if cpu_need(n_ctx) > ram_avail * 0.95:
            fits = False
            notes.append("RAM이 모자라 이 모델은 실행하기 어려워요 — 더 작은 모델을 추천해요")
    # Apple 통합 메모리는 GPU 예산이 곧 RAM
    if mode == "gpu" and acc and acc["kind"] == "metal" and size > ram_avail * 0.9:
        fits = False
        notes.append("메모리가 모자라 이 모델은 실행하기 어려워요")

    phys, logi = hw["cpu"]["physical"], hw["cpu"]["logical"]
    threads = min(phys, 4) if mode == "gpu" else phys
    threads_batch = logi if mode == "cpu" else phys
    low_ram = ram_avail < 8 * GB
    n_batch = 256 if low_ram else (2048 if mode == "gpu" and acc and acc["budget"] > 12 * GB else 512)
    tps = _est_tps(size, mode, frac, {"cpu": hw["cpu"], "accel": acc})
    if not fits:
        rating = "불가"
    elif mode == "gpu" or tps >= 20:
        rating = "쾌적"
    elif tps >= 8:
        rating = "보통"
    else:
        rating = "느림"
    return {
        "mode": mode, "n_gpu_layers": n_gpu, "n_ctx": n_ctx, "n_batch": n_batch, "n_ubatch": min(512, n_batch),
        "n_threads": threads, "n_threads_batch": threads_batch, "flash_attn": flash,
        "type_k": kv_type, "type_v": kv_type, "use_mmap": True, "use_mlock": False,
        "fits": fits, "rating": rating, "est_tps": tps, "notes": notes,
        "mem": {"model": size, "kv": int(kv_total(n_ctx, kv_type))},
    }


def step_down(p, meta):
    """로드에 실패했을 때 한 단계 낮춘 설정. 더 줄일 게 없으면 None."""
    q = dict(p)
    q["notes"] = list(p["notes"])
    if q["flash_attn"] and q["type_k"] != "f16":
        q["type_k"] = q["type_v"] = "f16"
        q["flash_attn"] = False
        q["notes"].append("자동 복구: flash attention과 KV 압축을 끄고 다시 시도")
    elif q["flash_attn"]:
        q["flash_attn"] = False
        q["notes"].append("자동 복구: flash attention을 끄고 다시 시도")
    elif q["n_gpu_layers"] != 0:
        cur = meta["layers"] if q["n_gpu_layers"] < 0 else q["n_gpu_layers"]
        q["n_gpu_layers"] = cur // 2 if cur >= 4 else 0
        q["mode"] = "hybrid" if q["n_gpu_layers"] else "cpu"
        q["notes"].append(f"자동 복구: GPU 층을 {q['n_gpu_layers']}개로 줄이고 다시 시도")
    elif q["n_ctx"] > 2048:
        q["n_ctx"] //= 2
        q["notes"].append(f"자동 복구: 컨텍스트를 {q['n_ctx']}로 줄이고 다시 시도")
    else:
        return None
    return q
