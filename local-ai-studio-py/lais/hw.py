"""하드웨어 프로파일러 — CPU·RAM·GPU를 가볍게 측정한다 (psutil 없이도 동작)."""
import ctypes
import os
import platform
import re
import shutil
import subprocess

GB = 1024 ** 3
_cache = None


def _run(cmd, timeout=4):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def _cpu():
    logical = os.cpu_count() or 1
    physical, name, flags = None, platform.processor() or platform.machine(), ""
    sysname = platform.system()
    if sysname == "Linux":
        try:
            txt = open("/proc/cpuinfo", encoding="utf-8", errors="ignore").read()
            m = re.search(r"model name\s*:\s*(.+)", txt)
            name = m.group(1).strip() if m else name
            m = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", txt, re.M)
            flags = m.group(1) if m else ""
            pairs = set(re.findall(r"physical id\s*:\s*(\d+)\s*\n(?:.*\n)*?core id\s*:\s*(\d+)", txt))
            physical = len(pairs) or None
        except OSError:
            pass
    elif sysname == "Darwin":
        out = _run(["sysctl", "-n", "hw.physicalcpu", "machdep.cpu.brand_string"]).split("\n")
        if out and out[0].isdigit():
            physical = int(out[0])
        if len(out) > 1 and out[1]:
            name = out[1]
        flags = "neon" if platform.machine() == "arm64" else _run(["sysctl", "-n", "machdep.cpu.features"]).lower()
    elif sysname == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"])
        if out.strip().isdigit():
            physical = int(out.strip())
    flags = flags.lower()
    isa = [x for x in ("avx512f", "avx2", "avx", "fma", "neon") if x in flags.split() or (x == "neon" and "asimd" in flags)]
    return {"name": name, "logical": logical, "physical": physical or max(1, logical // 2 if logical > 4 else logical), "isa": isa}


def _ram():
    total = avail = 0
    s = platform.system()
    if s == "Linux":
        try:
            with open("/proc/meminfo") as fh:
                info = dict(l.split(":", 1) for l in fh)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
        except (OSError, KeyError, ValueError):
            pass
    elif s == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"]).strip()
        total = int(out) if out.isdigit() else 0
        avail = int(total * 0.7)
    elif s == "Windows":
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("tx", ctypes.c_ulonglong), ("ax", ctypes.c_ulonglong),
                        ("ex", ctypes.c_ulonglong)]
        ms = MS()
        ms.l = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            total, avail = ms.tp, ms.ap
    return {"total": total, "avail": avail}


def _gpus():
    out = []
    if shutil.which("nvidia-smi"):
        txt = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"])
        for line in txt.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4 and p[1].isdigit():
                out.append({"kind": "cuda", "name": p[0], "vram": int(p[1]) * 1024 ** 2, "free": int(p[2]) * 1024 ** 2, "driver": p[3]})
    return out


def probe(refresh=False):
    """하드웨어 정보를 dict로. 한 번 측정하면 캐시(RAM·VRAM 여유만 다시 잼)."""
    global _cache
    if _cache is None or refresh:
        _cache = {"os": f"{platform.system()} {platform.release()}", "arch": platform.machine(), "cpu": _cpu(), "gpus": _gpus()}
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            _cache["apple"] = True
    hw = dict(_cache)
    hw["ram"] = _ram()
    if hw["gpus"] and not refresh:
        fresh = _gpus()
        if fresh:
            hw["gpus"] = fresh
    # 모델을 얹을 수 있는 "가속 메모리" 예산
    if hw.get("apple"):  # 통합 메모리: Metal이 쓸 수 있는 한도는 대략 2/3~3/4
        t = hw["ram"]["total"]
        hw["accel"] = {"kind": "metal", "budget": int(t * (0.75 if t > 36 * GB else 0.66)), "name": hw["cpu"]["name"]}
    elif hw["gpus"]:
        g = max(hw["gpus"], key=lambda x: x["free"])
        hw["accel"] = {"kind": g["kind"], "budget": g["free"], "name": g["name"]}
    else:
        hw["accel"] = None
    return hw


def summary(hw):
    gpu = hw["accel"]["name"] + f" ({hw['accel']['budget'] / GB:.1f}GB)" if hw["accel"] else "없음 (CPU로 실행)"
    return f"{hw['cpu']['name']} · {hw['cpu']['physical']}코어/{hw['cpu']['logical']}스레드 · RAM {hw['ram']['total'] / GB:.0f}GB · GPU {gpu}"
