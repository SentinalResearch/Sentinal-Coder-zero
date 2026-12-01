"""Full machine + project check.

Run:  source scripts/env.sh && python scripts/check_env.py
Saves a JSON report to <data>/runs/env_report.json (used in the paper's hardware section).
Exit code 1 if any required check fails.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "", required: bool = True) -> None:
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail, "required": required})
    mark = "OK  " if ok else ("FAIL" if required else "WARN")
    print(f"[{mark}] {name:28s} {detail}")


def meminfo_gb(key: str) -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024**2       # kB -> GB
    return 0.0


def driver_cuda_version() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    return m.group(1) if m else None


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split(".")[:2])


def bench_matmul(device, dtype, n: int = 8192, iters: int = 20) -> float:
    import torch
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(3):                       # warm-up: kernel choice, clock ramp
        a @ b
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize(device)           # GPU is async; wait before stopping the clock
    return 2 * n**3 * iters / (time.perf_counter() - t0) / 1e12


def main() -> int:
    report: dict = {"host": platform.node(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ---------------- Python environment
    print("== Python environment")
    in_venv = sys.prefix != sys.base_prefix
    check("python 3.12", sys.version_info[:2] == (3, 12), platform.python_version())
    check("project venv active", in_venv and ".venv" in sys.prefix, sys.prefix)
    conda = os.environ.get("CONDA_DEFAULT_ENV")
    check("conda not active", conda is None, f"CONDA_DEFAULT_ENV={conda}", required=False)
    report["python"] = platform.python_version()

    # ---------------- Paths and drives
    print("\n== Paths and drives")
    from sentinal import paths
    data_mounted = os.path.ismount(paths.DATA_ROOT)
    check("data drive mounted", data_mounted, str(paths.DATA_ROOT))
    if paths.DATA_ROOT.exists():
        paths.ensure()
        free = paths.free_gb(paths.DATA_ROOT)
        check("data drive free space", free > 500, f"{free:.0f} GB free")
        probe = paths.DATA_ROOT / ".write_test"
        try:
            probe.write_text("ok")
            probe.unlink()
            check("data drive writable", True)
        except OSError as e:
            check("data drive writable", False, str(e))
        report["data_free_gb"] = round(free)
    for var in ["HF_HOME", "WANDB_DIR", "TRITON_CACHE_DIR"]:
        val = os.environ.get(var, "")
        check(f"{var} on data drive", val.startswith(str(paths.DATA_ROOT)),
              val or "not set (source scripts/env.sh)")

    # ---------------- Memory
    print("\n== Memory")
    ram, swap = meminfo_gb("MemTotal"), meminfo_gb("SwapTotal")
    check("RAM", ram > 28, f"{ram:.1f} GB")
    check("swap", swap >= 16, f"{swap:.1f} GB", required=False)
    report.update(ram_gb=round(ram, 1), swap_gb=round(swap, 1))

    # ---------------- CUDA / GPUs
    print("\n== CUDA and GPUs")
    try:
        import torch
    except ImportError:
        check("torch import", False, "torch not installed (run: uv sync --extra dev --extra data)")
        return finish(report)

    drv = driver_cuda_version()
    wheel = torch.version.cuda
    check("torch CUDA build", wheel is not None, f"torch {torch.__version__}, CUDA {wheel}")
    if drv and wheel:
        check("wheel CUDA <= driver CUDA", version_tuple(wheel) <= version_tuple(drv),
              f"wheel {wheel} vs driver supports {drv}")
    report.update(torch=torch.__version__, torch_cuda=wheel, driver_cuda=drv)

    if not torch.cuda.is_available():
        check("CUDA available", False, "driver missing or CPU-only torch")
        return finish(report)

    n_gpu = torch.cuda.device_count()
    check("2 GPUs visible", n_gpu == 2, f"{n_gpu} found")
    report["gpus"] = []
    for i in range(n_gpu):
        dev = torch.device(f"cuda:{i}")
        p = torch.cuda.get_device_properties(dev)
        info = {"name": p.name, "compute": f"{p.major}.{p.minor}",
                "mem_gb": round(p.total_memory / 1024**3, 1)}
        try:
            info["bf16_tflops"] = round(bench_matmul(dev, torch.bfloat16), 1)
            info["fp16_tflops"] = round(bench_matmul(dev, torch.float16), 1)
            check(f"cuda:{i} matmul", True,
                  f"{p.name} cc{info['compute']} {info['mem_gb']}GB | "
                  f"BF16 {info['bf16_tflops']} TFLOPS, FP16 {info['fp16_tflops']} TFLOPS")
        except RuntimeError as e:            # typical: wheel has no kernels for this GPU
            check(f"cuda:{i} matmul", False, str(e)[:120])
        report["gpus"].append(info)
        torch.cuda.empty_cache()

    nccl = torch.distributed.is_available() and torch.distributed.is_nccl_available()
    check("NCCL (multi-GPU)", nccl)

    # ---------------- Tools
    print("\n== Tools")
    netrc = Path.home() / ".netrc"
    wandb_ok = bool(os.environ.get("WANDB_API_KEY")) or (
        netrc.exists() and "api.wandb.ai" in netrc.read_text())
    check("wandb logged in", wandb_ok, "run: wandb login", required=False)
    for mod in ["safetensors", "tokenizers", "huggingface_hub", "yaml", "transformers", "pytest"]:
        try:
            __import__(mod)
            check(f"import {mod}", True)
        except ImportError:
            check(f"import {mod}", False, "missing")

    return finish(report)


def finish(report: dict) -> int:
    from sentinal import paths
    report["checks"] = RESULTS
    if paths.DATA_ROOT.exists():
        out = paths.RUNS / "env_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"\nreport saved: {out}")
    failed = [r["name"] for r in RESULTS if r["required"] and not r["ok"]]
    print("RESULT:", "OK" if not failed else f"FAILED -> {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
