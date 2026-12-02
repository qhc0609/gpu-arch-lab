#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiments.py —— 在任意 PyTorch+CUDA 机器上跑完第 04 篇的全部实验（实测平台：魔搭 DSW · NVIDIA A10）。

产出：
  results/results.json     正文所有数字的唯一来源
  results/*.csv            每个实验的原始表
  figs/fig04_*.png         文章配图

运行：
  python run_experiments.py
"""

import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working/07_memory"))
RES = OUT / "results"
FIGS = OUT / "figs"
RES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

CUDA_SRC = (ROOT / "kernels.cu").read_text(encoding="utf-8")
CPP_DECLS = r"""
#include <torch/extension.h>
void copy_run(torch::Tensor x, torch::Tensor y, int stride);
void read_run(torch::Tensor x, torch::Tensor out, int iters);
void ldg_run(torch::Tensor x, torch::Tensor y);
void bank_run(torch::Tensor out, int iters, bool padded);
void reg_run(torch::Tensor x, torch::Tensor out);
void local_run(torch::Tensor x, torch::Tensor out);
void set_const(torch::Tensor t);
void const_run(torch::Tensor out, int idx, bool use_const, torch::Tensor g);
void chase_run(torch::Tensor next, torch::Tensor out, int steps);
void transpose_run(torch::Tensor in, torch::Tensor out, int variant);
"""


def bench(fn, warmup=3, iters=20):
    """Return (min_ms, median_ms). Min is the number we quote."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end))
    return min(ts), statistics.median(ts)


def gbps(nbytes, ms):
    return nbytes / (ms * 1e6)


PEAK_GBPS = {
    "Tesla T4": 320,
    "NVIDIA A10": 600,
    "NVIDIA A100-SXM4-40GB": 1555,
    "NVIDIA A100-PCIE-40GB": 1410,
    "NVIDIA L4": 300,
    "NVIDIA H100 80GB HBM3": 3350,
}


def device_info():
    p = torch.cuda.get_device_properties(0)
    info = {
        "name": p.name,
        "peak_gbps": PEAK_GBPS.get(p.name, 0),
        "sms": p.multi_processor_count,
        "cc": f"{p.major}.{p.minor}",
        "global_mem_gb": round(p.total_memory / 1024**3, 2),
        "shared_per_block_kb": round(p.shared_memory_per_block / 1024, 1),
        "shared_per_sm_kb": round(getattr(p, "shared_memory_per_multiprocessor", 0) / 1024, 1),
        "regs_per_sm": getattr(p, "regs_per_multiprocessor", 0),
        "max_threads_per_sm": getattr(p, "max_threads_per_multi_processor", 0),
        "l2_mb": round(getattr(p, "L2_cache_size", 0) / 1024**2, 2),
        "clock_mhz": getattr(p, "clock_rate", 0) // 1000,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    return info


def _find_nvcc():
    """Locate nvcc. Prefers PATH / CUDA_HOME, falls back to the pip wheel.

    `pip install nvidia-cuda-nvcc-cu12 nvidia-cuda-runtime-cu12` puts a working
    nvcc plus headers inside site-packages, which is enough to compile to cubin
    on a machine with no GPU and no CUDA toolkit installed.
    """
    cand = shutil.which("nvcc")
    if cand:
        return cand, []
    for c in ["/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"]:
        if Path(c).exists():
            return c, []
    try:
        import nvidia  # type: ignore
        # nvidia-* wheels are namespace packages: __file__ is None, use __path__
        base = Path(list(getattr(nvidia, "__path__", []))[0] if getattr(nvidia, "__path__", None)
                    else Path(nvidia.__file__).parent)
        exe = base / "cuda_nvcc" / "bin" / "nvcc"
        if exe.exists():
            return str(exe), _pip_cuda_incs(base)
    except Exception:
        pass
    try:
        import site
        for sp in list(site.getsitepackages()) + [site.getusersitepackages()]:
            exe = Path(sp) / "nvidia" / "cuda_nvcc" / "bin" / "nvcc"
            if exe.exists():
                return str(exe), _pip_cuda_incs(exe.parent.parent.parent)
    except Exception:
        pass
    return None, []


def _pip_cuda_incs(base):
    incs = []
    for sub in ("cuda_nvcc/include", "cuda_runtime/include"):
        p = Path(base) / sub
        if p.exists():
            incs += ["-I", str(p)]
    return incs


def nvcc_probe():
    """Compile kernels.cu with plain nvcc (no torch, no GPU) and parse ptxas stats.

    This is the verification step that can run anywhere: it proves every kernel
    in kernels.cu compiles for sm_75 and prints the register / stack-frame
    accounting that the 寄存器 vs 局部内存 section quotes.
    """
    src = ROOT / "kernels.cu"
    if not src.exists():
        return {"ok": False, "error": "kernels.cu not found"}

    nvcc, incs = _find_nvcc()
    if not nvcc:
        return {"ok": False, "error": "nvcc not found (pip install nvidia-cuda-nvcc-cu12)"}

    cubin = OUT / "kernels_probe.cubin"
    cmd = [
        nvcc, "-arch=sm_75", "-O3", "-std=c++14", "-Xptxas", "-v",
        "-DCOMPILE_ONLY_PROBE", "-cubin", str(src), "-o", str(cubin),
    ] + incs
    r = subprocess.run(cmd, capture_output=True, text=True)
    text = (r.stderr or "") + (r.stdout or "")

    stats = {}
    current = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '(\S+)'", line)
        if m:
            current = _canonical(m.group(1))
            stats.setdefault(current, {})
            continue
        m = re.search(r"Function properties for (\S+)", line)
        if m:
            current = _canonical(m.group(1))
            stats.setdefault(current, {})
            continue
        if not current:
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m:
            stats[current]["registers"] = int(m.group(1))
        m = re.search(r"(\d+) bytes stack frame", line)
        if m:
            stats[current]["stack_frame_bytes"] = int(m.group(1))
        m = re.search(r"(\d+) bytes spill stores", line)
        if m:
            stats[current]["spill_stores"] = int(m.group(1))

    return {
        "ok": r.returncode == 0,
        "returncode": r.returncode,
        "nvcc": nvcc,
        "stats": stats,
        "log_tail": "\n".join(text.strip().splitlines()[-25:]),
    }


def _canonical(sym):
    """Map a mangled / decorated kernel symbol back to the plain kernel name."""
    for name in [
        "reg_kernel", "local_kernel", "copy_kernel", "read_kernel", "ldg_kernel",
        "bank_conflict_kernel", "bank_pad_kernel", "const_kernel",
        "const_global_kernel", "chase_kernel",
        "transpose_naive_kernel", "transpose_shared_kernel", "transpose_pad_kernel",
    ]:
        if name in sym:
            return name
    return sym


def exp_coalesce(mod, info):
    n = 32 * 1024 * 1024  # 128 MiB per buffer
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    rows = []
    for stride in [1, 2, 4, 8, 16, 32]:
        ms, med = bench(lambda s=stride: mod.copy_run(x, y, s))
        rows.append({
            "stride": stride,
            "ms": round(ms, 4),
            "median_ms": round(med, 4),
            "effective_gbps": round(gbps(2 * n * 4, ms), 1),
            "read_amplification": min(stride, 32),
        })
        print(f"coalesce stride={stride:2d}  {ms:.3f} ms  {rows[-1]['effective_gbps']:.1f} GB/s")
    del x, y
    torch.cuda.empty_cache()
    return rows


def exp_cache(mod, info):
    sizes = [4 << 10, 32 << 10, 128 << 10, 512 << 10, 2 << 20, 8 << 20, 32 << 20, 128 << 20]
    out = torch.zeros(1024, device="cuda", dtype=torch.float32)
    blocks, threads, iters = 4096, 256, 32
    moved = blocks * threads * iters * 4          # 128 MiB for every point
    rows = []
    for nbytes in sizes:
        n = nbytes // 4
        x = torch.randn(n, device="cuda", dtype=torch.float32)
        ms, med = bench(lambda: mod.read_run(x, out, iters), warmup=2, iters=10)
        rows.append({
            "bytes": nbytes,
            "kb": nbytes // 1024,
            "iters": iters,
            "ms": round(ms, 4),
            "gbps": round(gbps(moved, ms), 1),
        })
        print(f"cache {nbytes//1024:6d} KB  iters={iters}  {ms:.3f} ms  {rows[-1]['gbps']:.1f} GB/s")
        del x
        torch.cuda.empty_cache()
    return rows


def exp_latency(mod):
    """Dependent-load latency: same kernel, only the address pattern changes.

    random      -> next[] is a random permutation, every hop is a fresh DRAM/L2 line
    sequential  -> next[] is an identity chain, the 32 lanes of a warp walk
                   neighbouring addresses, so one transaction serves the warp
    """
    steps = 200000
    out = torch.zeros(256, device="cuda", dtype=torch.int32)
    rows = []
    for label, n in [("4MB (fits L2)", 1 << 20), ("64MB (DRAM)", 16 << 20)]:
        perm = torch.randperm(n, dtype=torch.int32).to("cuda")
        ident = ((torch.arange(n, dtype=torch.int32) + 1) % n).to("cuda")
        for mode, arr in [("random", perm), ("sequential", ident)]:
            ms, _ = bench(lambda a=arr: mod.chase_run(a, out, steps), warmup=2, iters=10)
            rows.append({
                "working_set": label,
                "mode": mode,
                "ms": round(ms, 4),
                "ns_per_load": round(ms * 1e6 / steps, 2),
            })
            print(f"latency {label:14s} {mode:10s} {rows[-1]['ns_per_load']:.1f} ns/load")
        del perm, ident
        torch.cuda.empty_cache()
    return rows


def exp_bank(mod):
    iters = 200000
    out = torch.zeros(256, device="cuda", dtype=torch.float32)
    ms_c, _ = bench(lambda: mod.bank_run(out, iters, False), warmup=3, iters=20)
    ms_p, _ = bench(lambda: mod.bank_run(out, iters, True), warmup=3, iters=20)
    return {
        "iters": iters,
        "conflict_ms": round(ms_c, 4),
        "padded_ms": round(ms_p, 4),
        "speedup": round(ms_c / ms_p, 2),
        "conflict_ns_per_iter": round(ms_c * 1e6 / iters, 3),
        "padded_ns_per_iter": round(ms_p * 1e6 / iters, 3),
    }


def exp_reg_local(mod):
    n = 1 << 18  # 262144 threads, 256 loads each
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    ms_r, _ = bench(lambda: mod.reg_run(x, out), warmup=3, iters=20)
    ms_l, _ = bench(lambda: mod.local_run(x, out), warmup=3, iters=20)
    del x, out
    torch.cuda.empty_cache()
    return {
        "threads": n,
        "loads_per_thread": 256,
        "reg_ms": round(ms_r, 4),
        "local_ms": round(ms_l, 4),
        "slowdown": round(ms_l / ms_r, 2),
    }


def exp_const_ldg(mod):
    n = 32 * 1024 * 1024
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    ms_copy, _ = bench(lambda: mod.copy_run(x, y, 1), warmup=3, iters=20)
    ms_ldg, _ = bench(lambda: mod.ldg_run(x, y), warmup=3, iters=20)

    c = torch.arange(1024, device="cuda", dtype=torch.float32)
    mod.set_const(c)
    small = torch.empty(1 << 20, device="cuda", dtype=torch.float32)
    ms_const, _ = bench(lambda: mod.const_run(small, 0, True, x), warmup=3, iters=20)
    ms_glob, _ = bench(lambda: mod.const_run(small, 0, False, x), warmup=3, iters=20)
    del x, y, small
    torch.cuda.empty_cache()
    return {
        "copy_ms": round(ms_copy, 4),
        "ldg_ms": round(ms_ldg, 4),
        "ldg_speedup": round(ms_copy / ms_ldg, 2),
        "const_ms": round(ms_const, 4),
        "global_broadcast_ms": round(ms_glob, 4),
        "const_speedup": round(ms_glob / ms_const, 2),
    }


def exp_transpose(mod):
    n = 4096
    x = torch.randn(n, n, device="cuda", dtype=torch.float32)
    ref = x.t().contiguous()
    names = ["naive", "shared", "shared+pad"]
    rows = []
    for variant, name in enumerate(names):
        y = torch.empty_like(x)
        ms, _ = bench(lambda v=variant, o=y: mod.transpose_run(x, o, v), warmup=3, iters=10)
        ok = torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
        rows.append({
            "variant": name,
            "ms": round(ms, 4),
            "gbps": round(gbps(2 * n * n * 4, ms), 1),
            "correct": bool(ok),
        })
        print(f"transpose {name:11s} {ms:.3f} ms  {rows[-1]['gbps']:.1f} GB/s  ok={ok}")
        del y
        torch.cuda.empty_cache()
    del x, ref
    torch.cuda.empty_cache()
    return rows


def make_figs(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    dev = res.get("device") or {}
    peak = dev.get("peak_gbps", 320)
    l2_kb = dev.get("l2_mb", 4) * 1024
    name = dev.get("name", "GPU")

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    })

    # Figure 1: hierarchy diagram
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.4, 4.55, 2.0, 0.95, "Registers",
         f'{dev.get("regs_per_sm", 65536) // 1024} KB/SM · ~1 cycle', "#dbeafe"),
        (0.4, 3.15, 2.0, 0.95, "Shared / L1",
         f'{dev.get("shared_per_sm_kb", 64):.0f} KB/SM · ~20-30 cycles', "#dcfce7"),
        (0.4, 1.75, 2.0, 0.95, "L2 cache",
         f'{dev.get("l2_mb", 4):.0f} MB · ~200 cycles', "#fef3c7"),
        (0.4, 0.35, 2.0, 0.95, "Global / DRAM",
         f'{dev.get("global_mem_gb", 16):.0f} GB · {peak} GB/s · ~300-500 cycles', "#fee2e2"),
    ]
    for x, y, w, h, title, sub, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    linewidth=1.2, edgecolor="#334155", facecolor=color))
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=8.5, color="#334155")

    for y0, y1 in [(4.55, 4.10), (3.15, 2.70), (1.75, 1.30)]:
        ax.add_patch(FancyArrowPatch((1.4, y0), (1.4, y1), arrowstyle="<->", mutation_scale=12,
                                     linewidth=1.2, color="#475569"))

    ax.add_patch(FancyBboxPatch((3.1, 3.55), 2.3, 1.15, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.2, edgecolor="#334155", facecolor="#f1f5f9"))
    ax.text(4.25, 4.30, "Constant", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(4.25, 3.95, "64 KB total · per-SM cache", ha="center", va="center", fontsize=8.5, color="#334155")

    ax.add_patch(FancyBboxPatch((3.1, 1.95), 2.3, 1.15, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.2, edgecolor="#334155", facecolor="#f1f5f9"))
    ax.text(4.25, 2.70, "Texture / read-only", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(4.25, 2.35, "read-only path via L1", ha="center", va="center", fontsize=8.5, color="#334155")

    ax.add_patch(FancyBboxPatch((6.2, 2.2), 3.3, 2.2, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.2, edgecolor="#334155", facecolor="#eef2ff"))
    ax.text(7.85, 4.05, "One SM", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(7.85, 3.60, "SMEM + L1 are the same\nphysical SRAM on this GPU", ha="center", va="center", fontsize=8.5)
    ax.text(7.85, 2.85, "Registers are per-thread;\nshared memory is per-block", ha="center", va="center", fontsize=8.5)
    ax.text(0.4, 5.85, f"GPU memory hierarchy ({name})", fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "fig04_hierarchy.png", facecolor="white")
    plt.close(fig)

    # Figure 2: coalescing + bank conflict
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axes[0]
    strides = [r["stride"] for r in res["coalesce"]]
    bw = [r["effective_gbps"] for r in res["coalesce"]]
    ax.plot(strides, bw, marker="o", color="#2563eb", linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(strides)
    ax.set_xticklabels([str(s) for s in strides])
    ax.set_xlabel("stride (floats)")
    ax.set_ylabel("effective bandwidth (GB/s)")
    ax.set_title("Coalesced vs strided copy")
    ax.grid(alpha=0.25)
    for s, v in zip(strides, bw):
        ax.annotate(f"{v:.0f}", (s, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    ax = axes[1]
    labels = ["32-way\nconflict", "padded\n(no conflict)"]
    vals = [res["bank"]["conflict_ms"], res["bank"]["padded_ms"]]
    bars = ax.bar(labels, vals, color=["#dc2626", "#16a34a"], width=0.55)
    ax.set_ylabel("time for 200k shared reads (ms)")
    ax.set_title("Shared memory bank conflict")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig04_coalesce_bank.png", facecolor="white")
    plt.close(fig)

    # Figure 3: cache hierarchy + latency
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axes[0]
    kb = [r["kb"] for r in res["cache"]]
    bw = [r["gbps"] for r in res["cache"]]
    ax.plot(kb, bw, marker="o", color="#0f766e", linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("working set (KB)")
    ax.set_ylabel("read bandwidth (GB/s)")
    ax.set_title("Bandwidth vs working set")
    ax.grid(alpha=0.25)
    ax.axvspan(4, 64, color="#bbf7d0", alpha=0.35)
    ax.axvspan(64, l2_kb, color="#fde68a", alpha=0.35)
    ax.text(16, max(bw) * 0.92, "L1", ha="center", fontsize=9, color="#166534")
    ax.text(max(128, l2_kb // 4), max(bw) * 0.92, f"L2 ({dev.get('l2_mb', 4):.0f} MB)",
            ha="center", fontsize=9, color="#92400e")

    ax = axes[1]
    lat = res["latency"]
    labels = [f"{r['working_set']}\n{r['mode']}" for r in lat]
    vals = [r["ns_per_load"] for r in lat]
    colors = ["#dc2626" if r["mode"] == "random" else "#2563eb" for r in lat]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.6)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("ns per dependent load")
    ax.set_title("Pointer-chase latency")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig04_cache_latency.png", facecolor="white")
    plt.close(fig)

    # Figure 4: transpose
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = [r["variant"] for r in res["transpose"]]
    vals = [r["gbps"] for r in res["transpose"]]
    bars = ax.bar(names, vals, color=["#dc2626", "#f59e0b", "#16a34a"], width=0.55)
    ax.set_ylabel("effective bandwidth (GB/s)")
    ax.set_title("4096 x 4096 transpose")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig04_transpose.png", facecolor="white")
    plt.close(fig)


def main():
    print("=" * 60)
    print("GPU memory hierarchy experiments")
    print("=" * 60)

    probe_only = bool(os.environ.get("PROBE_ONLY")) or not torch.cuda.is_available()
    if probe_only:
        print("PROBE_ONLY / no CUDA device -> compiling kernels with plain nvcc")
        probe = nvcc_probe()
        print(json.dumps(probe, indent=2, ensure_ascii=False))
        (RES / "ptxas_probe.json").write_text(
            json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not probe["ok"]:
            sys.exit(1)
        print("\nOK: all kernels compiled for sm_75")
        return

    info = device_info()
    print(json.dumps(info, indent=2, ensure_ascii=False))

    print("\ncompiling extension ...")
    mod = load_inline(
        name="gpu_mem_ext",
        cpp_sources=CPP_DECLS,
        cuda_sources=CUDA_SRC,
        functions=[
            "copy_run", "read_run", "ldg_run", "bank_run", "reg_run",
            "local_run", "set_const", "const_run", "chase_run", "transpose_run",
        ],
        extra_cuda_cflags=["-O3", "-Xptxas", "-v"],
        verbose=True,
    )

    if os.environ.get("COMPILE_ONLY"):
        print("COMPILE_ONLY=1: extension compiled, skipping GPU runs")
        print(json.dumps(nvcc_probe(), indent=2, ensure_ascii=False))
        return

    res = {"device": info, "ptxas": nvcc_probe().get("stats", {})}
    for key, fn in [
        ("coalesce", lambda: exp_coalesce(mod, info)),
        ("cache", lambda: exp_cache(mod, info)),
        ("latency", lambda: exp_latency(mod)),
        ("bank", lambda: exp_bank(mod)),
        ("reg_local", lambda: exp_reg_local(mod)),
        ("const_ldg", lambda: exp_const_ldg(mod)),
        ("transpose", lambda: exp_transpose(mod)),
    ]:
        print(f"\n--- {key} ---")
        try:
            res[key] = fn()
        except Exception as e:
            print(f"FAILED {key}: {type(e).__name__}: {e}")
            res[key] = {"error": f"{type(e).__name__}: {e}"}

    (RES / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for key in ["coalesce", "cache", "latency", "transpose"]:
        rows = res.get(key)
        if isinstance(rows, list):
            import csv
            with open(RES / f"{key}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    print("\n--- figures ---")
    try:
        make_figs(res)
        print("figures written to", FIGS)
    except Exception as e:
        print(f"FIG FAILED: {type(e).__name__}: {e}")

    print("\nDONE")
    print(json.dumps({k: v for k, v in res.items() if k != "device"}, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
