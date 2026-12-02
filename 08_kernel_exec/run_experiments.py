#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiments.py —— 第 05 篇《GPU 计算执行机制》全部实验。

回答一个问题：一次 kernel 从 CPU 提交，到 GPU 算完、CPU 拿到结果，
中间每一步各花多少时间、硬件到底做了什么。

产出：
  results/results.json   正文所有数字的唯一来源
  results/*.csv          每个实验的原始表
  figs/fig05_*.png       文章配图

运行：
  python run_experiments.py
"""
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OUT_DIR", str(ROOT)))
RES = OUT / "results"
FIGS = OUT / "figs"
RES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

CUDA_SRC = (ROOT / "kernels.cu").read_text(encoding="utf-8")
CPP_DECLS = r"""
#include <torch/extension.h>
void add_run(torch::Tensor a, torch::Tensor b, torch::Tensor c, int threads);
void add_run_cfg(torch::Tensor a, torch::Tensor b, torch::Tensor c, int blocks, int threads);
void probe_smid_run(torch::Tensor block_out, torch::Tensor smid_out, int blocks);
void warp_clock_run(torch::Tensor t0, torch::Tensor smids, int blocks);
void diverge_run(torch::Tensor x, torch::Tensor y, int reps, bool divergent);
void spin_run(torch::Tensor out, long long cycles, int blocks, int threads);
"""

PEAK_GBPS = {
    "Tesla T4": 320, "NVIDIA A10": 600,
    "NVIDIA A100-SXM4-40GB": 1555, "NVIDIA A100-PCIE-40GB": 1410,
    "NVIDIA L4": 300, "NVIDIA H100 80GB HBM3": 3350,
}


# ---------------------------------------------------------------- helpers
def device_info():
    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "peak_gbps": PEAK_GBPS.get(p.name, 0),
        "sms": p.multi_processor_count,
        "cc": f"{p.major}.{p.minor}",
        "global_mem_gb": round(p.total_memory / 1024**3, 2),
        "regs_per_sm": getattr(p, "regs_per_multiprocessor", 0),
        "max_threads_per_sm": getattr(p, "max_threads_per_multi_processor", 0),
        "clock_mhz": getattr(p, "clock_rate", 0) // 1000,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def gpu_bench(fn, warmup=3, iters=20):
    """Return (min_ms, median_ms) measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return min(ts), statistics.median(ts)


def gbps(nbytes, ms):
    return nbytes / (ms * 1e6)


# ---------------------------------------------------------------- nvcc probe
def _find_nvcc():
    cand = shutil.which("nvcc")
    if cand:
        return cand, []
    for c in ["/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"]:
        if Path(c).exists():
            return c, []
    try:
        import nvidia
        base = Path(list(getattr(nvidia, "__path__", []))[0]
                    if getattr(nvidia, "__path__", None)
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


def nvcc_probe(arch=None):
    src = ROOT / "kernels.cu"
    nvcc, incs = _find_nvcc()
    if not nvcc:
        return {"ok": False, "error": "nvcc not found"}
    a = arch or f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}"
    cubin = OUT / "kernels_probe.cubin"
    cmd = [nvcc, f"-arch={a}", "-O3", "-std=c++14", "-Xptxas", "-v",
           "-DCOMPILE_ONLY_PROBE", "-cubin", str(src), "-o", str(cubin)] + incs
    r = subprocess.run(cmd, capture_output=True, text=True)
    text = (r.stderr or "") + (r.stdout or "")
    stats = {}
    current = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '(\S+)'", line)
        if m:
            current = _canonical(m.group(1)); stats.setdefault(current, {}); continue
        m = re.search(r"Function properties for (\S+)", line)
        if m:
            current = _canonical(m.group(1)); stats.setdefault(current, {}); continue
        if not current:
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m:
            stats[current]["registers"] = int(m.group(1))
        m = re.search(r"(\d+) bytes stack frame", line)
        if m:
            stats[current]["stack_frame_bytes"] = int(m.group(1))
    return {
        "ok": r.returncode == 0, "arch": a, "nvcc": nvcc, "stats": stats,
        "log_tail": "\n".join(text.strip().splitlines()[-20:]),
    }


def _canonical(sym):
    for name in ["add_kernel", "probe_smid_kernel", "warp_clock_kernel",
                 "diverge_kernel", "nodiverge_kernel", "spin_kernel"]:
        if name in sym:
            return name
    return sym


# ---------------------------------------------------------------- experiments
def exp_launch(mod):
    """CPU submission rate vs GPU execution rate. The kernel is asynchronous:
    the CPU returns long before the GPU finishes."""
    n = 1 << 20
    a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda")
    c = torch.empty_like(a)
    for _ in range(10):
        mod.add_run(a, b, c, 256)
    torch.cuda.synchronize()

    N = 2000
    t0 = time.perf_counter()
    for _ in range(N):
        mod.add_run(a, b, c, 256)
    torch.cuda.synchronize()
    cpu_us = (time.perf_counter() - t0) * 1e6 / N

    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(N):
        mod.add_run(a, b, c, 256)
    e.record(); torch.cuda.synchronize()
    gpu_us = s.elapsed_time(e) * 1000 / N

    # one isolated launch: wall time of the call itself (no sync)
    t0 = time.perf_counter(); mod.add_run(a, b, c, 256)
    one_call_us = (time.perf_counter() - t0) * 1e6
    torch.cuda.synchronize()
    del a, b, c; torch.cuda.empty_cache()
    return {
        "launches": N,
        "cpu_submit_us": round(cpu_us, 2),
        "gpu_exec_us": round(gpu_us, 2),
        "cpu_gpu_ratio": round(cpu_us / gpu_us, 2),
        "one_call_us": round(one_call_us, 2),
    }


def exp_transfer():
    """H2D and D2H bandwidth, pageable vs pinned host memory."""
    rows = []
    for mb in [1, 4, 16, 64]:
        n = (mb * 1024 * 1024) // 4
        for pinned in [False, True]:
            ha = torch.randn(n, pin_memory=pinned)
            hb = torch.empty(n, pin_memory=pinned)
            da = torch.empty(n, device="cuda")
            da.copy_(ha, non_blocking=pinned); torch.cuda.synchronize()
            for _ in range(2):
                da.copy_(ha, non_blocking=pinned)
                hb.copy_(da, non_blocking=pinned)
            torch.cuda.synchronize()

            ts_h2d, ts_d2h = [], []
            for _ in range(10):
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record(); da.copy_(ha, non_blocking=pinned); e.record()
                torch.cuda.synchronize(); ts_h2d.append(s.elapsed_time(e))
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record(); hb.copy_(da, non_blocking=pinned); e.record()
                torch.cuda.synchronize(); ts_d2h.append(s.elapsed_time(e))
            nbytes = n * 4
            rows.append({
                "mb": mb, "pinned": pinned,
                "h2d_ms": round(min(ts_h2d), 4),
                "d2h_ms": round(min(ts_d2h), 4),
                "h2d_gbps": round(gbps(nbytes, min(ts_h2d)), 1),
                "d2h_gbps": round(gbps(nbytes, min(ts_d2h)), 1),
            })
            del ha, hb, da; torch.cuda.empty_cache()
    return rows


def exp_grid_block(mod, info):
    """Fix the problem size, vary (blocks, threads)."""
    n = 8 << 20  # 8M floats = 32 MB
    a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda")
    c = torch.empty_like(a)
    rows = []
    for threads in [32, 64, 128, 256, 512, 1024]:
        blocks = (n + threads - 1) // threads
        ms, med = gpu_bench(lambda t=threads, bl=blocks: mod.add_run_cfg(a, b, c, bl, t))
        rows.append({
            "threads": threads, "blocks": blocks,
            "ms": round(ms, 4), "median_ms": round(med, 4),
            "gbps": round(gbps(3 * n * 4, ms), 1),
        })
        print(f"grid/block threads={threads:4d} blocks={blocks:6d}  {ms:.3f} ms  {rows[-1]['gbps']:.0f} GB/s")
    # correctness at the default configuration
    ok = bool(torch.allclose(c, a + b, atol=1e-5))
    del a, b, c; torch.cuda.empty_cache()
    return {"rows": rows, "correct": ok, "elements": n}


def exp_sm_map(mod, info):
    """Which SMs receive the blocks?"""
    sms = info["sms"]
    rows = []
    for mult in [1, 2, 4]:
        blocks = sms * mult
        bo = torch.empty(blocks, device="cuda", dtype=torch.int32)
        so = torch.empty(blocks, device="cuda", dtype=torch.int32)
        mod.probe_smid_run(bo, so, blocks)
        torch.cuda.synchronize()
        sm = so.cpu().numpy().tolist()
        distinct = sorted(set(sm))
        counts = {str(k): sm.count(k) for k in distinct}
        rows.append({
            "blocks": blocks, "distinct_sms": len(distinct),
            "max_blocks_per_sm": max(counts.values()),
            "sm_ids_sample": distinct[:8], "distribution": counts,
        })
        print(f"sm_map blocks={blocks:4d} -> {len(distinct):3d} SMs, max {max(counts.values())}/SM")
    return rows


def exp_warp_sched(mod, info):
    """Start-time spread of warps resident on the same SM."""
    blocks = info["sms"]
    slots = blocks * 8
    t0 = torch.empty(slots, device="cuda", dtype=torch.int64)
    sm = torch.empty(slots, device="cuda", dtype=torch.int32)
    mod.warp_clock_run(t0, sm, blocks)
    torch.cuda.synchronize()
    tv = t0.cpu().numpy().astype(float)
    sv = sm.cpu().numpy().tolist()
    groups = {}
    for t, s in zip(tv, sv):
        groups.setdefault(s, []).append(t)
    spreads = [max(v) - min(v) for v in groups.values() if len(v) >= 4]
    ns_per_cycle = 1000.0 / info["clock_mhz"] if info["clock_mhz"] else 0.0
    return {
        "blocks": blocks, "warps": slots,
        "sms_seen": len(groups),
        "warps_per_sm_min": min(len(v) for v in groups.values()),
        "warps_per_sm_max": max(len(v) for v in groups.values()),
        "spread_cycles_median": round(statistics.median(spreads), 1) if spreads else 0,
        "spread_cycles_max": round(max(spreads), 1) if spreads else 0,
        "spread_ns_median": round(statistics.median(spreads) * ns_per_cycle, 2) if spreads else 0,
        "clock_mhz": info["clock_mhz"],
    }


def exp_instruction(mod):
    n = 1 << 20
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    reps = 64
    ms_d, _ = gpu_bench(lambda: mod.diverge_run(x, y, reps, True), warmup=3, iters=15)
    yd = y.clone()
    ms_n, _ = gpu_bench(lambda: mod.diverge_run(x, y, reps, False), warmup=3, iters=15)
    yn = y.clone()
    # both compute the same mathematical result (accumulated in fp32)
    ok = bool(torch.allclose(yd, yn, atol=2e-4, rtol=2e-4))
    del x, y, yd, yn; torch.cuda.empty_cache()
    return {
        "elements": n, "reps": reps,
        "diverge_ms": round(ms_d, 4), "branchfree_ms": round(ms_n, 4),
        "slowdown": round(ms_d / ms_n, 2), "same_result": ok,
    }


def exp_completion(mod, info):
    """Three ways for the CPU to learn that the GPU is done."""
    n = 4 << 20
    out = torch.empty(n, device="cuda")
    cycles = int(info["clock_mhz"] * 1e6 * 0.002)  # ~2 ms of deliberate spin
    blocks = info["sms"] * 4

    # (a) device-wide barrier after a running kernel
    mod.spin_run(out, cycles, blocks, 256)
    t0 = time.perf_counter(); torch.cuda.synchronize()
    dev_sync_ms = (time.perf_counter() - t0) * 1000

    # (b) event record + event.synchronize()
    ev = torch.cuda.Event(enable_timing=True)
    mod.spin_run(out, cycles, blocks, 256)
    ev.record()
    t0 = time.perf_counter(); ev.synchronize()
    ev_sync_ms = (time.perf_counter() - t0) * 1000

    # (c) non-blocking poll: how many queries until done
    ev2 = torch.cuda.Event(enable_timing=True)
    mod.spin_run(out, cycles, blocks, 256)
    ev2.record()
    polls = 0
    t0 = time.perf_counter()
    while not ev2.query():
        polls += 1
        time.sleep(0.0001)
    poll_ms = (time.perf_counter() - t0) * 1000

    # (d) idle sync overhead (no outstanding work)
    torch.cuda.synchronize()
    t0 = time.perf_counter(); torch.cuda.synchronize()
    idle_sync_us = (time.perf_counter() - t0) * 1e6

    del out; torch.cuda.empty_cache()
    return {
        "spin_cycles": cycles, "spin_ms_nominal": 2.0,
        "device_sync_wait_ms": round(dev_sync_ms, 3),
        "event_sync_wait_ms": round(ev_sync_ms, 3),
        "poll_wait_ms": round(poll_ms, 3), "poll_queries": polls,
        "idle_sync_overhead_us": round(idle_sync_us, 2),
    }


def exp_ordering(mod, info):
    """Default stream serializes; two streams overlap."""
    n = 2 << 20
    out = torch.empty(n, device="cuda")
    cycles = int(info["clock_mhz"] * 1e6 * 0.003)  # ~3 ms
    blocks = info["sms"] * 2

    # sequential: same (default) stream
    s0 = torch.cuda.Event(enable_timing=True); s1 = torch.cuda.Event(enable_timing=True)
    s2 = torch.cuda.Event(enable_timing=True); s3 = torch.cuda.Event(enable_timing=True)
    s0.record(); mod.spin_run(out, cycles, blocks, 256); s1.record()
    mod.spin_run(out, cycles, blocks, 256); s2.record()
    mod.spin_run(out, cycles, blocks, 256); s3.record()
    torch.cuda.synchronize()
    seq_ms = s0.elapsed_time(s3)

    # concurrent: three streams
    streams = [torch.cuda.Stream() for _ in range(3)]
    evs = [[torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)] for _ in range(3)]
    for st, pair in zip(streams, evs):
        with torch.cuda.stream(st):
            pair[0].record(); mod.spin_run(out, cycles, blocks, 256); pair[1].record()
    torch.cuda.synchronize()
    conc_ms = min(e[0].elapsed_time(e[1]) for e in evs)
    conc_last = max(e[0].elapsed_time(e[1]) for e in evs)
    del out; torch.cuda.empty_cache()
    return {
        "spin_ms_nominal": 3.0,
        "sequential_wall_ms": round(seq_ms, 3),
        "concurrent_wall_ms": round(conc_last, 3),
        "speedup": round(seq_ms / conc_last, 2),
        "per_stream_ms": [round(e[0].elapsed_time(e[1]), 3) for e in evs],
        "streams": 3,
    }


def exp_vector_add_trace(mod):
    """One full lifecycle with timestamps on every stage — source of figure 1."""
    n = 16 << 20  # 16M floats = 64 MB per buffer
    ha = torch.randn(n, pin_memory=True)
    hb = torch.randn(n, pin_memory=True)
    hc = torch.empty(n, pin_memory=True)
    a = torch.empty(n, device="cuda"); b = torch.empty(n, device="cuda")
    c = torch.empty(n, device="cuda")

    for _ in range(3):
        a.copy_(ha, non_blocking=True); b.copy_(hb, non_blocking=True)
        mod.add_run(a, b, c, 256)
        hc.copy_(c, non_blocking=True)
    torch.cuda.synchronize()

    ev = {k: torch.cuda.Event(enable_timing=True) for k in
          ["h2d0", "h2d1", "k0", "k1", "d2h0", "d2h1"]}
    cput = {}
    cput["t0"] = time.perf_counter()
    ev["h2d0"].record()
    a.copy_(ha, non_blocking=True); b.copy_(hb, non_blocking=True)
    ev["h2d1"].record()
    cput["h2d_submit"] = time.perf_counter()
    ev["k0"].record()
    mod.add_run(a, b, c, 256)
    ev["k1"].record()
    cput["launch_return"] = time.perf_counter()
    ev["d2h0"].record()
    hc.copy_(c, non_blocking=True)
    ev["d2h1"].record()
    cput["d2h_submit"] = time.perf_counter()
    torch.cuda.synchronize()
    cput["done"] = time.perf_counter()

    ok = bool(torch.allclose(hc, ha + hb, atol=1e-5))
    stages = {
        "h2d_ms": round(ev["h2d0"].elapsed_time(ev["h2d1"]), 4),
        "kernel_ms": round(ev["k0"].elapsed_time(ev["k1"]), 4),
        "d2h_ms": round(ev["d2h0"].elapsed_time(ev["d2h1"]), 4),
        "cpu_launch_call_us": round((cput["launch_return"] - cput["h2d_submit"]) * 1e6, 2),
        "cpu_h2d_submit_us": round((cput["h2d_submit"] - cput["t0"]) * 1e6, 2),
        "cpu_d2h_submit_us": round((cput["d2h_submit"] - cput["launch_return"]) * 1e6, 2),
        "cpu_total_ms": round((cput["done"] - cput["t0"]) * 1000, 4),
        "gpu_busy_ms": round(sum([
            ev["h2d0"].elapsed_time(ev["h2d1"]),
            ev["k0"].elapsed_time(ev["k1"]),
            ev["d2h0"].elapsed_time(ev["d2h1"]),
        ]), 4),
    }
    del ha, hb, hc, a, b, c; torch.cuda.empty_cache()
    return {"elements": n, "bytes_per_buffer": n * 4, "correct": ok, **stages}


# ---------------------------------------------------------------- figures
def make_figs(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    dev = res.get("device") or {}
    name = dev.get("name", "GPU")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11,
                         "figure.dpi": 160, "savefig.bbox": "tight"})

    # Figure 1 — the full CPU/GPU timeline (section 13)
    tr = res.get("trace", {})
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 3.4); ax.axis("off")
    ax.text(0.01, 3.2, f"Kernel lifecycle timeline — {name}", fontsize=13, fontweight="bold")

    h2d, k, d2h = tr.get("h2d_ms", 1), tr.get("kernel_ms", 1), tr.get("d2h_ms", 1)
    tot = h2d + k + d2h
    x0, scale = 0.14, 0.78 / tot
    ax.text(0.01, 2.35, "CPU", fontsize=11, fontweight="bold", va="center")
    ax.text(0.01, 1.25, "GPU", fontsize=11, fontweight="bold", va="center")
    for yy, lab in [(2.35, "Host"), (1.25, "Device")]:
        ax.plot([x0, x0 + 0.78], [yy - 0.28, yy - 0.28], color="#94a3b8", lw=1)

    segs = [
        (0, h2d, "H2D copy", "#bfdbfe"),
        (h2d, k, "kernel", "#bbf7d0"),
        (h2d + k, d2h, "D2H copy", "#fde68a"),
    ]
    for a, b, lab, col in segs:
        ax.add_patch(FancyBboxPatch((x0 + a * scale, 0.95), b * scale, 0.5,
                                    boxstyle="round,pad=0.004", facecolor=col,
                                    edgecolor="#334155", lw=1))
        ax.text(x0 + (a + b / 2) * scale, 1.20, f"{lab}\n{b:.3f} ms",
                ha="center", va="center", fontsize=8.5)

    cpus = [
        (0, h2d, f"submit copies\n{tr.get('cpu_h2d_submit_us', 0):.0f} us", "#e0e7ff"),
        (h2d, k, f"launch call\n{tr.get('cpu_launch_call_us', 0):.0f} us", "#dcfce7"),
        (h2d + k, d2h, f"submit D2H\n{tr.get('cpu_d2h_submit_us', 0):.0f} us", "#fef3c7"),
    ]
    for a, b, lab, col in cpus:
        ax.add_patch(FancyBboxPatch((x0 + a * scale, 2.1), max(b * scale, 0.06), 0.5,
                                    boxstyle="round,pad=0.004", facecolor=col,
                                    edgecolor="#334155", lw=1))
        ax.text(x0 + (a + b / 2) * scale, 2.35, lab, ha="center", va="center", fontsize=8)

    ax.annotate("", xy=(x0 + tot * scale, 0.55), xytext=(x0, 0.55),
                arrowprops=dict(arrowstyle="<->", color="#475569"))
    ax.text(x0 + tot * scale / 2, 0.35, f"GPU busy {tr.get('gpu_busy_ms', 0):.3f} ms"
            f"   |   CPU wall {tr.get('cpu_total_ms', 0):.3f} ms",
            ha="center", fontsize=9)
    fig.savefig(FIGS / "fig05_timeline.png", facecolor="white"); plt.close(fig)

    # Figure 2 — launch overhead + transfer bandwidth
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    ax = axes[0]
    la = res.get("launch", {})
    bars = ax.bar(["CPU submit", "GPU exec"],
                  [la.get("cpu_submit_us", 0), la.get("gpu_exec_us", 0)],
                  color=["#2563eb", "#16a34a"], width=0.5)
    for b, v in zip(bars, [la.get("cpu_submit_us", 0), la.get("gpu_exec_us", 0)]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} us", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("microseconds per launch"); ax.set_title("Launch: submission vs execution")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    tr_rows = res.get("transfer", [])
    xs = [r["mb"] for r in tr_rows if not r["pinned"]]
    for key, col, lab in [("h2d_gbps", "#2563eb", "H2D"), ("d2h_gbps", "#dc2626", "D2H")]:
        ax.plot(xs, [r[key] for r in tr_rows if not r["pinned"]], marker="o", color=col, label=lab + " pageable")
        ax.plot(xs, [r[key] for r in tr_rows if r["pinned"]], marker="s", ls="--", color=col,
                alpha=0.6, label=lab + " pinned")
    ax.set_xscale("log", base=2); ax.set_xticks(xs)
    ax.set_xlabel("buffer (MB)"); ax.set_ylabel("GB/s")
    ax.set_title("Host <-> device bandwidth"); ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig05_launch_transfer.png", facecolor="white"); plt.close(fig)

    # Figure 3 — grid/block sweep + SM distribution
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    ax = axes[0]
    rows = res.get("grid_block", {}).get("rows", [])
    xs = [r["threads"] for r in rows]
    ax.plot(xs, [r["ms"] for r in rows], marker="o", color="#7c3aed", lw=2)
    ax.set_xscale("log", base=2); ax.set_xticks(xs)
    ax.set_xlabel("threads per block"); ax.set_ylabel("vector add time (ms)")
    ax.set_title("Grid / block configuration"); ax.grid(alpha=0.25)

    ax = axes[1]
    sm = res.get("sm_map", [])
    labels = [f"{r['blocks']}" for r in sm]
    ax.bar(labels, [r["distinct_sms"] for r in sm], color="#0891b2", width=0.5)
    ax.axhline(dev.get("sms", 72), color="#dc2626", ls="--", lw=1,
               label=f"{dev.get('sms', 72)} SMs on device")
    ax.set_xlabel("blocks launched"); ax.set_ylabel("distinct SMs used")
    ax.set_title("Block -> SM distribution"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig05_grid_sm.png", facecolor="white"); plt.close(fig)

    # Figure 4 — warp scheduling + divergence + ordering
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    ax = axes[0]
    wc = res.get("warp", {})
    ax.bar(["median", "max"], [wc.get("spread_cycles_median", 0), wc.get("spread_cycles_max", 0)],
           color=["#2563eb", "#f59e0b"], width=0.5)
    ax.set_ylabel("clock cycles"); ax.set_title("Warp start spread on one SM"); ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ins = res.get("instruction", {})
    ax.bar(["divergent", "branch-free"], [ins.get("diverge_ms", 0), ins.get("branchfree_ms", 0)],
           color=["#dc2626", "#16a34a"], width=0.5)
    ax.set_ylabel("ms"); ax.set_title("Warp divergence"); ax.grid(axis="y", alpha=0.25)
    ax = axes[2]
    od = res.get("ordering", {})
    ax.bar(["1 stream", "3 streams"], [od.get("sequential_wall_ms", 0), od.get("concurrent_wall_ms", 0)],
           color=["#64748b", "#2563eb"], width=0.5)
    ax.set_ylabel("wall ms"); ax.set_title("Stream concurrency"); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig05_warp_order.png", facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    print("=" * 64)
    print("GPU kernel execution lifecycle experiments (article 05)")
    print("=" * 64)

    probe_only = bool(os.environ.get("PROBE_ONLY")) or not torch.cuda.is_available()
    if probe_only:
        probe = nvcc_probe(arch="sm_75")
        (RES / "ptxas_probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(probe, indent=2, ensure_ascii=False))
        print("\nOK" if probe["ok"] else "\nCOMPILE FAILED")
        sys.exit(0 if probe["ok"] else 1)

    info = device_info()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("\ncompiling extension ...")
    mod = load_inline(
        name="gpu_exec_ext", cpp_sources=CPP_DECLS, cuda_sources=CUDA_SRC,
        functions=["add_run", "add_run_cfg", "probe_smid_run", "warp_clock_run",
                   "diverge_run", "spin_run"],
        extra_cuda_cflags=["-O3", "-Xptxas", "-v"], verbose=True,
    )
    if os.environ.get("COMPILE_ONLY"):
        print("COMPILE_ONLY: compiled OK, skipping runs")
        print(json.dumps(nvcc_probe(), indent=2, ensure_ascii=False)); return

    res = {"device": info, "ptxas": nvcc_probe().get("stats", {})}
    experiments = [
        ("launch", lambda: exp_launch(mod)),
        ("transfer", lambda: exp_transfer()),
        ("grid_block", lambda: exp_grid_block(mod, info)),
        ("sm_map", lambda: exp_sm_map(mod, info)),
        ("warp", lambda: exp_warp_sched(mod, info)),
        ("instruction", lambda: exp_instruction(mod)),
        ("completion", lambda: exp_completion(mod, info)),
        ("ordering", lambda: exp_ordering(mod, info)),
        ("trace", lambda: exp_vector_add_trace(mod)),
    ]
    for key, fn in experiments:
        print(f"\n--- {key} ---")
        try:
            res[key] = fn()
        except Exception as e:
            print(f"FAILED {key}: {type(e).__name__}: {e}")
            res[key] = {"error": f"{type(e).__name__}: {e}"}

    (RES / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for key in ["transfer", "sm_map"]:
        rows = res.get(key)
        if isinstance(rows, list) and rows:
            with open(RES / f"{key}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    gb = res.get("grid_block")
    if isinstance(gb, dict) and isinstance(gb.get("rows"), list):
        rows = gb["rows"]
        with open(RES / "grid_block.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    print("\n--- figures ---")
    try:
        make_figs(res); print("figures written to", FIGS)
    except Exception as e:
        print(f"FIG FAILED: {type(e).__name__}: {e}")

    print("\nDONE")
    print(json.dumps({k: v for k, v in res.items() if k != "device"}, indent=2, ensure_ascii=False)[:5000])


if __name__ == "__main__":
    main()
