#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regenerate figs/*.png from results/results.json without a GPU or torch.

Run: python build_figures.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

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
        cx = x0 + (a + b / 2) * scale
        ax.add_patch(FancyBboxPatch((x0 + a * scale, 0.95), b * scale, 0.5,
                                    boxstyle="round,pad=0.004", facecolor=col,
                                    edgecolor="#334155", lw=1))
        if b * scale < 0.09:  # narrow segment: put the label above with a leader
            ax.annotate(f"{lab}\n{b:.3f} ms", xy=(cx, 1.45), xytext=(cx, 2.0),
                        ha="center", va="bottom", fontsize=8.5,
                        arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8))
        else:
            ax.text(cx, 1.20, f"{lab}\n{b:.3f} ms", ha="center", va="center", fontsize=8.5)

    cpus = [
        (0, h2d, f"submit copies\n{tr.get('cpu_h2d_submit_us', 0):.0f} us", "#e0e7ff"),
        (h2d, k, f"launch call\n{tr.get('cpu_launch_call_us', 0):.0f} us", "#dcfce7"),
        (h2d + k, d2h, f"submit D2H\n{tr.get('cpu_d2h_submit_us', 0):.0f} us", "#fef3c7"),
    ]
    for a, b, lab, col in cpus:
        cx = x0 + (a + b / 2) * scale
        ax.add_patch(FancyBboxPatch((x0 + a * scale, 2.1), max(b * scale, 0.06), 0.5,
                                    boxstyle="round,pad=0.004", facecolor=col,
                                    edgecolor="#334155", lw=1))
        if b * scale < 0.10:
            ax.annotate(lab, xy=(cx, 2.1), xytext=(cx, 2.72),
                        ha="center", va="bottom", fontsize=8,
                        arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8))
        else:
            ax.text(cx, 2.35, lab, ha="center", va="center", fontsize=8)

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



if __name__ == "__main__":
    res = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    make_figs(res)
    print("figures written to", FIGS)
