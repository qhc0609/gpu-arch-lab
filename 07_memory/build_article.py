#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build article-04-memory.html from results/results.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))


def n(x, d=1):
    try:
        return f"{float(x):,.{d}f}"
    except Exception:
        return "—"


def find(rows, key, value):
    for row in rows:
        if row.get(key) == value:
            return row
    return {}


def rows_of(key):
    """A failed experiment is stored as {"error": ...}; degrade to an empty list."""
    v = r.get(key)
    return v if isinstance(v, list) else []


coal = {x["stride"]: x for x in rows_of("coalesce")}
cache = {x["kb"]: x for x in rows_of("cache")}
lat = {(x["working_set"], x["mode"]): x for x in rows_of("latency")}
tr = {x["variant"]: x for x in rows_of("transpose")}
bank = r.get("bank") if isinstance(r.get("bank"), dict) else {}
reglocal = r.get("reg_local") if isinstance(r.get("reg_local"), dict) else {}
constldg = r.get("const_ldg") if isinstance(r.get("const_ldg"), dict) else {}
ptxas = r.get("ptxas", {})
dev = r.get("device", {})

# Everything hardware-specific comes from results.json, never from a hardcoded T4.
gname = dev.get("name", "GPU")
gmem = dev.get("global_mem_gb", 0)
gsms = dev.get("sms", 0)
gl2 = dev.get("l2_mb", 0)
gsmem = dev.get("shared_per_sm_kb", 0)
gregs = dev.get("regs_per_sm", 0)
gpeak = dev.get("peak_gbps", 0)
garch = ("Ampere" if "A10" in gname else
         "Turing" if "T4" in gname else
         "Hopper" if "H100" in gname else "这一代架构")

reg_stats = ptxas.get("reg_kernel", {}) if isinstance(ptxas, dict) else {}
local_stats = ptxas.get("local_kernel", {}) if isinstance(ptxas, dict) else {}

coal1 = coal.get(1, {})
coal2 = coal.get(2, {})
coal4 = coal.get(4, {})
coal32 = coal.get(32, {})
coal_ratio = (coal1.get("effective_gbps", 0) / coal32.get("effective_gbps", 1)) if coal32 else 0
coal_pct = (coal1.get("effective_gbps", 0) / gpeak * 100) if (coal1 and gpeak) else 0

l1 = cache.get(32, {})
l2 = cache.get(512, {})
dram = cache.get(131072, {})
cache_ratio = (l1.get("gbps", 0) / dram.get("gbps", 1)) if dram else 0

lat_r4 = lat.get(("4MB (fits L2)", "random"), {})
lat_r64 = lat.get(("64MB (DRAM)", "random"), {})
lat_s64 = lat.get(("64MB (DRAM)", "sequential"), {})
lat_ratio = (lat_r64.get("ns_per_load", 0) / lat_s64.get("ns_per_load", 1)) if lat_s64 else 0

tr_naive = tr.get("naive", {})
tr_shared = tr.get("shared", {})
tr_pad = tr.get("shared+pad", {})
tr_s1 = (tr_naive.get("ms", 0) / tr_shared.get("ms", 1)) if tr_shared else 0
tr_s2 = (tr_naive.get("ms", 0) / tr_pad.get("ms", 1)) if tr_pad else 0

FIG = "https://gcore.jsdelivr.net/gh/qhc0609/gpu-arch-lab@main/07_memory/figs"

HEAD = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta content="width=device-width,initial-scale=1" name="viewport">
<title>显存不是一块硬盘：GPU 的五层内存，各自管什么</title>
</head>
<body style="margin:0; padding:106px 0 0; background:#ffffff">

<div id="wb-toolbar" style="position:fixed; top:0; left:0; right:0; z-index:9998; box-sizing:border-box; max-width:100vw; padding:10px 12px 9px; background:#0f172a; box-shadow:0 2px 14px rgba(0,0,0,0.22); font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif; user-select:none; -webkit-user-select:none; -webkit-tap-highlight-color:transparent">
<div style="max-width:680px; margin:0 auto; display:flex; gap:8px; align-items:stretch">
<button id="wb-btn-rich" type="button" style="flex:1; min-width:0; padding:12px 8px; border:0; border-radius:9px; background:#2563eb; color:#ffffff; font-size:15px; line-height:1.3; font-weight:700; cursor:pointer">一键复制全文（带格式）</button>
<button id="wb-btn-plain" type="button" style="padding:12px 13px; border:1px solid #475569; border-radius:9px; background:transparent; color:#cbd5e1; font-size:14px; line-height:1.3; cursor:pointer">纯文字</button>
</div>
<div style="max-width:680px; margin:8px auto 0; font-size:12px; line-height:1.5; color:#94a3b8">复制后到公众号编辑器粘贴；手机跨 App 可能丢样式，建议电脑端操作。</div>
</div>

<section id="article" style="max-width:680px; margin:0 auto; padding:24px 18px 60px; font-family:-apple-system,BlinkMacSystemFont,'Helvetica Neue','PingFang SC','Microsoft YaHei',sans-serif; font-size:16px; line-height:1.85; color:#2f3339">
<section style="margin:0 0 26px; padding:28px 24px; background:#1e3a8a; border-radius:14px">
<p style="margin:0 0 12px; font-size:13px; line-height:1.6; letter-spacing:2px; color:#bfdbfe">GPU 硬件认知 · 第 04 篇</p>
<p style="margin:0 0 14px; font-size:25px; line-height:1.45; font-weight:700; color:#ffffff">显存不是一块硬盘<br>GPU 的五层内存，各自管什么</p>
<p style="margin:0; font-size:14px; line-height:1.75; color:#dbeafe">{gname} 实测：合并访问 · Shared Memory · Bank Conflict · 寄存器溢出 · L1/L2 · 转置</p>
</section>
"""

H2 = "margin:38px 0 16px; padding:6px 0 6px 14px; border-left:5px solid #1e3a8a; font-size:20px; line-height:1.5; font-weight:700; color:#1e3a8a"
LEAD = "margin:0 0 16px; padding:12px 16px; background:#eff6ff; border-left:4px solid #2563eb; border-radius:0 8px 8px 0; font-size:15px; line-height:1.8; color:#1e3a8a"
P = "margin:0 0 18px; font-size:16px; line-height:1.85; color:#2f3339; text-align:justify"
ORANGE = "margin:0 0 20px; padding:14px 18px; background:#fff7ed; border:1px solid #fed7aa; border-radius:10px; font-size:15px; line-height:1.8; color:#7c2d12"
GREEN = "margin:20px 0; padding:14px 18px; background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; font-size:15px; line-height:1.8; color:#166534"
RED = "margin:20px 0; padding:14px 18px; background:#fef2f2; border:1px solid #fecaca; border-radius:10px; font-size:15px; line-height:1.8; color:#991b1b"
CAP = "margin:0 0 22px; font-size:13px; line-height:1.7; color:#64748b; text-align:center"
TH = "padding:8px; border:1px solid #e2e8f0; background:#eff6ff; color:#1e3a8a; font-weight:700; text-align:left"
TD = "padding:8px; border:1px solid #e2e8f0; color:#334155; word-break:break-all"
TABLE = "width:100%; border-collapse:collapse; margin:0 0 8px; font-size:13px"
CODE = "margin:0 0 10px; padding:14px 16px; background:#0f172a; color:#e2e8f0; border-radius:8px; font-family:ui-monospace,Menlo,Consolas,monospace; font-size:12.5px; line-height:1.75; white-space:pre-wrap; word-break:break-all"


def table(headers, rows):
    h = "".join(f'<th style="{TH}">{x}</th>' for x in headers)
    body = ""
    for row in rows:
        body += "<tr>" + "".join(f'<td style="{TD}">{x}</td>' for x in row) + "</tr>"
    return f'<table style="{TABLE}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def h2(num, title):
    return f'<p style="{H2}">{num} · {title}</p>'


def lead(text):
    return f'<p style="{LEAD}">{text}</p>'


def p(text):
    return f'<p style="{P}">{text}</p>'


def green(text):
    return f'<p style="{GREEN}">结论：{text}</p>'


def img(src, alt, cap):
    return (f'<p style="margin:24px 0 8px"><img src="{src}" style="width:100%; border-radius:10px; border:1px solid #e2e8f0" alt="{alt}"></p>'
            f'<p style="{CAP}">▲ {cap}</p>')


body = []
body.append(HEAD)

body.append(f'''<p style="{ORANGE}">同一张 4096×4096 的矩阵转置，最朴素的写法 <strong>{n(tr_naive.get("ms"),2)} 毫秒</strong>；把数据先搬进 shared memory，<strong>{n(tr_shared.get("ms"),2)} 毫秒</strong>；只给 shared memory 加一列 padding，<strong>{n(tr_pad.get("ms"),2)} 毫秒</strong>。<strong>{n(tr_s2,1)} 倍</strong>。</p>''')
body.append(f'''<p style="{ORANGE}">这不是"显存更快"或"代码更玄"的问题，是数据走错了路：该合并的没合并，该进 shared 的没进，该留在寄存器的被赶到了 local memory。这篇把 GPU 的内存层次一层层拆开，每一层都配一个用 PyTorch + CUDA 就能复现的实验。</p>''')

body.append(h2("01", "为什么 GPU 需要独立的内存体系？"))
body.append(lead('CPU 怕“等太久”，GPU 怕“吃不饱”。目标不同，内存体系就长得不一样。'))
body.append(p('CPU 上大部分时间花在少数几个线程的延迟上：分支预测、乱序执行、大容量 cache，都是为了让一条指令尽快拿到数据。GPU 反过来，它同时挂着几万个线程，单个线程慢一点没关系，只要同一时刻有足够多的线程在干活，把延迟盖住就行。'))
body.append(p('所以 GPU 的内存不是“一层 cache 打天下”，而是分层的：寄存器在 SM 里，shared memory 和 L1 在 SM 里，L2 在整个芯片里，显存（global memory）在外面。越靠近 SM 越快、越小、越贵；越往外越慢、越大、越便宜。'))
body.append(f'''<p style="{P}">这张 {gname} 的账本：<strong>{gsms} 个 SM、{gmem} GB 显存、L2 {n(gl2,1)} MB、每 SM {n(gsmem,0)} KB shared/L1、每 SM {gregs//1024} K 个 32-bit 寄存器</strong>。显存带宽标称 {gpeak} GB/s，单次访问延迟几百个周期；寄存器访问只要 1 个周期。两者差了三个数量级。</p>''')
body.append(green('GPU 的内存体系不是“缓存越大越好”，而是“让大多数访问落在离 SM 最近的那一层”。下面每一节，都是这句话的一个具体侧面。'))

body.append(h2("02", "GPU Global Memory"))
body.append(lead('显存是仓库：容量最大，跑一趟最慢。优化它的第一件事，不是换更快的显存，是让一个 warp 的 32 个人一次搬一整箱。'))
body.append(p(f'Global memory 就是平时说的“显存”，所有线程都能访问，本次实测的 {gname} 上是 {gmem} GB，标称带宽 {gpeak} GB/s。它的容量足够放整个模型，但延迟高：一次访问要几百个周期，而且必须经过 L2。'))
body.append(p('GPU 访问显存的最小单位不是 4 字节，而是 32 字节的 sector（一次抓取 32B）。一个 warp 有 32 个线程，如果它们访问的地址是连续的 128 字节，硬件只需要抓 4 个 sector，32 个线程的数据一次到位；如果地址东一个西一个，每个线程都要单独抓 sector，抓回来的大部分字节还用不上。'))
body.append(p('实验很直接：把 128MB 的数组复制一遍，只改读取端的步长。步长 1 是连续读，步长 32 是每隔 32 个 float 读一个。写端始终连续。'))
rows = []
for s in [1, 2, 4, 8, 16, 32]:
    x = coal.get(s, {})
    rows.append([f"stride={s}", n(x.get("ms"), 3), n(x.get("effective_gbps"), 1), f'{x.get("read_amplification", "—")}×'])
body.append(table(["读取步长", "耗时（ms）", "有效带宽（GB/s）", "读放大"], rows))
body.append(img(f"{FIG}/fig04_coalesce_bank.png", "图 1｜左：不同步长的有效带宽；右：shared memory 的 bank conflict", "图 1｜左：不同步长的有效带宽；右：shared memory 的 bank conflict"))
body.append(f'''<p style="{P}">步长 1 跑到 <strong>{n(coal1.get("effective_gbps"),1)} GB/s</strong>，是标称 {gpeak} GB/s 的 <strong>{n(coal_pct,0)}%</strong>，这个数字对 {gname} 是正常的（复制要读一遍写一遍，实际有效带宽通常只有标称的七到九成）。步长 32 掉到 <strong>{n(coal32.get("effective_gbps"),1)} GB/s</strong>，只有连续读的 <strong>1/{n(coal_ratio,0)}</strong>。</p>''')
body.append(p('原因不是显存变慢了，是每次抓回来的 32B sector 里只有 4B 有用，其余 28B 白搬。步长每加一倍，白搬的比例就加一倍，有效带宽就掉一半——表里 1、2、4、8、16、32 的下降，基本就是这条直线。'))
body.append(green('Global memory 优化的第一原则是“让 warp 的地址连续”。这一条不花钱，只改循环顺序和线程映射，收益却比换一张更贵的卡还大。'))

body.append(h2("03", "GPU Shared Memory"))
body.append(lead(f'Shared memory 是 block 内的一块公共白板：写上去全 block 都能看，速度接近寄存器，但只有 {n(gsmem,0)} KB 量级，而且得自己管。'))
body.append(p(f'每个 block 启动时，可以申请一块 shared memory。它的作用域是这个 block 的所有线程，生命周期也是这个 block：block 结束，内容就没了。{gname} 每个 SM 有 {n(gsmem,0)} KB 的片上 SRAM 可由 shared 使用，shared memory 和 L1 共用这块物理内存——shared 分得多，L1 就少，这是零和的。'))
body.append(p('它解决的问题是“重复访问”：一块数据在 block 内要被用很多次，先从 global 搬到 shared，后面就在片上读，不用每次都跑显存。矩阵乘的分块、转置的 tile、卷积的 halo，都是这个套路。'))
body.append(p('拿转置做例子。4096×4096 的 float 矩阵，朴素写法是每个线程读 in[y][x]，写 out[x][y]。读是连续的，写是列写：warp 内 32 个线程的写地址相隔 4096×4 = 16KB，每次写只用到 4B 的 sector，写端完全没合并。'))
body.append(f'''<p style="{P}">把 32×32 的小块先读进 shared，再按转置后的顺序写出去，读和写就都变成连续的。同一张矩阵，朴素写法 <strong>{n(tr_naive.get("ms"),2)} ms / {n(tr_naive.get("gbps"),0)} GB/s</strong>，shared 版 <strong>{n(tr_shared.get("ms"),2)} ms / {n(tr_shared.get("gbps"),0)} GB/s</strong>，<strong>{n(tr_s1,1)} 倍</strong>。</p>''')
body.append(green('Shared memory 的价值是“把 global 的重复访问变成片上复用”，不是“把数据放进去就快”。如果一块数据只用一次，搬进 shared 反而多一次拷贝。'))

body.append(h2("04", "GPU Register File"))
body.append(lead('寄存器是手里的碗：最快，但只有那么多。碗不够，编译器就把菜放回仓库——那叫 register spill。'))
body.append(p(f'寄存器是每个线程私有的存储，访问延迟 1 个周期，是整条链上最快的一层。{gname} 每个 SM 有 {gregs//1024} K 个 32-bit 寄存器，折合 {gregs*4//1024} KB；每个线程最多用 255 个。寄存器用量直接决定一个 SM 能同时挂多少个 warp：用得多，能挂的 block 就少，occupancy 就低。'))
body.append(p('编译器很愿意把小的、索引固定的数组放进寄存器。但只要你写了一个大数组，或者用运行时才确定的索引去访问它，编译器就会把这个数组放到 local memory（下一节），因为寄存器没法动态索引。'))
body.append(p('实验用两个 kernel：一个用 32 个累加器、256 次展开的 FMA，另一个用 256 个 float 的数组、运行时索引、禁止展开。两个 kernel 都让每个线程做 256 次乘加，差别只在“数组放哪”。'))
rows = [
    ["reg_kernel（32 个累加器）", n(reglocal.get("reg_ms"), 3), f'{reg_stats.get("registers", "—")}', f'{reg_stats.get("stack_frame_bytes", 0)} B'],
    ["local_kernel（256 元素数组）", n(reglocal.get("local_ms"), 3), f'{local_stats.get("registers", "—")}', f'{local_stats.get("stack_frame_bytes", "—")} B'],
]
body.append(table(["内核", "耗时（ms）", "ptxas 寄存器数", "stack frame"], rows))
body.append(f'''<p style="{P}">local 版慢了 <strong>{n(reglocal.get("slowdown"),1)} 倍</strong>。慢的不是指令：两个 kernel 的乘加次数一样，local 版甚至更少。慢的是每次访问数组都要先算地址、再去 local memory 取——而 local memory 物理上在显存里，只是每线程私有、带 L1/L2 缓存。</p>''')
body.append(green('寄存器是“手里的盘子”，能放寄存器就别放数组；数组一大、索引一动态，编译器就把它赶到 local memory。先看 ptxas 的寄存器数和 stack frame，再谈优化。'))

body.append(h2("05", "GPU Local Memory"))
body.append(lead('Local memory 名字骗人：它不“local”，物理上就在显存里，只是每个线程一块私有栈帧。'))
body.append(p('Local memory 是每个线程私有的栈空间，放在 global memory 里，按 32-bit 对齐，访问要经过 L1/L2。它通常由四种情况触发：数组太大、寄存器不够（spill）、数组用运行时索引、对数组取地址。'))
body.append(p('它最坑的地方不是慢，是“不可合并”：每个线程的栈帧是分开的，warp 内 32 个线程访问同一个数组的同一个下标，地址却相隔一个栈帧的大小，硬件没法把它们合成一次事务。所以 local memory 的带宽通常只有 global 的几分之一。'))
body.append(f'''<p style="{P}">上一节那个 local_kernel 就是例子：256 个 float 的数组，运行时索引，ptxas 给了 <strong>{local_stats.get("stack_frame_bytes", "—")} B</strong> 的 stack frame。它比寄存器版慢 <strong>{n(reglocal.get("slowdown"),1)} 倍</strong>，而且这个差距会随着数组变大继续拉大。</p>''')
body.append(p('解决方向很明确：能放 shared 的大数组放 shared；能用常量索引的循环尽量展开；必须动态索引的，把数组压小，或者改成“分块 + 固定索引”；实在不行，用 __launch_bounds__ 限制寄存器，让 occupancy 别掉得太狠。'))
body.append(green('看到 local memory 的 stack frame，先别调指令，先看是不是数组太大、索引太动态。Local memory 是“寄存器的溢出区”，不是一块可以随便用的内存。'))

body.append(h2("06", "Constant Memory 和 Texture Memory"))
body.append(lead('Constant 像公告栏：所有人看同一张纸时，广播最划算；texture 像贴了“只读”标签的货架，走只读缓存。'))
body.append(p('Constant memory 是 64KB 的只读空间，所有线程共享。它最快的情况是“warp 内 32 个线程读同一个地址”——硬件一次广播给 32 个人，不产生额外事务。如果 32 个线程读 32 个不同地址，它就会串行化，反而慢。所以它适合放 kernel 参数、卷积核、查找表这类“大家读同一份”的数据。'))
body.append(p(f'Texture memory 是另一条只读路径，原本为 2D/3D 图像设计，有空间局部性优化和边界处理。{garch} 这一代，texture cache 和 L1 已经统一，所以“用 texture 就一定快”的说法不成立；真正有用的是 2D 局部性和插值这些硬件功能。PyTorch/CUDA 里更常用的是 __ldg，显式走只读缓存。'))
body.append(f'''<p style="{P}">实验一：constant 广播 vs global 广播。1M 个线程都读下标 0 的同一个值，constant 版 <strong>{n(constldg.get("const_ms"),3)} ms</strong>，global 版 <strong>{n(constldg.get("global_broadcast_ms"),3)} ms</strong>，<strong>{n(constldg.get("const_speedup"),2)} 倍</strong>。实验二：普通 copy vs __ldg copy，<strong>{n(constldg.get("copy_ms"),3)} ms vs {n(constldg.get("ldg_ms"),3)} ms</strong>，<strong>{n(constldg.get("ldg_speedup"),2)} 倍</strong>。</p>''')
body.append(f'''<p style="{P}">这个结果值得停一下：两项都是打平，不是实验失败。单地址广播时，global 读在 L1 里同样只抓一个 sector、同样把同一份数据给整个 warp；纯流式复制时，普通 load 和 __ldg 走的是同一条片上路径。所以别把“换成 constant / 加上 __ldg”当成优化手段。constant 真正值钱的地方是编译期已知、不占 L1 数据带宽、不占寄存器；__ldg 真正值钱的地方是只读语义允许绕过一部分一致性检查——这些收益要在带宽受限、缓存争用的真实 kernel 里才看得出来。</p>''')
body.append(green('这次实测两项都是 1.00 倍上下：把 __constant__ 或 __ldg 当作“免费加速”是错的。它们改变的是数据路径和编译行为，不是让晶体管变快。先看瓶颈在哪，再决定用不用。'))

body.append(h2("07", "L1 Cache 与 L2 Cache"))
body.append(lead('L1 是办公桌抽屉，L2 是楼层仓库。先摸抽屉，再跑仓库，最后才去楼下大库房。'))
body.append(p(f'{gname} 每 SM 有 {n(gsmem,0)} KB 的 L1/shared 共用 SRAM，整个芯片有 {n(gl2,0)} MB 的 L2。L1 命中大约 20–30 个周期，L2 大约 200 个周期，显存要几百个周期。L1 是每个 SM 私有的，L2 是所有 SM 共享的。'))
body.append(p('测 cache 的办法是“扫工作集”：固定 4096×256 个线程、每个线程读 32 次（每个点都是 128MB 的读流量），只改工作集大小，从 4KB 一路加到 128MB。线程数必须固定——否则 4KB 的小数组只能拉起 4 个 block，测到的是“启动了多少线程”，不是缓存带宽。这是很多人扫工作集扫出反直觉曲线的原因。'))
rows = []
for kb in [4, 32, 128, 512, 2048, 8192, 32768, 131072]:
    x = cache.get(kb, {})
    rows.append([f"{kb} KB", n(x.get("gbps"), 1)])
body.append(table(["工作集", "读带宽（GB/s）"], rows))
body.append(img(f"{FIG}/fig04_cache_latency.png", "图 2｜左：读带宽随工作集变化；右：随机与顺序指针追逐的延迟", "图 2｜左：读带宽随工作集变化；右：随机与顺序指针追逐的延迟"))
_cache_verdict = (f'快了 <strong>{n(cache_ratio,1)} 倍</strong>' if cache_ratio >= 1.1
                  else f'只差 <strong>{n(cache_ratio,2)} 倍</strong>，基本同一量级')
body.append(f'''<p style="{P}">32KB 时 <strong>{n(l1.get("gbps"),1)} GB/s</strong>，512KB 时 <strong>{n(l2.get("gbps"),1)} GB/s</strong>，128MB 时 <strong>{n(dram.get("gbps"),1)} GB/s</strong>。32KB 比 128MB {_cache_verdict}。{gname} 的 L2 有 {n(gl2,0)} MB，工作集越过这条线之后，能明显看到曲线往下走——这就是为什么大模型的 KV Cache、大矩阵的分块，都要算"这块数据放不放得进 L2"。</p>''')
body.append(green('优化 cache 的顺序是“先让数据在 L1 复用，再让 block 之间在 L2 复用，最后才谈 DRAM 带宽”。顺序反了，调什么参数都事倍功半。'))

body.append(h2("08", "GPU 内存访问层次"))
body.append(lead('五层内存不是五个抽屉，是一条有代价的楼梯：越往下越大、越慢、越便宜。'))
body.append(p(f'把前面几节的数字收拢成一张表，GPU 的内存层次就清楚了。注意两件事：第一，shared 和 L1 在 {gname} 上是同一块物理 SRAM，此消彼长；第二，local memory 不在表的最上层，它在最下层，只是“每线程私有”而已。'))
rows = [
    ["寄存器", "每线程私有", f'{gregs*4//1024} KB/SM', "1 cycle", "最高", "编译器"],
    ["Shared / L1", "每 block / 每 SM", f'{n(gsmem,0)} KB/SM', "20–30 cycle", "很高", "程序员 + 硬件"],
    ["L2", "全芯片共享", f'{n(gl2,0)} MB', "~200 cycle", "高", "硬件"],
    ["Global / DRAM", "全设备", f'{gmem} GB', "300–500 cycle", f'{gpeak} GB/s', "程序员"],
    ["Local", "每线程私有", "显存里", "走 L1/L2/DRAM", "低", "编译器"],
    ["Constant", "全设备只读", "64 KB 总量", "广播时 1 cycle", "很高", "程序员"],
    ["Texture", "全设备只读", "走 L1", "~L1", "高", "程序员"],
]
body.append(table(["层次", "作用域", f'{gname} 容量', "延迟", "带宽", "谁管理"], rows))
body.append(p('怎么用这张表？按“访问频率 × 复用距离”放数据：每个线程反复用的私有标量，放寄存器；一个 block 内反复用的 tile，放 shared；跨 block 反复用的权重块，争取留在 L2；只读一遍的流式数据，直接走 global，别折腾。'))
body.append(green('内存层次不是“越多越好”，是“把数据放在刚好够用的那一层”。放高了浪费容量，放低了浪费带宽。'))

body.append(h2("09", "Coalesced Memory Access"))
body.append(lead('合并访问不是一条指令，是一个 warp 的 32 个人把地址排成一条线。'))
body.append(p('GPU 的显存事务按 32B sector 抓取。一个 warp 的 32 个线程，如果访问连续 128B，硬件抓 4 个 sector 就够；如果每个线程访问相隔 128B 的地址，就要抓 32 个 sector，每个 sector 只用 4B。前者叫合并访问（coalesced），后者叫跨步访问（strided）。'))
body.append(p('写代码时记住三件事：让 threadIdx.x 对应最内层、最连续的维度；结构体数组（AoS）改成数组结构体（SoA）；矩阵转置、卷积这种会改变访问方向的算子，用 shared memory 做 tile，把跨步读/写变成连续读/写。'))
body.append(f'''<p style="{P}">第 02 节那张表就是合并访问的体检报告：stride=1 时 <strong>{n(coal1.get("effective_gbps"),1)} GB/s</strong>，stride=2 掉到 <strong>{n(coal2.get("effective_gbps"),1)}</strong>，stride=4 掉到 <strong>{n(coal4.get("effective_gbps"),1)}</strong>，stride=32 只剩 <strong>{n(coal32.get("effective_gbps"),1)}</strong>。每一步都只改了地址，没有改指令数。</p>''')
body.append(green('合并访问是 GPU 性能的第一道门。门没进，后面 shared、register、constant 都白搭；门进了，很多问题不用优化就自己消失了。'))

body.append(h2("10", "GPU Memory Bank Conflict"))
body.append(lead('Shared memory 有 32 个抽屉，32 个人同时开同一个抽屉，就得排队——这叫 bank conflict。'))
body.append(p('Shared memory 被切成 32 个 bank，每个 bank 4 字节宽，连续地址轮流落在 32 个 bank 上。一个 warp 的 32 个线程如果同时访问 32 个不同的 bank，一次就能完成；如果都访问同一个 bank 的不同地址，硬件只能串行化，32 次才能完成。注意：如果 32 个线程访问的是同一个地址，硬件会广播，不算冲突。'))
body.append(p('最典型的翻车现场是 32×32 的 tile 转置：读 tile[tx][ty] 时，地址是 tx*32+ty，bank = (tx*32+ty) % 32 = ty，32 个线程全撞在同一个 bank 上。把数组改成 [32][33]，地址变成 tx*33+ty，bank = (tx+ty) % 32，正好铺满 32 个 bank，冲突消失。'))
body.append(f'''<p style="{P}">实验：一个 block、32×8 个线程，反复读同一列 20 万次。无 padding 时 <strong>{n(bank.get("conflict_ms"),2)} ms</strong>，加一列 padding 后 <strong>{n(bank.get("padded_ms"),2)} ms</strong>，<strong>{n(bank.get("speedup"),1)} 倍</strong>。代码只改了一个数组维度：<code>float s[32][32]</code> → <code>float s[32][33]</code>。</p>''')
body.append(green('Bank conflict 是 shared memory 的“隐形税”，一个 padding 就能退掉。写 shared 数组时，先问一句：32 个线程的地址，落在 32 个不同的 bank 上了吗？'))

body.append(h2("11", "显存带宽与内存访问延迟"))
body.append(lead('带宽是“每秒能搬多少箱”，延迟是“搬一箱要多久”。GPU 用几万个线程，把后者藏起来；但依赖链藏不住。'))
body.append(p('带宽决定大批量流式任务的 roof：你最多能把多少数据喂给计算单元。延迟决定小批量、依赖链任务的下限：每次访问都要等前一次的结果，线程再多也没用。GPU 隐藏延迟的办法是“多挂 warp”：一个 warp 等数据，调度器就切到另一个 warp，只要可挂的 warp 够多，SM 就不会闲着。'))
body.append(p('测带宽用大数组连续读；测延迟用指针追逐：每个线程沿着 next[idx] 一条链往下走，下一次地址依赖上一次的结果，硬件没法预取，也没法合并。'))
rows = []
for key in [("4MB (fits L2)", "random"), ("4MB (fits L2)", "sequential"), ("64MB (DRAM)", "random"), ("64MB (DRAM)", "sequential")]:
    x = lat.get(key, {})
    rows.append([key[0], key[1], n(x.get("ns_per_load"), 1)])
body.append(table(["工作集", "访问方式", "每次依赖访问（ns）"], rows))
body.append(f'''<p style="{P}">4MB 的随机追逐 <strong>{n(lat_r4.get("ns_per_load"),1)} ns</strong>，4MB 落在 {gname} 的 {n(gl2,0)} MB L2 里；64MB 的随机追逐 <strong>{n(lat_r64.get("ns_per_load"),1)} ns</strong>，掉到显存；同样 64MB，顺序追逐 <strong>{n(lat_s64.get("ns_per_load"),1)} ns</strong>，快了 <strong>{n(lat_ratio,1)} 倍</strong>。注意顺序版用的是完全相同的 kernel，只把 next 数组从随机排列换成 i+1 的链式地址——指令一模一样，变的只有地址序列。顺序访问让一个 warp 的线程走相邻地址，被合并和 cache 掩盖了大部分延迟；随机访问把延迟赤裸裸地暴露出来。</p>''')
body.append(green('带宽决定“大批量流式”的上限，延迟决定“依赖链/小批量”的上限。先看你的访问是哪种，再决定是加 occupancy、改合并，还是换算法。'))

body.append(h2("12", "工程实验：比较不同内存访问方式的 GPU 计算性能"))
body.append(lead('同一张矩阵，三种写法，每次只改一个变量：先修写合并，再修 bank conflict。'))
body.append(p('实验对象是 4096×4096 的 float 矩阵转置，数据量 64MB，读一遍写一遍共 128MB。三个版本：naive 直接读 in[y][x] 写 out[x][y]；shared 先把 32×32 tile 读进 shared，再转置写出；shared+pad 在 shared 数组上多加一列。block 固定 32×32，每种跑 10 次取最快，结果和 PyTorch 的 <code>x.t().contiguous()</code> 逐元素比对。'))
rows = []
for name in ["naive", "shared", "shared+pad"]:
    x = tr.get(name, {})
    rows.append([name, n(x.get("ms"), 2), n(x.get("gbps"), 0), "✓" if x.get("correct") else "✗"])
body.append(table(["版本", "耗时（ms）", "有效带宽（GB/s）", "结果正确"], rows))
body.append(img(f"{FIG}/fig04_transpose.png", "图 3｜4096×4096 转置的三个版本", "图 3｜4096×4096 转置的三个版本"))
body.append(f'''<p style="{P}">naive 的读是连续的，写是列写：warp 内 32 个线程写地址相隔 16KB，每次只用到 4B sector。shared 版把读和写都变成连续，带宽从 <strong>{n(tr_naive.get("gbps"),0)} GB/s</strong> 提到 <strong>{n(tr_shared.get("gbps"),0)} GB/s</strong>。但 shared 版还有 bank conflict：读 tile[tx][ty] 时 32 个线程全撞一个 bank；加一列 padding 后，带宽再提到 <strong>{n(tr_pad.get("gbps"),0)} GB/s</strong>，总加速 <strong>{n(tr_s2,1)} 倍</strong>。</p>''')
body.append(p('这三个版本正好对应前三节：naive 暴露 global 的写不合并；shared 用片上复用把读和写都修好；padding 退掉 shared 的 bank conflict。每一步都只改一个变量，所以每一步的收益都能单独归因。'))
body.append(green('工程实验的价值不在“最后快了多少倍”，在“每一步为什么快、下一步该改哪里”。转置只是一个载体，换成 GEMM、卷积、Attention，套路是一样的。'))

body.append(h2("13", "实验交付：GPU 内存层次架构图及内存访问性能测试报告"))
body.append(lead('一张图、一张表、一条复现命令。数字能复算，结论有边界。'))
body.append(img(f"{FIG}/fig04_hierarchy.png", f"图 4｜{gname} 的 GPU 内存层次", f"图 4｜{gname} 的 GPU 内存层次"))
body.append(p(f'先看架构图。左边是五层存储，右边是一个 SM 的内部：寄存器和 shared/L1 都在 SM 里，L2 在芯片里，global 在芯片外。{gname} 上 shared 和 L1 共用片上 SRAM，所以“shared 用多了，L1 就少了”不是比喻，是物理事实。'))
rows = [
    ["合并访问", "stride 1 → 32", f'{n(coal1.get("effective_gbps"),0)} → {n(coal32.get("effective_gbps"),0)} GB/s', "地址连续，sector 不浪费"],
    ["Shared 复用", "naive → shared", f'{n(tr_naive.get("ms"),1)} → {n(tr_shared.get("ms"),1)} ms', "把列写变成连续写"],
    ["Bank padding", "shared → padded", f'{n(tr_shared.get("ms"),1)} → {n(tr_pad.get("ms"),1)} ms', "32 个 bank 铺满"],
    ["寄存器 vs Local", "reg → local", f'{n(reglocal.get("reg_ms"),2)} → {n(reglocal.get("local_ms"),2)} ms', "动态索引把数组赶到显存"],
    ["Constant 广播", "global → const", f'{n(constldg.get("const_speedup"),2)}×', "实测打平：L1 同样广播"],
    ["L1 vs DRAM", "32KB → 128MB", f'{n(l1.get("gbps"),0)} → {n(dram.get("gbps"),0)} GB/s', "工作集超过 L2"],
]
body.append(table(["实验", "对比", "结果", "原因"], rows))
body.append(f'''<p style="{P}">复现只要三步，代码在仓库 <code>07_memory/</code>：</p>''')
body.append(f'''<p style="{CODE}">git clone https://github.com/qhc0609/gpu-arch-lab.git<br>cd gpu-arch-lab/07_memory<br>python run_experiments.py</p>''')
body.append(p(f'报告里也要写清楚“测不出来”的部分：本次是魔搭 DSW 的独占 {gname} 实例，不是 Kaggle 那种多人共享卡，但 GPU 频率仍会随温度和功耗波动，同一配置单次抖动可能到 1.2–1.8 倍，所以正文报的是 10–20 次里的最快值；不同架构的 L2 大小、shared/L1 划分、bank 宽度都不一样，绝对数字不能直接搬到别的卡上，但“合并 > shared 复用 > bank padding > 指令”这个顺序是通用的。'))
body.append(p('最后留一张处方。下次遇到一个 GPU 算子慢，按这张表从上往下问，基本能定位到该动哪一层：'))
rows = [
    ["warp 内地址不连续", "Global / 合并访问", "改线程映射、SoA、tile", "2–32×"],
    ["同一块数据反复读", "Shared memory", "搬进 shared，block 内复用", "2–10×"],
    ["shared 读写排队", "Bank", "padding、换访问顺序", "2–32×"],
    ["寄存器不够、数组动态索引", "Register / Local", "缩小数组、展开、改 shared", "2–10×"],
    ["所有线程读同一份只读数据", "Constant", "放 __constant__，利用广播", "1–5×"],
    ["工作集超过 L2", "L2 / DRAM", "分块、提高复用、减少流量", "1.5–3×"],
]
body.append(table(["症状", "该动哪一层", "方法", "预期收益"], rows))
body.append(green(f'GPU 内存体系不是背出来的，是量出来的。先看地址怎么走，再看数据放哪层，最后才看指令。顺序对了，一张 {gname} 也能把该拿的性能拿到手。'))

body.append(f'''<p style="margin:30px 0 0; padding:16px 18px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; font-size:13.5px; line-height:1.85; color:#475569">实验代码、原始 CSV 与完整报告：<br><a href="https://github.com/qhc0609/gpu-arch-lab/tree/main/07_memory" style="color:#2563eb; text-decoration:none">github.com/qhc0609/gpu-arch-lab · 07_memory</a><br>平台：魔搭 DSW · {gname} · {gmem} GB · {gsms} SM · L2 {n(gl2,0)} MB · CUDA {dev["cuda"]} · PyTorch {dev["torch"]}</p>''')

body.append('''</section>

<div id="wb-toast" style="display:none; position:fixed; left:50%; top:118px; transform:translateX(-50%); z-index:9999; max-width:88vw; padding:12px 20px; border-radius:10px; background:#16a34a; color:#ffffff; font-size:15px; line-height:1.5; font-weight:700; text-align:center; box-shadow:0 6px 18px rgba(0,0,0,0.28); user-select:none; -webkit-user-select:none"></div>

<script>
(function () {
  var art = document.getElementById('article');
  var toast = document.getElementById('wb-toast');
  var timer = null;
  function show(msg, ok) {
    toast.textContent = msg;
    toast.style.background = ok ? '#16a34a' : '#dc2626';
    toast.style.display = 'block';
    if (timer) clearTimeout(timer);
    timer = setTimeout(function () { toast.style.display = 'none'; }, 2800);
  }
  function selectAndCopy(node) {
    var sel = window.getSelection();
    var range = document.createRange();
    range.selectNodeContents(node);
    sel.removeAllRanges();
    sel.addRange(range);
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    return { ok: ok, sel: sel };
  }
  function buildHtml() {
    return '<div style="' + art.style.cssText + '">' + art.innerHTML + '</div>';
  }
  function fallbackSelect() {
    var sel = window.getSelection();
    var range = document.createRange();
    range.selectNodeContents(art);
    sel.removeAllRanges();
    sel.addRange(range);
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    try { sel.removeAllRanges(); } catch (e) {}
    return ok;
  }
  function copyRich() {
    if (navigator.clipboard && window.ClipboardItem) {
      try {
        var html = buildHtml();
        var item = new ClipboardItem({
          'text/html': new Blob([html], { type: 'text/html' }),
          'text/plain': new Blob([art.innerText], { type: 'text/plain' })
        });
        navigator.clipboard.write([item]).then(function () {
          show('已复制带格式全文，去公众号编辑器粘贴吧', true);
        }).catch(function () {
          (function(){var ok=fallbackSelect();show(ok?'已复制（兼容模式），去公众号粘贴吧':'复制失败：请长按正文全选复制',ok);})();
        });
        return;
      } catch (e) {}
    }
    (function(){var ok=fallbackSelect();show(ok?'已复制（兼容模式），去公众号粘贴吧':'复制失败：请长按正文全选复制',ok);})();
  }
  function plainFallback(t) {
    var ta = document.createElement('textarea');
    ta.value = t;
    ta.style.cssText = 'position:fixed;left:-9999px;top:0;';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    document.body.removeChild(ta);
    show(ok ? '已复制纯文字' : '复制失败，请长按正文全选复制', ok);
  }
  function copyPlain() {
    var text = art.innerText;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        show('已复制纯文字', true);
      }).catch(function () { plainFallback(text); });
    } else {
      plainFallback(text);
    }
  }
  document.getElementById('wb-btn-rich').addEventListener('click', copyRich);
  document.getElementById('wb-btn-plain').addEventListener('click', copyPlain);
})();
</script>
</body>
</html>''')

html = "".join(body)
(ROOT / "article-04-memory.html").write_text(html, encoding="utf-8")
print("wrote", ROOT / "article-04-memory.html", len(html), "chars")
