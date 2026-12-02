#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_article.py —— 从 results/results.json 生成第 05 篇公众号 HTML。

第 05 篇《GPU 计算执行机制：GPU 如何完成一次 Kernel 执行》
13 节大纲，正式教科书体例：概念 → 方法 → 分析 → 结论。

运行：python build_article.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
D = RES.get("device", {})
NAME = D.get("name", "NVIDIA A10")
SM = D.get("sms", 72)
MEM = D.get("global_mem_gb", 22.3)
CC = D.get("cc", "8.6")
CLK = D.get("clock_mhz", 1695)
TORCH = D.get("torch", "2.13.0+cu130")
CUDA = D.get("cuda", "13.0")

BASE = "https://raw.githubusercontent.com/qhc0609/gpu-arch-lab/main/08_kernel_exec/figs/"

# ---------------------------------------------------------------- style atoms
P = 'margin:16px 0;'
H2 = ('font-size:20px;font-weight:700;color:#ffffff;line-height:1.45;margin:34px 0 16px;'
      'padding:12px 16px;background:#1e3a8a;border-radius:8px;')
H3 = 'font-size:16px;font-weight:700;color:#111827;margin:24px 0 10px;'
TBL = ('border-collapse:collapse;width:100%;margin:16px 0;font-size:14px;'
       'line-height:1.65;')
TH = ('border:1px solid #d8dde5;background:#f1f5f9;padding:9px 10px;'
      'text-align:left;font-weight:700;color:#111827;')
TD = 'border:1px solid #d8dde5;padding:9px 10px;color:#374151;'
TD_L = TD + 'font-weight:700;color:#111827;'
BOX = ('margin:18px 0;padding:14px 16px;background:#f0fdf4;'
       'border-left:4px solid #16a34a;border-radius:5px;font-size:15px;'
       'line-height:1.8;color:#14532d;')
NOTE = ('margin:16px 0;padding:12px 15px;background:#f8fafc;'
        'border-left:4px solid #64748b;border-radius:5px;font-size:14px;'
        'line-height:1.8;color:#334155;')
FIG = ('max-width:100%;height:auto;display:block;margin:10px auto 6px;'
       'border-radius:5px;')
CAP = 'font-size:13px;color:#6b7280;text-align:center;margin:6px 0 20px;line-height:1.6;'
CODE = ('background:#f6f8fa;border-radius:6px;padding:13px 15px;overflow-x:auto;'
        'margin:14px 0;font-family:Consolas,Monaco,monospace;font-size:13px;'
        'line-height:1.65;color:#24292e;')
KW = 'font-weight:700;color:#111827;'


def p(t):
    return f'<p style="{P}">{t}</p>'


def h2(n, t):
    return f'<p style="{H2}">{n:02d} · {t}</p>'


def h3(t):
    return f'<p style="{H3}">{t}</p>'


def table(headers, rows, first_bold=False):
    out = [f'<table style="{TBL}"><thead><tr>']
    for hd in headers:
        out.append(f'<th style="{TH}">{hd}</th>')
    out.append('</tr></thead><tbody>')
    for r in rows:
        out.append('<tr>')
        for i, c in enumerate(r):
            st = TD_L if (first_bold and i == 0) else TD
            out.append(f'<td style="{st}">{c}</td>')
        out.append('</tr>')
    out.append('</tbody></table>')
    return ''.join(out)


def conclusion(t):
    return f'<p style="{BOX}"><strong style="color:#14532d;">结论：</strong>{t}</p>'


def note(t):
    return f'<p style="{NOTE}">{t}</p>'


def fig(name, caption):
    return (f'<p style="margin:14px 0 0;"><img src="{BASE}{name}" '
            f'alt="{caption}" style="{FIG}"></p>'
            f'<p style="{CAP}">▲ {caption}</p>')


def code(t):
    return f'<pre style="{CODE}">{t}</pre>'


# ---------------------------------------------------------------- measured values
LA = RES.get("launch", {})
TR = RES.get("transfer", [])
GB = RES.get("grid_block", {})
SMAP = RES.get("sm_map", [])
WC = RES.get("warp", {})
INS = RES.get("instruction", {})
CP = RES.get("completion", {})
OD = RES.get("ordering", {})
TC = RES.get("trace", {})


def tr_row(mb, pinned, key):
    for r in TR:
        if r["mb"] == mb and r["pinned"] == pinned:
            return r[key]
    return 0


pin64_h, pin64_d = tr_row(64, True, "h2d_gbps"), tr_row(64, True, "d2h_gbps")
pag64_h, pag64_d = tr_row(64, False, "h2d_gbps"), tr_row(64, False, "d2h_gbps")

# ---------------------------------------------------------------- article body
B = []

# header
B.append(f'''<section style="margin:0 0 26px;padding:28px 24px;background:#1e3a8a;border-radius:14px">
<p style="margin:0 0 12px;font-size:13px;line-height:1.6;letter-spacing:2px;color:#bfdbfe">GPU 硬件认知 · 第 05 篇</p>
<p style="margin:0 0 14px;font-size:25px;line-height:1.45;font-weight:700;color:#ffffff">GPU 计算执行机制<br>GPU 如何完成一次 Kernel 执行</p>
<p style="margin:0;font-size:14px;line-height:1.75;color:#dbeafe">NVIDIA A10 实测：Kernel Launch · Grid/Block 配置 · Block→SM 分配 · Warp 调度 · 指令执行 · 完成通知 · 流同步 · Vector Add 全流程</p>
</section>''')

B.append(p('上一篇拆解了 GPU 的内存层次，回答的是"数据放在哪里"。本篇回答另一个问题：'
           '<strong style="' + KW + '">一次计算任务从 CPU 提交出去，到 GPU 算完、CPU 拿到结果，中间究竟发生了什么。</strong>'
           '全文以最朴素的 Vector Add（向量加法）为主线，逐段拆解这条路径，每一段都给出在 '
           f'{NAME} 上的实测数据。'))

B.append(note(f'实验平台：魔搭 DSW · {NAME} · {MEM} GB · {SM} SM · 计算能力 {CC} · '
              f'CUDA {CUDA} · PyTorch {TORCH}。所有数字来自 08_kernel_exec/results/results.json，'
              '每个配置预热 2–3 次、重复 10–20 次，正文取最快值。'))

# 01
B.append(h2(1, '什么是 GPU Kernel'))
B.append(p('<strong style="' + KW + '">定义 1.1（Kernel）</strong>　Kernel 是在 GPU 设备上执行的一个函数，'
           '由主机端调用，被实例化为大量线程并行执行。它与普通 C/C++ 函数有三点本质区别：'
           '其一，调用后立即返回，不等待执行完成；其二，函数体描述的是<strong style="' + KW + '">单个线程</strong>的行为，'
           '而非整批数据；其三，同一函数的所有线程执行同一段指令流（SIMT），差异仅在于各自的线程编号与数据。'))
B.append(p('本文反复使用的 Vector Add 定义如下。每个线程负责一个数组元素，读取 a[i] 与 b[i]，写出 c[i]：'))
B.append(code('__global__ void add_kernel(const float* a, const float* b,\n'
              '                           float* c, int n) {\n'
              '  int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
              '  if (i < n) c[i] = a[i] + b[i];\n'
              '}'))
_correct_cn = '一致' if TC.get('correct') else '不一致'
B.append(p('<strong style="' + KW + '">方法</strong>　该 kernel 用 '
           f'{TC.get("elements", 16777216) // (1 << 20)} M 个 float（单缓冲 '
           f'{TC.get("bytes_per_buffer", 67108864) / 1024**2:.0f} MB）运行，'
           f'与 PyTorch 的 a + b 逐元素比对，结果为 '
           f'<strong style="' + KW + '">{_correct_cn}</strong>。'
           '后续所有实验都建立在这个可验证的 kernel 之上。'))
B.append(conclusion('Kernel 不是"一段跑在显卡上的代码"这么简单，它是一次并行计算的<strong style="' + KW + '">模板</strong>：'
                    '主机端只调用一次，硬件负责把它展开成成千上万个线程。理解执行机制，就是从这一次的调用开始。'))

# 02
B.append(h2(2, 'CPU Host 与 GPU Device'))
B.append(p('<strong style="' + KW + '">定义 2.1（Host 与 Device）</strong>　CUDA 程序运行在两个不同的执行与存储域中。'
           'Host 指 CPU 及其内存（主机内存），Device 指 GPU 及其显存（设备内存）。二者拥有<strong style="' + KW + '">独立的地址空间</strong>，'
           'GPU 不能直接读取主机内存中的普通数据，CPU 也不能直接解引用显存指针。'))
B.append(p('<strong style="' + KW + '">方法</strong>　数据必须显式搬运。主机内存分两种：由 malloc / new 分配的'
           '<strong style="' + KW + '">可分页内存（pageable）</strong>，以及通过 cudaHostAlloc / pin_memory 分配的'
           '<strong style="' + KW + '">锁页内存（pinned）</strong>。后者被操作系统锁定在物理内存中，'
           'DMA 引擎可以直接按物理地址搬运，不必经过 CPU 中转。'))
B.append(table(['缓冲大小', '可分页 H2D', '锁页 H2D', '可分页 D2H', '锁页 D2H'],
               [[f'{mb} MB', f'{tr_row(mb,False,"h2d_gbps"):.1f} GB/s',
                 f'{tr_row(mb,True,"h2d_gbps"):.1f} GB/s',
                 f'{tr_row(mb,False,"d2h_gbps"):.1f} GB/s',
                 f'{tr_row(mb,True,"d2h_gbps"):.1f} GB/s']
                for mb in [1, 4, 16, 64]], first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　64 MB 缓冲下，锁页内存的 H2D 为 '
           f'{pin64_h:.1f} GB/s，可分页仅 {pag64_h:.1f} GB/s；D2H 为 '
           f'{pin64_d:.1f} GB/s 对 {pag64_d:.1f} GB/s，差距约一倍。'
           f'{NAME} 的 PCIe 链路标称带宽高于此值，实测差距来自协议开销与虚拟化环境，但相对关系稳定：'
           '任何尺寸下锁页都优于可分页。'))
B.append(conclusion('Host 与 Device 是两个独立的域，搬运数据是不可避免的成本。'
                    '<strong style="' + KW + '">用锁页内存</strong>是降低这一成本最直接、最不依赖代码的手段。'))

# 03
B.append(h2(3, 'CUDA 程序执行模型'))
B.append(p('<strong style="' + KW + '">定义 3.1（执行模型）</strong>　一次完整的 CUDA 计算由六个有序阶段构成：'
           '① 主机端准备输入；② H2D 传输；③ Kernel Launch；④ 设备端并行计算；⑤ D2H 传输；⑥ 主机端读取并后处理。'
           '其中 ②③⑤ 由主机端发起，④ 完全在设备端进行。'))
B.append(p('<strong style="' + KW + '">方法</strong>　我们在一次 Vector Add 中，为上述每一阶段打上时间戳：'
           'H2D、kernel、D2H 三段用 CUDA Event 计时，主机端的提交动作用高精度时钟计时。'
           'Event 记录的是设备端流中的时点，因此把 CPU 与 GPU 两条时间线对齐后，可以看到真实的重叠关系。'))
B.append(fig('fig05_timeline.png',
             f'图 1　一次 Vector Add 的完整时序（{NAME}，实测）'))
B.append(fig('fig05_launch_transfer.png',
             '图 2　左：Kernel Launch 的提交与执行开销；右：主机与设备间传输带宽'))
B.append(p('<strong style="' + KW + '">分析</strong>　以 '
           f'{TC.get("bytes_per_buffer", 67108864)/1024**2:.0f} MB × 3 个缓冲为例：'
           f'H2D {TC.get("h2d_ms",0):.3f} ms，kernel {TC.get("kernel_ms",0):.3f} ms，'
           f'D2H {TC.get("d2h_ms",0):.4f} ms，GPU 繁忙合计 {TC.get("gpu_busy_ms",0):.3f} ms。'
           '而主机端三个提交动作合计仅约 '
           f'{(TC.get("cpu_h2d_submit_us",0)+TC.get("cpu_launch_call_us",0)+TC.get("cpu_d2h_submit_us",0))/1000:.3f} ms，'
           '远小于设备端执行时间。这说明<strong style="' + KW + '">提交与执行是解耦的</strong>。'))
B.append(conclusion('CUDA 程序不是"调用一个函数等它返回"，而是主机端提交一串异步任务、设备端依次执行。'
                    '理解这一点，才能理解后续所有的同步问题。'))

# 04
B.append(h2(4, 'Kernel Launch 机制'))
B.append(p('<strong style="' + KW + '">定义 4.1（Launch）</strong>　Kernel Launch 是主机端向设备提交一次并行计算的动作，'
           '语法形式为 kernel&lt;&lt;&lt;grid, block, shared, stream&gt;&gt;&gt;(args)。'
           '它把网格维度、线程块维度、动态共享内存大小和流句柄连同参数一起打包，交给 CUDA 驱动入队。'
           '<strong style="' + KW + '">Launch 是异步的</strong>：调用返回只表示任务已进入流，不表示已经执行或完成。'))
B.append(p('<strong style="' + KW + '">方法</strong>　连续提交 '
           f'{LA.get("launches",2000):,} 次同一个小 kernel，分别测主机端平均提交耗时与设备端平均执行耗时。'
           '两者都包含固定的入队／调度成本，因此能反映 launch 本身的量级。'))
B.append(table(['指标', '实测值', '含义'],
               [['主机端提交', f'{LA.get("cpu_submit_us",0):.2f} μs / 次', 'Python 层调用 + 驱动入队'],
                ['设备端执行', f'{LA.get("gpu_exec_us",0):.2f} μs / 次', 'kernel 在 GPU 上的实际耗时'],
                ['单次调用', f'{LA.get("one_call_us",0):.2f} μs', '含 Python 绑定开销']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　主机端提交 '
           f'{LA.get("cpu_submit_us",0):.2f} μs、设备端执行 {LA.get("gpu_exec_us",0):.2f} μs，'
           f'两者之比约 {LA.get("cpu_gpu_ratio",1):.2f}。这意味着对于足够小的 kernel，'
           '<strong style="' + KW + '">提交成本和执行成本处于同一量级</strong>。'
           '把一个大 kernel 拆成几万个极小的 kernel，并不会因为"并行度更高"而更快——'
           '时间会花在反复入队上。'))
B.append(conclusion('Launch 不是零成本操作。工程上一个常见误区是把大计算切成大量微小 kernel，'
                    '结果被提交开销吃掉了收益。合并小 kernel、用 CUDA Graph 捕获固定序列，是针对性的优化方向。'))

# 05
B.append(h2(5, 'Grid 和 Block 如何配置'))
B.append(p('<strong style="' + KW + '">定义 5.1（线程层级）</strong>　一次 Launch 产生的全部线程构成 Grid；'
           'Grid 划分为若干 Block；每个 Block 由固定数量的线程组成，并只在一个 SM 上执行。'
           '线程索引为 gid = blockIdx.x × blockDim.x + threadIdx.x。'))
B.append(p('<strong style="' + KW + '">方法</strong>　固定问题规模（'
           f'{GB.get("elements",8388608)//(1<<20)} M 个元素，读 a、b 写 c 共 '
           f'{3*GB.get("elements",8388608)*4/1024**2:.0f} MB 流量），'
           '只改变每 Block 线程数，观察耗时与有效带宽。'))
rows5 = [[f'{r["threads"]}', f'{r["blocks"]:,}', f'{r["ms"]:.4f}', f'{r["gbps"]:.1f}']
         for r in GB.get("rows", [])]
B.append(table(['每 Block 线程数', 'Block 总数', '耗时 (ms)', '有效带宽 (GB/s)'], rows5, first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　六种配置的有效带宽落在 '
           f'{min(r["gbps"] for r in GB.get("rows",[])):.0f}–'
           f'{max(r["gbps"] for r in GB.get("rows",[])):.0f} GB/s 区间，'
           f'最快与最慢相差不足 {(max(r["ms"] for r in GB.get("rows",[]))/min(r["ms"] for r in GB.get("rows",[]))-1)*100:.0f}%。'
           '与第 04 篇中 stride 改变带来数倍差距相比，这里几乎是一条平线。'
           '原因是 Vector Add 是纯流式访存 kernel，瓶颈在显存带宽，而不在线程块调度；'
           '只要 Block 数足够填满所有 SM，配置细节就不敏感。'))
B.append(conclusion('Grid/Block 配置的目标是"填满 SM 且不过度"，不是寻找某个神奇数字。'
                    '对带宽受限算子，把时间花在改善访存合并上，收益远大于微调 blockDim。'))

# 06
B.append(h2(6, 'GPU 如何分配计算任务'))
B.append(p('<strong style="' + KW + '">定义 6.1（分发单位）</strong>　GPU 的全局调度器以 Block 为单位把任务分发给 SM，'
           '而不是以单个线程为单位。一个 Block 一旦被分到某个 SM，就会常驻该 SM 直至执行完毕；'
           'Block 内的线程进一步划分为 Warp，由 SM 内部的调度器管理。'))
B.append(p('<strong style="' + KW + '">方法</strong>　用一个探针 kernel 读取 CUDA 特殊寄存器 %smid，'
           '让每个 Block 把自己的编号和所在 SM 编号写入输出数组，然后统计分布。'))
rows6 = [[f'{r["blocks"]:,}', f'{r["distinct_sms"]}', f'{r["max_blocks_per_sm"]}']
         for r in SMAP]
B.append(table(['Launch 的 Block 数', '实际用到的 SM 数', '单 SM 最多 Block 数'], rows6, first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　'
           f'{SMAP[0]["blocks"]} 个 Block 恰好铺满 {SMAP[0]["distinct_sms"]} 个 SM，每个 SM 一个；'
           f'{SMAP[1]["blocks"]} 个 Block 时每个 SM 两个；'
           f'{SMAP[2]["blocks"]} 个 Block 时每个 SM {SMAP[2]["max_blocks_per_sm"]} 个。'
           '分布是均匀的，说明硬件调度器按轮询方式把 Block 依次铺到各 SM。'))
B.append(conclusion('Block 是任务分发的最小单位。写 kernel 时真正需要关心的不是"总共多少线程"，'
                    '而是"Block 数是否达到 SM 数、每个 Block 能否被 SM 容纳"。'))
B.append(fig('fig05_grid_sm.png',
             '图 3　左：Grid/Block 配置对耗时的影响；右：Block 在 SM 上的分布'))

# 07
B.append(h2(7, 'SM 如何调度 Warp'))
B.append(p('<strong style="' + KW + '">定义 7.1（Warp）</strong>　Warp 是 SM 内调度与执行的最小单位，固定 32 个线程。'
           '一个 Block 的线程按连续编号切成若干 Warp；SM 的 Warp Scheduler 每个周期从就绪 Warp 中选一个发射指令。'))
B.append(p('<strong style="' + KW + '">方法</strong>　让每个 Warp 的 0 号线程记录 clock64() 与 %smid，'
           '按 SM 分组后统计同一 SM 上各 Warp 的启动时间差。'))
B.append(table(['指标', '实测值'],
               [['Launch 规模', f'{WC.get("blocks",0)} Block × 8 Warp = {WC.get("warps",0)} Warp'],
                ['覆盖 SM 数', f'{WC.get("sms_seen",0)}'],
                ['每 SM Warp 数', f'{WC.get("warps_per_sm_min",0)} – {WC.get("warps_per_sm_max",0)}'],
                ['同 SM 启动时间差（中位数）', f'{WC.get("spread_cycles_median",0):.1f} 周期 ≈ {WC.get("spread_ns_median",0):.1f} ns'],
                ['同 SM 启动时间差（最大）', f'{WC.get("spread_cycles_max",0):.1f} 周期']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　同一 SM 上 8 个 Warp 的启动时刻相差中位数 '
           f'{WC.get("spread_cycles_median",0):.1f} 个周期（约 {WC.get("spread_ns_median",0):.1f} ns）。'
           '这个差异远小于一次显存访问几百个周期的延迟，因此从程序视角看，'
           '这些 Warp 几乎是同时开始工作的——这正是 GPU 隐藏延迟的基础。'))
B.append(conclusion('SM 调度的是 Warp，不是线程。几十个周期的启动错位被访存延迟完全掩盖，'
                    '因此"多挂 Warp 切着跑"才是 GPU 掩盖延迟的机制。'))

# 08
B.append(h2(8, 'GPU 线程如何执行指令'))
B.append(p('<strong style="' + KW + '">定义 8.1（SIMT 执行）</strong>　同一 Warp 内的 32 个线程锁步执行同一条指令，'
           '各自使用私有寄存器与数据。若线程因条件判断走入不同分支，硬件必须把各分支<strong style="' + KW + '">串行化</strong>：'
           '先执行一支、屏蔽其余线程，再执行另一支，这称为 Warp Divergence。'))
B.append(p('<strong style="' + KW + '">方法</strong>　构造两个 kernel：一个在循环内按 v 的正负走两个不同的运行时循环，'
           '另一个把分支改写成算术选择、只保留单一循环。两者数学结果相同，指令里的分支结构不同。'))
B.append(table(['版本', '耗时 (ms)', '说明'],
               [['分支版', f'{INS.get("diverge_ms",0):.4f}', '两条路径串行执行'],
                ['无分支版', f'{INS.get("branchfree_ms",0):.4f}', '算术选择，单条路径'],
                ['相对 slowdown', f'{INS.get("slowdown",0):.2f}×', '结果一致' if INS.get("same_result") else '结果不一致']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　实测分支版慢 '
           f'{INS.get("slowdown",0):.2f} 倍，未达到理论上的 2 倍，原因有二：'
           '一是两个分支的指令数相同且较短，串行化开销被其余工作稀释；'
           '二是现代编译器会把简单分支改写为谓词指令。但差距是真实存在的，且随分支体变长而放大。'))
B.append(conclusion('SIMT 要求一个 Warp 步调一致。分支本身的成本不高，'
                    '<strong style="' + KW + '">分支内的工作量差异</strong>才是成本来源。'
                    '让同一 Warp 内的线程尽量走同一路径，是写 kernel 时的基本纪律。'))

# 09
B.append(h2(9, 'GPU 任务完成通知机制'))
B.append(p('<strong style="' + KW + '">定义 9.1（完成通知）</strong>　由于 Launch 是异步的，主机端必须显式获知设备端何时完成。'
           'CUDA 提供三类机制：设备同步（cudaDeviceSynchronize）、事件同步（cudaEventSynchronize）与'
           '事件查询（cudaEventQuery）。前两者阻塞等待，第三者立即返回布尔值。'))
B.append(p('<strong style="' + KW + '">方法</strong>　让 GPU 执行一个约 '
           f'{CP.get("spin_ms_nominal",2):.0f} ms 的自旋 kernel，分别用三种机制等待完成，记录等待时间与轮询次数。'))
B.append(table(['通知机制', '等待时间 (ms)', '特性'],
               [['设备同步', f'{CP.get("device_sync_wait_ms",0):.3f}', '等待整个设备所有流'],
                ['事件同步', f'{CP.get("event_sync_wait_ms",0):.3f}', '只等待该事件之前的任务'],
                ['事件查询', f'{CP.get("poll_wait_ms",0):.3f}', f'非阻塞，轮询 {CP.get("poll_queries",0)} 次'],
                ['空闲同步开销', f'{CP.get("idle_sync_overhead_us",0):.2f} μs', '无任务时的同步调用']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　三种机制的等待时间都在 '
           f'{CP.get("spin_ms_nominal",2):.0f} ms 量级，与 kernel 实际时长一致；'
           f'空闲时一次同步调用仅 {CP.get("idle_sync_overhead_us",0):.2f} μs，说明开销主要来自等待本身，而非 API 调用。'
           '事件查询用轮询换取了主机端的自由——在 GPU 工作期间，CPU 可以继续执行其他任务。'))
B.append(conclusion('同步不是"让 GPU 停下"，而是"让 CPU 知道 GPU 何时做完"。'
                    '能先用事件查询做非阻塞判断、只在必要时阻塞，是异步编程的基本手法。'))

# 10
B.append(h2(10, 'CPU 如何获取 GPU 计算结果'))
B.append(p('<strong style="' + KW + '">定义 10.1（D2H 传输）</strong>　计算结果存放在显存中，主机端必须通过 Device-to-Host 拷贝才能读取。'
           '在异步程序中，D2H 拷贝与 H2D 一样由流调度，同样受锁页内存影响。'))
B.append(p('<strong style="' + KW + '">方法</strong>　在第 03 节的完整流程中，把结果从显存拷回锁页主机内存，'
           f'{TC.get("bytes_per_buffer",67108864)/1024**2:.0f} MB 缓冲实测 '
           f'{TC.get("d2h_ms",0):.4f} ms，折合 '
           f'{TC.get("bytes_per_buffer",67108864)*1e6/(TC.get("d2h_ms",0)*1e9):.1f} GB/s，'
           '与第 02 节单独测得的锁页 D2H 带宽一致。'))
B.append(p('<strong style="' + KW + '">分析</strong>　在整个 Vector Add 流程中，D2H 是仅次于 H2D 的第二大时间项，'
           f'占比约 {TC.get("d2h_ms",0)/TC.get("gpu_busy_ms",1)*100:.0f}%。'
           '一个常见错误是反复把中间结果拷回 CPU 做判断，再传回 GPU 继续计算——'
           '每次往返都要付两段 PCIe 传输的钱。'))
B.append(conclusion('结果搬运是流程的一部分，不是附属品。把判断逻辑尽量留在设备端、'
                    '减少往返次数，比优化 kernel 本身往往更划算。'))

# 11
B.append(h2(11, 'GPU 同步与执行顺序'))
B.append(p('<strong style="' + KW + '">定义 11.1（流）</strong>　流（Stream）是一串按顺序执行的操作队列。'
           '同一流内的操作严格保序；不同流之间默认没有顺序约束，可以并发执行。'))
B.append(p('<strong style="' + KW + '">方法</strong>　用三个相同的自旋 kernel 做对比：'
           '第一种全部提交到默认流（串行），第二种分别提交到三条流（并发）。'))
B.append(table(['配置', '总墙钟时间 (ms)', '说明'],
               [['默认流 × 3', f'{OD.get("sequential_wall_ms",0):.3f}', '严格串行'],
                ['三条流并发', f'{OD.get("concurrent_wall_ms",0):.3f}', '三个 kernel 重叠'],
                ['加速比', f'{OD.get("speedup",0):.2f}×', '并发 / 串行']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　三条流的总时长 '
           f'{OD.get("concurrent_wall_ms",0):.3f} ms，与单个 kernel 的 '
           f'{OD.get("per_stream_ms",[0])[0]:.3f} ms 基本相同，加速比 '
           f'{OD.get("speedup",0):.2f}×。这说明三个 kernel 真正在 GPU 上重叠执行了。'
           '但并发的前提是资源够用：三个 kernel 各占一批 SM，若单 kernel 已占满所有 SM，并发就不会带来收益。'))
B.append(conclusion('流决定执行顺序。同一流保序、不同流可并发；'
                    '把没有依赖关系的工作放进不同流，是提升 GPU 利用率的直接手段。'))
B.append(fig('fig05_warp_order.png',
             '图 4　左：同 SM 内 Warp 启动时间差；中：Warp 分支代价；右：单流与多流的执行时间'))

# 12
B.append(h2(12, '工程实验：Vector Add 全流程追踪'))
B.append(p('<strong style="' + KW + '">目标</strong>　编写一个可运行的 CUDA Vector Add 程序，'
           '追踪它从 CPU 提交到 GPU 完成计算的每个阶段，并验证结果正确性。'))
B.append(p('<strong style="' + KW + '">步骤</strong>　① 在主机端分配锁页内存并填充 a、b；'
           '② 异步拷贝到显存；③ 记录 Event 后 Launch kernel；④ 记录 Event 后拷回结果；'
           '⑤ 同步并与 PyTorch 结果比对。完整代码在 08_kernel_exec/kernels.cu 与 run_experiments.py。'))
B.append(table(['阶段', '实测耗时', '占 GPU 繁忙时间'],
               [['H2D 拷贝', f'{TC.get("h2d_ms",0):.4f} ms', f'{TC.get("h2d_ms",0)/TC.get("gpu_busy_ms",1)*100:.1f}%'],
                ['Kernel 执行', f'{TC.get("kernel_ms",0):.4f} ms', f'{TC.get("kernel_ms",0)/TC.get("gpu_busy_ms",1)*100:.1f}%'],
                ['D2H 拷贝', f'{TC.get("d2h_ms",0):.4f} ms', f'{TC.get("d2h_ms",0)/TC.get("gpu_busy_ms",1)*100:.1f}%'],
                ['GPU 繁忙合计', f'{TC.get("gpu_busy_ms",0):.4f} ms', '100%'],
                ['CPU 墙钟', f'{TC.get("cpu_total_ms",0):.4f} ms', '—'],
                ['结果正确', '是' if TC.get("correct") else '否', '—']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">分析</strong>　kernel 本身只占 '
           f'{TC.get("kernel_ms",0)/TC.get("gpu_busy_ms",1)*100:.1f}% 的时间，'
           '两端的数据搬运占了绝大部分。这不是 Vector Add 写得不好——'
           '它的算术强度本来就极低，每个元素只做一次加法却要搬 12 字节。'
           '对这类算子，优化重点必然在传输与合并访问，而非指令。'))
B.append(conclusion('工程实验的价值在于把"感觉上很快的 kernel"还原成一条可测量的时间线。'
                    '只有看清时间花在哪里，优化才不会找错对象。'))

# 13
B.append(h2(13, '实验交付：Kernel 执行完整时序图'))
B.append(p('本篇的交付物是一张完整时序图（图 1）与一份可复现的数据集。'
           '图 1 把 CPU 与 GPU 两条时间线对齐：CPU 侧三个提交动作合计不足 0.2 ms，'
           'GPU 侧三段工作合计约 9 ms。两条线的巨大落差，正是异步执行模型的可视化证据。'))
B.append(table(['实验', '对比', '结果', '归因'],
               [['H2D / D2H', '可分页 → 锁页', f'{pag64_h:.0f} → {pin64_h:.0f} GB/s', 'DMA 直接访问物理内存'],
                ['Kernel Launch', 'CPU 提交 vs GPU 执行', f'{LA.get("cpu_submit_us",0):.0f} vs {LA.get("gpu_exec_us",0):.0f} μs', '同量级，小 kernel 受提交开销限制'],
                ['Grid/Block', '32 → 1024 线程', f'{min(r["gbps"] for r in GB.get("rows",[])):.0f} → {max(r["gbps"] for r in GB.get("rows",[])):.0f} GB/s', '带宽受限，配置不敏感'],
                ['Block → SM', '72 / 144 / 288 Block', f'均匀铺满 {SM} SM', '硬件按 Block 轮询分发'],
                ['Warp 调度', '同 SM 8 Warp', f'{WC.get("spread_cycles_median",0):.0f} 周期错位', '启动差异被访存延迟掩盖'],
                ['分支 divergence', '分支 vs 无分支', f'{INS.get("slowdown",0):.2f}×', 'Warp 内路径串行化'],
                ['流并发', '1 → 3 流', f'{OD.get("speedup",0):.2f}×', '无依赖工作重叠执行']],
               first_bold=True))
B.append(p('<strong style="' + KW + '">复现</strong>　代码与原始数据均在仓库目录 08_kernel_exec/：'))
B.append(code('git clone https://github.com/qhc0609/gpu-arch-lab.git\n'
              'cd gpu-arch-lab/08_kernel_exec\n'
              'python run_experiments.py      # 需要 CUDA 环境\n'
              'python build_figures.py        # 无 GPU 也可由 results.json 重绘配图\n'
              'python build_article.py        # 重新生成本文 HTML'))
B.append(note(f'测量口径：每个配置预热 2–3 次、重复 10–20 次取最快值。'
              f'{NAME} 的频率随温度与功耗波动，单次抖动可能到 1.2–1.8 倍；'
              '绝对数字只对实测卡型有效，其他架构的 SM 数、PCIe 带宽、调度策略不同，'
              '但"搬运成本 ≫ kernel 成本、异步提交、流内保序流间并发"这三个结论是通用的。'))
B.append(table(['症状', '该检查的环节', '方法', '预期收益'],
               [['H2D/D2H 很慢', '主机内存类型', '改锁页内存', '约 2×'],
                ['小 kernel 跑不快', 'Launch 开销', '合并 kernel / CUDA Graph', '视粒度而定'],
                ['改 blockDim 没用', '瓶颈位置', '先查带宽是否打满', '避免无效优化'],
                ['GPU 利用率低', '流的数量', '无依赖工作分到多流', '最高接近流数倍'],
                ['结果读取慢', '拷贝往返次数', '判断逻辑留在设备端', '减少 2× 传输'],
                ['分支 kernel 慢', 'Warp Divergence', '规整控制流 / 算术选择', '1.5–2×']],
               first_bold=True))
B.append(conclusion('一次 Kernel 执行的完整路径是：主机提交 → 数据搬运 → 设备调度 → Warp 执行 → '
                    '完成通知 → 结果回传。'
                    '<strong style="' + KW + '">先看清时间分布，再决定优化哪一段</strong>，'
                    '这是从执行机制中能得到的最有用的工程结论。'))

B.append(p('<strong style="' + KW + '">实验代码、原始 CSV 与完整报告：</strong>'
           'github.com/qhc0609/gpu-arch-lab · 08_kernel_exec'))
B.append(p(f'平台：魔搭 DSW · {NAME} · {MEM} GB · {SM} SM · {CC} · '
           f'CUDA {CUDA} · PyTorch {TORCH}'))

ART = '\n'.join(B)

# ---------------------------------------------------------------- html shell
TOOLBAR = '''<div id="wb-toolbar" style="position:fixed;top:0;left:0;right:0;z-index:9998;box-sizing:border-box;max-width:100vw;padding:10px 12px 9px;background:#0f172a;box-shadow:0 2px 14px rgba(0,0,0,0.22);font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;user-select:none;-webkit-user-select:none;-webkit-tap-highlight-color:transparent">
<div style="max-width:680px;margin:0 auto;display:flex;gap:8px;align-items:stretch">
<button id="wb-btn-rich" type="button" style="flex:1;min-width:0;padding:12px 8px;border:0;border-radius:9px;background:#2563eb;color:#ffffff;font-size:15px;line-height:1.3;font-weight:700;cursor:pointer">一键复制全文（带格式）</button>
<button id="wb-btn-plain" type="button" style="padding:12px 13px;border:1px solid #475569;border-radius:9px;background:transparent;color:#cbd5e1;font-size:14px;line-height:1.3;cursor:pointer">纯文字</button>
</div>
<div style="max-width:680px;margin:8px auto 0;font-size:12px;line-height:1.5;color:#94a3b8">复制后到公众号编辑器粘贴；手机跨 App 可能丢样式，建议电脑端操作。</div>
</div>
'''

SCRIPT = '''<div id="wb-toast" style="display:none;position:fixed;left:50%;top:118px;transform:translateX(-50%);z-index:9999;max-width:88vw;padding:12px 20px;border-radius:10px;background:#16a34a;color:#ffffff;font-size:15px;line-height:1.5;font-weight:700;text-align:center;box-shadow:0 6px 18px rgba(0,0,0,0.28);user-select:none;-webkit-user-select:none"></div>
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
          var ok = fallbackSelect();
          show(ok ? '已复制（兼容模式），去公众号粘贴吧' : '复制失败：请长按正文全选复制', ok);
        });
        return;
      } catch (e) {}
    }
    var ok2 = fallbackSelect();
    show(ok2 ? '已复制（兼容模式），去公众号粘贴吧' : '复制失败：请长按正文全选复制', ok2);
  }
  function plainFallback(t) {
    var ta = document.createElement('textarea');
    ta.value = t;
    ta.style.cssText = 'position:fixed;left:-9999px;top:0;';
    document.body.appendChild(ta);
    ta.focus(); ta.select();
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
    } else { plainFallback(text); }
  }
  document.getElementById('wb-btn-rich').addEventListener('click', copyRich);
  document.getElementById('wb-btn-plain').addEventListener('click', copyPlain);
})();
</script>
'''

HTML = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta content="width=device-width,initial-scale=1" name="viewport">
<title>GPU 计算执行机制：GPU 如何完成一次 Kernel 执行</title>
</head>
<body style="margin:0;padding:106px 0 0;background:#ffffff">
{TOOLBAR}
<section id="article" style="max-width:680px;margin:0 auto;padding:24px 18px 60px;font-family:-apple-system,BlinkMacSystemFont,'Helvetica Neue','PingFang SC','Microsoft YaHei',sans-serif;font-size:16px;line-height:1.85;color:#2f3339">
{ART}
</section>
{SCRIPT}
</body>
</html>
'''

out = ROOT / "article-05-kernel-exec.html"
out.write_text(HTML, encoding="utf-8")
print("written", out, len(HTML), "bytes")
