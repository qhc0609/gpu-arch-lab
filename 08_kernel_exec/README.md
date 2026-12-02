# 08_kernel_exec —— GPU Kernel 执行机制实验

配套文章：第 05 篇《GPU 计算执行机制：GPU 如何完成一次 Kernel 执行》

这一组实验回答一个问题：**一次 kernel 从 CPU 提交，到 GPU 算完、CPU 拿到结果，每一步各花多少时间，硬件到底做了什么。**

实测平台：魔搭 DSW，NVIDIA A10（22.3 GB / 72 SM / 计算能力 8.6 / 1695 MHz），CUDA 13.0 / PyTorch 2.13.0+cu130。文章里的硬件数字自动取自 `results/results.json`。

## 文件

```
kernels.cu            CUDA kernel：add / probe_smid / warp_clock / diverge / spin
run_experiments.py    跑全部实验，输出 results/*.json、*.csv、figs/*.png
build_figures.py      无 GPU、无 torch，只从 results.json 重绘配图（matplotlib）
build_article.py      从 results.json 生成 article-05-kernel-exec.html
```

`kernels.cu` 与 07_memory 一样有两种模式：默认走 `torch.utils.cpp_extension`；加 `-DCOMPILE_ONLY_PROBE` 时只编译 kernel，用裸 `nvcc` 验证语法与 ptxas 账目。

## 跑法

在有 GPU 的机器 / Notebook 里：

```bash
python run_experiments.py
python build_article.py
```

没有 GPU 时只验证代码能编过：

```bash
PROBE_ONLY=1 python run_experiments.py
```

只有 results.json、想重绘配图：

```bash
python build_figures.py
python build_article.py
```

## 实验清单

| 实验 | 变量 | 指标 | 对应文章节 |
|---|---|---|---|
| launch | 连续提交 2000 次 | CPU 提交 / GPU 执行 μs 每次 | 04 |
| transfer | 1/4/16/64 MB，可分页 / 锁页 | H2D、D2H 带宽 | 02 / 10 |
| grid_block | 每 Block 32–1024 线程 | 耗时、有效带宽 | 05 |
| sm_map | 72 / 144 / 288 Block | 用到的 SM 数、每 SM Block 数 | 06 |
| warp | 72 Block × 8 Warp | 同 SM Warp 启动时间差 | 07 |
| instruction | 分支 vs 无分支 | 耗时、加速比、结果一致性 | 08 |
| completion | 设备同步 / 事件同步 / 事件查询 | 等待时间、轮询次数 | 09 |
| ordering | 默认流 vs 三条流 | 墙钟时间、加速比 | 11 |
| trace | Vector Add 全流程 | H2D / kernel / D2H / CPU 墙钟 | 03 / 12 / 13 |

## 口径

- 每个配置预热 2–3 次、跑 10–20 次，正文报**最快值**；GPU 频率随温度/功耗波动，单次抖动可能到 1.2–1.8 倍。
- 所有 kernel 的输出都与 PyTorch 参考实现比对（Vector Add 用 `a + b`）。
- 绝对数字只对实测卡型有效；其他架构的 SM 数、PCIe 带宽、调度策略不同，但"搬运成本 ≫ kernel 成本、异步提交、流内保序流间并发"这三个结论通用。
- 并发实验用 `at::cuda::getCurrentCUDAStream()` 把 kernel 投到 PyTorch 当前流；若写死默认流，多流测出来的是顺序执行。
