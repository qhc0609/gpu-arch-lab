# 07_memory —— GPU 内存体系实验

配套文章：第 04 篇《显存不是一块硬盘：GPU 的五层内存，各自管什么》

这一组实验只回答一个问题：**同一份数据，放在 GPU 的哪一层、按什么顺序访问，性能差多少。**

实测平台：魔搭 DSW，NVIDIA A10（22.3 GB 可用 / 72 SM / L2 6 MB / 600 GB/s），CUDA 13.0 / PyTorch 2.13.0。
代码不依赖具体卡型，任何 PyTorch+CUDA 环境都能跑；文章里的硬件数字自动取自 `results.json`。

## 文件

```
kernels.cu           所有 CUDA kernel：copy / read / ldg / bank / reg / local / const / chase / transpose
run_experiments.py   跑全部实验，输出 results/*.json、results/*.csv、figs/*.png
build_article.py     从 results.json 生成 article-04-memory.html
```

`kernels.cu` 有两种编译模式：默认走 `torch.utils.cpp_extension`（host 包装函数可被 Python 调用）；
加 `-DCOMPILE_ONLY_PROBE` 时只编译 kernel、不依赖 torch，用裸 `nvcc` 就能验证语法并读出 ptxas
的寄存器 / stack frame 账目，**不需要 GPU**。

## 跑法

在有 GPU 的机器 / Notebook 里：

```bash
nvidia-smi
python run_experiments.py
python build_article.py
```

只验证代码能不能编过（没有 GPU 也行）：

```bash
PROBE_ONLY=1 python run_experiments.py
```


## 实验清单

| 实验 | 变量 | 指标 | 对应文章 |
|---|---|---|---|
| copy stride sweep | 读取步长 1/2/4/8/16/32 | 有效带宽 GB/s | 02 / 09 |
| cache sweep | 工作集 4KB–128MB | 读带宽 GB/s | 07 / 08 |
| pointer chase | 4MB / 64MB，随机 / 顺序 | 每次依赖访问 ns | 11 |
| bank conflict | 32×32 vs 32×33 | 20 万次 shared 读耗时 | 03 / 10 |
| reg vs local | 32 累加器 vs 256 元素数组 | 耗时、ptxas 寄存器/stack frame | 04 / 05 |
| const / ldg | constant 广播 vs global；copy vs `__ldg` | 耗时、倍数 | 06 |
| transpose | naive / shared / shared+pad | ms、GB/s、正确性 | 12 |

## 口径

- 每个配置 warmup 2–3 次，跑 10–20 次，报**最快值**；GPU 频率随温度/功耗波动，单次抖动可能到 1.2–1.8 倍。
- 所有 kernel 的输出都和 PyTorch 参考实现比对过（转置用 `x.t().contiguous()`）。
- 绝对数字只对实测卡型有效；不同架构的 L2、shared/L1 划分、bank 宽度不同，但相对顺序（合并 > shared 复用 > bank padding > 指令）通用。
- cache sweep 固定 4096×256 线程 × 32 次读：如果按工作集大小决定 block 数，4 KB 的测出来的只是并行度，不是缓存带宽。
