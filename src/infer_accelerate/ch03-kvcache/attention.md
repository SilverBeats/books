---
title: 3.5 注意力计算
author: silverbeats
icon: bolt
---
# 3.5 注意力计算

KV 的字节数压下来了，但每一步仍要把这份缓存从头读一遍。所以真正决定长上下文速度的，是"读得够不够快、算得够不够省"。这一节从 decode 阶段的注意力出发，先算清楚它到底卡在哪，再看三条加速路线。

## 3.5.1 decode 阶段，注意力在做什么

prefill 阶段一次处理整段输入，$Q$、$K$、$V$ 都是矩阵，$QK^\top$ 是 $N \times N$ 的大矩阵，计算密集。decode 阶段完全不同：每次只处理一个新 token，$Q$ 只有一行（$1 \times d$），而 $K$、$V$ 是全部历史（$T \times d$）。

于是 decode 的注意力退化成"一个向量与一个大矩阵的乘积"：读进来的数据量是 $O(T \cdot d)$，做的乘法也是 $O(T \cdot d)$。它既不缺算力，也不缺并行度——**它缺的是把 $K$、$V$ 从显存搬到 SM 的时间**。

## 3.5.2 算一笔账

还是 70B 模型，32K 上下文：每 token 每层要读 4 KB（[3.2](./size.md)），80 层就是 320 KB 的 KV。但注意力还要做乘法：

- 计算量：$4 \times n_h \times d_h \times T \times L \approx 86$ GFLOP
- 数据量：$320\ \text{KB} \times 32768 \approx 10$ GB

在 H100 上（989 TFLOPS、3.35 TB/s），前者约 **87 微秒**，后者约 **3 毫秒**——差了三十多倍。这就是 1.4 那套 roofline 在注意力上的复现：**算术强度只有个位数，稳稳落在带宽斜线上**。

结论：decode 的注意力优化，收益几乎全部来自"少读字节"和"把读和算重叠"，而不是"多算几个 FLOPs 每秒"。

## 3.5.3 FlashAttention：把中间矩阵拿掉

朴素实现会把 $S = QK^\top$ 写回显存，再做 softmax，再乘 $V$。对 32K 上下文，这个中间矩阵是 $32768 \times 32768$ 个元素——几 GB 的临时数据，写一遍读一遍，带宽全耗在它身上。

FlashAttention 的做法是**分块 + 在线 softmax**[^1]：

- 把 $K$、$V$ 切成能塞进片上 SRAM 的块，逐块计算部分注意力。
- softmax 不再需要全局最大值，而是边算边维护"当前最大值与累计和"，用一次重标定把新块合进来。
- 整个过程中，$N \times N$ 的矩阵从未被完整写回显存。

它减少的不是 FLOPs（其实更多了），而是显存读写。这正是 decode 阶段最需要的优化方向。

## 3.5.4 三代演进

- **FA2**：把工作划分到"序列维"上，减少块间通信，并支持因果掩码下的跳过[^2]。推理侧的收益主要来自更好的并行度与更少的非矩阵运算。
- **FA3**：面向 Hopper 的异步流水线，用 warp specialization 把数据搬运和矩阵乘法分给不同的 warp，配合 FP8[^3]。
- **FA4**：继续沿"贴近硬件"的方向，把注意力拆解成更细的原语组合。

对做推理系统的人来说，这三代的意义不在于记住实现细节，而在于理解一个趋势：**注意力的性能上限越来越由"能不能把搬运隐藏起来"决定**，而不是由峰值算力决定。

## 3.5.5 低精度注意力

既然瓶颈在搬运，那把 KV 和注意力计算本身降到低精度，就能同时减少字节和提升吞吐。

- **$QK^\top$ 可以压得很狠**。这一乘法的结果只影响 softmax 的排序，而排序对精度不敏感，因此 INT8 甚至 INT4 都能用，配合平滑或缩放可以避免离群通道把误差放大。
- **$PV$ 要保守一些**。这一步是加权求和，误差会直接进入输出，通常用 FP8 而不是更低位宽。

SageAttention 一类工作就是在做这个分工：$QK^\top$ 走 INT4/INT8，$PV$ 走 FP8，并在量化前对 $Q$ 做平滑[^4]。这与 [2.10 的 SmoothQuant](../ch02-quantization/smoothquant.md) 是同一个思路——**把难量化的那一侧削平，再交给低精度硬件**。

## 3.5.6 稀疏与滑窗

如果只允许看最近 $w$ 个位置，注意力从 $O(T^2)$ 变成 $O(T w)$，KV 的读取也从"全量"变成"窗口"。代价是长程依赖丢失：需要跨文档引用、长程推理的任务会明显退化。

折中方案是"局部密集 + 远程稀疏"：近距离保留完整注意力，远处只挑少量关键位置。这类做法在 [3.3.4](./structure.md) 已经出现过——它既是结构问题，也是计算问题。

但无论怎么稀疏，模型仍然要以"逐个 token 比较"的方式工作。想彻底摆脱 $O(T)$ 的读取，得换掉注意力本身的形式——那是 [3.6](./linear-attention.md)。

## 小结

decode 阶段的注意力是带宽受限的：算 87 微秒、读 3 毫秒，差三十倍。所以优化的主线不是提算力，而是少读、把读藏起来：FlashAttention 消掉中间矩阵，低精度减少每字节成本，稀疏减少参与的 token 数。这三条都与 [3.4](./kv-quant.md) 的 KV 量化叠加生效——但都对"同一份前缀被重复计算"无能为力，那是系统层面的事，见 [3.8](./sharing.md)。

## 参考文献

[^1]: Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135).
    
[^2]: Dao *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. 2023. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
    
[^3]: Shah et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. 2024. [arXiv:2407.08608](https://arxiv.org/abs/2407.08608).
    
[^4]: Zhang et al. *SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration*. ICLR 2025. [arXiv:2410.02367](https://arxiv.org/abs/2410.02367).
