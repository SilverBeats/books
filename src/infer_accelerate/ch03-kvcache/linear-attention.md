---
title: 3.6 线性注意力
author: silverbeats
icon: infinity
---
# 3.6 线性注意力

3.3 到 3.5 的所有手段，都在回答同一个问题：**怎么把历史 KV 存得更少、读得更快**。但它们都默认了一件事——历史必须被逐个 token 地保存和比较。线性注意力把这个前提直接拿掉：它不问"怎么少读几个 token"，而问"为什么需要读 token"。

## 3.6.1 二次方是从哪来的

softmax 注意力的定义是

$$
\text{out}_i = \frac{\sum_j \exp(q_i^\top k_j)\, v_j}{\sum_j \exp(q_i^\top k_j)}
$$

分子分母都要求对**所有** $j$ 求和，而 $\exp(q_i^\top k_j)$ 依赖于具体的 $q_i$，所以每个 query 都要和每个 key 单独算一次相似度。这就是 $O(N^2)$ 的来源：不是矩阵乘法慢，而是**比较的次数**随长度平方增长。

更麻烦的是那个归一化。如果只有 $\sum_j \phi(k_j)v_j^\top$ 这种与 $q_i$ 无关的求和，就可以先算总和再让每个 query 去乘——结合律允许这么做。但 softmax 把指数和归一化绑在每个 query 上，顺序换不了。

## 3.6.2 去掉 softmax，换成核函数

线性注意力的做法是把相似度换成一个可以拆开的核函数：$\exp(q^\top k) \approx \phi(q)^\top \phi(k)$，其中 $\phi$ 是把 $d$ 维向量映射到某个特征空间的函数（早期工作直接用 $\phi(x)=\mathrm{elu}(x)+1$）。

拆开之后，求和就可以先做：

$$
\text{out}_i = \frac{\phi(q_i)^\top \sum_j \phi(k_j)\, v_j^\top}{\phi(q_i)^\top \sum_j \phi(k_j)}
= \frac{\phi(q_i)^\top S}{\phi(q_i)^\top z}
$$

其中

$$
S = \sum_j \phi(k_j)\, v_j^\top \in \mathbb{R}^{d \times d},
\qquad
z = \sum_j \phi(k_j) \in \mathbb{R}^{d}
$$

**$S$ 和 $z$ 与 $q_i$ 无关**，可以在读入每个 token 时增量更新。因果版本更直观：每来一个新 token，就更新一次状态

$$
S_t = S_{t-1} + \phi(k_t)\, v_t^\top,
\qquad
z_t = z_{t-1} + \phi(k_t)
$$

生成第 $t$ 个 token 时，只需要拿当前的 $S_t$、$z_t$ 算一次，不必回看任何历史。

## 3.6.3 从"存 KV"到"存状态"

这个改写带来的是缓存形态的根本变化：

|               | softmax 注意力                   | 线性注意力                     |
| ------------- | -------------------------------- | ------------------------------ |
| 缓存内容      | 每个 token 的 $K$、$V$       | 一个 $d \times d$ 的状态矩阵 |
| 缓存大小      | $O(T \cdot d)$，随长度线性增长 | $O(d^2)$，与长度无关         |
| 每 token 计算 | $O(T \cdot d)$                 | $O(d^2)$                     |
| 长序列趋势    | 越读越慢                         | 恒定                           |

以 $d = 128$ 为例，状态是 $128 \times 128 = 16384$ 个数（FP16 下 32 KB）。对比 3.2 的账：32K 上下文时，同样一个头要存 $128 \times 32768 \times 2 = 8$ MB 的 KV。**状态大小与上下文长度无关，这是它最吸引人的地方**——上下文从 8K 涨到 128K，缓存不变。

对 decode 来说，这意味着 3.5.2 那笔"读 10 GB"的账直接消失了：每步只读一个固定大小的状态。带宽瓶颈在这一层被绕开，而不是被优化。

代价也很明确：**状态是一个容量固定的容器**。$T$ 越大，同样一个 $d\times d$ 矩阵要装的信息越多，必然会挤掉细节。这解释了它下面要说的所有短板。

## 3.6.4 代表作

| 工作                   | 年份 | 关键做法                                                                              | 现在的地位                             |
| ---------------------- | ---- | ------------------------------------------------------------------------------------- | -------------------------------------- |
| Linear Transformer[^1] | 2020 | $\phi(x)=\mathrm{elu}(x)+1$，第一个把 softmax 换成核函数                            | 概念起点                               |
| Performer[^2]          | 2021 | 用随机特征近似 softmax，保留概率解释                                                  | 有理论保证，但训练不稳定               |
| RWKV[^3]               | 2023 | 门控线性注意力 + token shift，可并行训练、常数显存推理                                | 端侧与轻量部署有实际使用               |
| RetNet                 | 2023 | 同一套权重支持并行、递归、分块三种计算形态                                            | 思路影响大，落地少                     |
| Mamba[^4]              | 2023 | 不是注意力，而是选择性状态空间模型；状态随输入动态更新                                | 与注意力混合成主流形态                 |
| GLA[^5]                | 2024 | 给线性注意力加门控与对角衰减，抑制状态溢出                                            | 现代线性注意力的基础组件               |
| DeltaNet[^6]           | 2024 | 用 delta 规则更新状态（类似在线学习），提升记忆精度                                   | 新一代混合模型常用                     |
| MiniMax-01[^7]         | 2025 | Lightning Attention，7:1 混合，支持 4M 上下文                                         | 已商用的长上下文方案                   |
| Kimi Linear[^8]        | 2025 | KDA：在 Gated DeltaNet 之上把遗忘门控从"每个头一个标量"细化到"每个通道一个"，3:1 混合 | 首个在公平对比下超过全注意力的线性架构 |

一条线索值得注意：**这条路线从"能不能更快"逐渐转向"能不能记得更准"**。2020 年的出发点是复杂度，2023 年之后的工作都在解决同一个问题——状态太容易被新 token 冲掉。GLA 加了门控与衰减，DeltaNet 把更新规则改成 delta 规则（只写入与当前状态不符的部分），Kimi Linear 的 KDA 再把门控的粒度从"每个头"细化到"每个通道"。**门控越细，状态越接近一个可以精确改写的小型记忆体**，这是近几年最实质的进展。

这条改进线本身值得单独拆开看，因为它解释了"固定大小的状态凭什么能替代 KV 缓存"——见 [3.7](./kda.md)。

## 3.6.5 工业界为什么都用"混合"

纯线性注意力在大规模落地时几乎都会退一步：保留少量标准的 softmax 注意力层，其余层用线性注意力。原因是三类能力在纯线性模型上明显退化：

- **精确检索**。"在长文档里找出某一句原文"需要模型能精确定位到某个位置，而状态把所有历史压成了一个摘要，位置信息已经模糊。
- **上下文内学习**。少样本示例依赖"逐个对比"，这正是 softmax 注意力擅长、状态模型不擅长的。
- **训练稳定性与生态**。现成的 FlashAttention 内核、KV 缓存管理、量化工具链都是围绕 softmax 注意力建立的。

所以现实中的做法是分工：**绝大多数层用线性注意力把长序列成本压平，少数层保留完整注意力负责检索与对齐**。MiniMax-01 用的是 7:1（每 8 层里 1 层全注意力），Kimi Linear 用的是 3:1（20 层 KDA 配 7 层 MLA），比例不同但思路一致。

这个比例还带来一个容易被忽略的结果：**缓存不是消失，而是只在那几分之一的层上增长**。Kimi Linear 报告的"KV Cache 降低 75%"，正是 3/4 的层不再需要缓存换来的——剩下的 1/4 仍然是标准的线性增长。所以混合结构并不是把 3.2 的账一笔勾销，而是把那笔账乘以一个小于 1 的系数。

## 3.6.6 三条路线放在一起

|               | 完整注意力 | 稀疏注意力             | 线性注意力（含混合）                     |
| ------------- | ---------- | ---------------------- | ---------------------------------------- |
| 每 token 计算 | $O(T d)$ | $O(k d)$             | $O(d^2)$                               |
| 缓存大小      | $O(T d)$ | $O(T d)$，可只留窗口 | $O(d^2)$ 或混合后 $O(d^2 + T d / m)$ |
| 长程检索      | 强         | 中（取决于选择机制）   | 弱，靠混合层补                           |
| 实现成熟度    | 高         | 中                     | 中，训练侧仍在演进                       |
| 典型用途      | 通用       | 超长上下文降本         | 百万级上下文、端侧                       |

这三条不是互斥的：稀疏解决"哪些位置要看"，线性解决"看到的东西怎么存"，量化解决"每个字节多大"。一个长上下文系统完全可能同时用上三者。

## 小结

线性注意力把"历史必须逐个保存"这个前提换成了"历史压成一个固定大小的状态"，于是缓存与长度解耦、decode 的带宽瓶颈消失。代价是状态容量有限，精确检索和上下文学习变弱，所以工业界普遍采用"线性为主、注意力为辅"的混合结构。到这里，第 3 章的算法层手段已经齐了：改结构、降精度、加速计算、换注意力形式。剩下的问题是这些 KV 在系统里怎么被组织与复用——那是 [3.8](./sharing.md)。

## 参考文献

[^1]: Katharopoulos et al. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. ICML 2020. [arXiv:2006.16236](https://arxiv.org/abs/2006.16236).
    
[^2]: Choromanski et al. *Rethinking Attention with Performers*. ICLR 2021. [arXiv:2009.14794](https://arxiv.org/abs/2009.14794).
    
[^3]: Peng et al. *RWKV: Reinventing RNNs for the Transformer Era*. 2023. [arXiv:2305.13048](https://arxiv.org/abs/2305.13048).
    
[^4]: Gu and Dao *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752).
    
[^5]: Yang et al. *Gated Linear Attention Transformers with Hardware-Efficient Training*. 2023. [arXiv:2312.06635](https://arxiv.org/abs/2312.06635).
    
[^6]: Yang et al. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*. 2024. [arXiv:2406.06484](https://arxiv.org/abs/2406.06484).
    
[^7]: MiniMax et al. *MiniMax-01: Scaling Foundation Models with Lightning Attention*. 2025. [arXiv:2501.08313](https://arxiv.org/abs/2501.08313).
    
[^8]: Kimi Team et al. *Kimi Linear: An Expressive, Efficient Attention Architecture*. 2025. [arXiv:2510.26692](https://arxiv.org/abs/2510.26692).
