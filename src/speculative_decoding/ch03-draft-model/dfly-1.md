---
title: "3.15 DFly-1：混合目标条件与轻量顺序校正"
author: silverbeats
icon: book
---

# 3.15 DFly-1：混合目标条件与轻量顺序校正

## 3.15.1 动机

DFlash 把融合后的目标上下文特征 $H_t$ 注入每一层草稿层，但所有草稿层看到的是同一个 $H_t$：目标模型不同深度的隐状态先被压成一个向量，再原样分给各层。层与层之间本来就有不同的表示，共用一份融合特征会让深层目标信息在草稿层里失去层特定的视角。

另一处是块内依赖。DFlash 的并行主干一次给出整块，块内各位置互不可见；越靠后的位置条件越弱，接受率沿块衰减。DFly（AngelSpec 中的块扩散草稿模型，本节记作 DFly-1）在原 DFlash 主干上改两处：目标条件改成“共享投影 + 每层加权”的混合形式；并行主干之后加一个轻量的顺序头，用前一位已经选出的草稿 token 修正当前位置的隐状态。主干仍然只跑一次，顺序头每次只做很小的操作[^10]。

## 3.15.2 方法：草稿生成

![图 3-15 DFly-1 的混合目标条件与顺序校正](/assets/speculative_decoding/ch03-dfly1.svg)

图 3-15 分成三块：左上给出目标条件如何融合并送到各层，右上是顺序头如何修正隐状态，下块是一次草稿的完整流程。

::: steps

1. 目标模型冻结，取出 $T$ 层隐状态 $h_t^{(1)},\dots,h_t^{(T)}$；拼接后经共享投影得到 $c_t$。
2. 每个草稿层 $i$ 用一组自己的权重对各层隐状态加权，得到 $f_t^{(i)}$，再与 $c_t$ 相加、过 RMSNorm，得到该层的目标条件 $g_t^{(i)}$。
3. 并行主干（DFlash 的 5 层）一次 forward 给出各位置的隐状态 $z_1,z_2,z_3$ 和基础分布；顺序头从锚点 No 开始依次修正每个位置，给出 problem、at、all。

:::

共享投影保留一份通用的目标上下文：

$$
c_t=W_{fc}\left[h_t^{(1)};\dots;h_t^{(T)}\right]+b_{fc}.
$$

每个草稿层 $i$ 再对同一组隐状态做一次加权：

$$
\alpha^{(i)}=\operatorname{softmax}\left(W_{fuse,i,:}\right),\qquad
f_t^{(i)}=\sum_{j=1}^{T}\alpha_j^{(i)}h_t^{(j)},
$$

$$
g_t^{(i)}=\operatorname{RMSNorm}\left(c_t+f_t^{(i)}\right).
$$

$g_t^{(i)}$ 作为第 $i$ 个草稿层的目标条件，沿 DFlash 的做法走该层的 K/V 注入。混合形式没有新增大矩阵，每层只多 $T$ 个标量权重：共享项保留 DFlash 的通用目标信息，加权项补上“这一层需要哪些深度”的视角。

顺序头只接在并行主干之后，不重跑主干。默认的隐藏修正头把前一位 token 的 embedding 与当前位置隐状态拼在一起，用一个 SwiGLU 分支修正：

$$
\widehat{z}_k=z_k+\operatorname{SwiGLU}\left(\left[\operatorname{Norm}(z_k);\operatorname{Norm}\left(\operatorname{Emb}(y_{k-1})\right)\right]\right),
$$

其中 $y_{k-1}$ 是上一位已经选出的 token，$y_0$ 是块首的锚点。修正后的隐状态再经过与目标模型共享的 LM head，得到 $k$ 位置的分布。与 Markov 头只加低秩转移偏置相比，隐藏修正头同时看前一位 token 和当前位置的表示；论文在 Hy3-A21B 上比较过，Markov 头把平均接受长度从 4.40 提到 4.56，隐藏修正头进一步到 4.60[^10]。DFly-1 默认用隐藏修正头，块大小取 8。

## 3.15.3 训练

训练仍冻结目标模型，共享的 token embedding 和 LM head 也冻结，只更新并行主干、目标条件模块和顺序头。AngelSpec 在训练中分两步走：

1. **冷启动**：先用 D-PACE 加权的混合 LK 损失训练，让并行主干、目标条件和顺序头先对齐到合理的分布。D-PACE 的位置权重由该位置前缀被接受的概率平滑后得到，越靠前的位置权重越高。
2. **端到端目标**：再切换到端到端 TV 目标。对每个训练位置 $i$ 和预测位置 $k$，用草稿与目标分布的一致性估计接受概率 $\alpha_{i,k}$，最大化期望接受长度的代理：

$$
\mathcal{L}_{e2e}=1-\frac{1}{|\mathcal{I}|\gamma}\sum_{i\in\mathcal{I}}\sum_{m=0}^{\gamma-1}\prod_{k=0}^{m}\alpha_{i,k},
$$

其中 $\mathcal{I}$ 是有效监督位置，$\gamma$ 是块内预测位置数。乘积形式让靠前的位置影响更大，因为前面一旦被拒，后面所有草稿都作废；直接优化这个目标在初始化很差时乘积项会很小，所以要先做冷启动。

数据方面，论文用 Open-PerfectBlend 的样本并由目标模型重新生成回答；主实验为公平对比训练 10 个 epoch，消融默认 6 个 epoch。最终代码/数学草稿模型另外加入 700K 条领域 prompt（500K 条代码来自 OpenCodeInstruct 和 OpenCodeReasoning，200K 条数学来自 Big-Math），与评测集做 16-token 连续片段去重后由目标模型重新生成回答，再用同一目标训练 6 个 epoch。数据扩展显著提高了数学和代码的接受长度，但 MT-Bench 从 3.06 小幅降到 3.02，这是向结构化任务专门化的代价[^10]。

## 3.15.4 推理

一次草稿的流程是：并行主干一次前向算出块内各位置的隐状态；顺序头从锚点开始，每一步用上一位草稿 token 的 embedding 修正当前位置的隐状态，再经共享 LM head 采样。除并行主干外，块内多了 $\gamma$ 次很小的顺序操作；块大小为 8 时这部分开销有限，主干不需要重跑。

```python
def dfly1_draft(anchor, g_layers, block_size):
    block = [anchor] + [MASK] * (block_size - 1)
    z, U = parallel_backbone(g_layers, block)
    z = z[1:]  # B-1 个待填充位置
    out, y_prev = [], anchor
    for k in range(len(z)):
        e = target_embed(y_prev)
        z_hat = z[k] + swiglu(concat(rmsnorm(z[k]), rmsnorm(e)))
        y = sample(shared_lm_head(z_hat))
        out.append(y)
        y_prev = y
    return out
```

`g_layers` 是各草稿层的目标条件，由目标模型的各层隐状态算出；`target_embed` 和 `shared_lm_head` 复用目标模型并冻结，代码省略了掩码和采样细节。

论文报告，在 Hy3-A21B 上，DFly-1 的平均接受长度相对 DFlash 提升约 30%（4.79 对 3.69），相对自回归解码的加速为 1.98–2.40×；在并发 4–64 下，吞吐比 DFlash 高 10.5%–11.8%[^10]。在 Qwen3-8B 上的平均接受长度为：MTP 3.24、DFlash 4.57、DSpark 5.32、DFly-1 5.41[^10]。这些数字依赖目标模型、任务、温度和批量；这里的接受长度是草稿侧的指标，实际加速还要看验证成本和引擎实现。

## 3.15.5 代价与边界

- **要训练，而且分两阶段**：D-PACE 加权需要估计各位置的前缀存活概率，端到端 TV 目标又要用草稿与目标分布的一致性；训练成本比 DFlash 高。目标模型更换或块大小明显变化时，草稿和这些统计量都要重来。
- **顺序头不是并行的**：块内 $\gamma$ 步只能一步一步走，块越大，这部分延迟越多；它确实比再跑一次主干便宜，但不是零成本。它的修正也只依赖前一位 token 和当前位置表示，对更长的块内依赖表达有限。
- **目标条件要保存多层隐状态**：需要从目标模型取出 $T$ 层隐状态并维护融合参数；每层只多 $T$ 个标量权重，参数增量小，但激活和读取成本仍在。
- **领域专门化的取舍**：加代码和数学数据能提高结构化任务的接受长度，却可能让对话类任务略降；是否扩展要看服务中的任务分布。
- **无损性**：验证仍由目标模型按第 2 章执行，草稿侧的目标条件和顺序头不改变输出分布。

## 参考文献

[^10]: Hong Liu, Rui Cen, Junhan Shi, et al. *AngelSpec: Towards Real-World High Performance Inference with Speculative Decoding*. 2026. [arXiv:2607.25852](https://arxiv.org/abs/2607.25852).
