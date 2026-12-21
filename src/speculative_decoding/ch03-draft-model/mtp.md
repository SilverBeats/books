---
title: "3.11 MTP"
author: silverbeats
icon: book
---

# 3.11 MTP

## 3.11.1 动机

Medusa 和 EAGLE 都是在目标模型旁边增加模块；MTP（Multi-Token Prediction）把未来 token 的预测放进目标模型本身的训练，结构上是一个串行的轻量级模块[^7]。它和 EAGLE 一样在草稿模块中使用前一个 token 的 embedding，但与 EAGLE 独立的草稿模型不同，MTP 的模块和目标模型在预训练阶段一起训练，输出头也共享。

## 3.11.2 方法：草稿生成

DeepSeek-V3 的 MTP 模块定义为

$$
h_i^k=\operatorname{TRM}_k\left(M_k\left[\operatorname{RMSNorm}(h_i^{k-1});\operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\right]\right),
$$

其中 $h_i^0$ 是主模型在位置 $i$ 的隐状态，$t_{i+k}$ 是位置 $i+k$ 的真实 token，$M_k\in\mathbb{R}^{d\times2d}$ 把拼接后的 $2d$ 维向量投影回 $d$ 维，$\operatorname{TRM}_k$ 是一个 Transformer block，所有 MTP 模块共享输出头。模型图如图 3-12 所示。

![图 3-12 DeepSeek-V3 MTP 的训练结构](/assets/speculative_decoding/ch03-mtp-arch.png)

用一个例子说明流程，假设从位置 $i=2$ 开始预测：

- $k$：MTP 的深度索引。DeepSeek-V3 主要使用 MTP-1，即 $k=0$ 是主模型的常规 next-token 预测，$k=1$ 是第一个额外的 MTP 模块。$k$ 越大，预测越远。
- $h_i^k$：深度 $k$、位置 $i$ 上的 hidden state。上标 $k$ 表示“经过了几层 MTP 模块的传播”，下标 $i$ 表示序列中的位置。
- $t_i$：序列中第 $i$ 个位置的真实 token。

::: steps

1. 深度 $k=0$（主模型）：主模型在位置 2 产生 hidden state $h_2^0$，用它预测 $t_3$，同时 $h_2^0$ 被送入 MTP 模块 1。
2. 深度 $k=1$（MTP 模块 1）：模块接收 $h_2^0$ 和 $t_3$ 的 embedding，经过一个 Transformer block 产生 $h_2^1$；$h_2^1$ 用来预测 $t_4$，同时传给 MTP 模块 2。
3. 深度 $k=2$（MTP 模块 2）：模块接收 $h_2^1$ 和 $t_4$ 的 embedding，产生 $h_2^2$，用来预测 $t_5$。

:::

::: note

每一步 MTP 模块都能看到它要预测的 token 的前一个真实 token（$t_3$ 之于 $t_4$，$t_4$ 之于 $t_5$），保持了完整的因果链。所有 MTP 模块共享输出头，也共享主模型的 Embedding Layer。

:::

也就是说，第 $k$ 个模块用“上一层隐状态 + 下一个 token 的 embedding”预测再下一个 token。训练时如果使用 $D$ 个 MTP 模块，它们会按 $k=1,2,\dots$ 顺序相连；DeepSeek-V3 训练时取 $D=1$，只使用第一个 MTP 模块。

## 3.11.3 训练

MTP 不是后挂的推理模块，而是把未来 token 的预测加入目标模型的预训练目标：深度 $k$ 的模块在位置 $i+k+1$ 上做 token 预测，损失和主模型的 next-token 损失一起训练。每个深度都有自己独立的 Transformer block，模块之间通过上一层隐状态顺序连接；token embedding 和 LM head 与主模型共享。训练结束后，MTP 模块可以保留用于草稿生成，也可以在不需要加速时丢弃。

按论文的训练结构，每增加一个预测深度就要增加一个顺序 MTP 模块，参数和训练代价随之增加；因此 DeepSeek-V3 选择 $D=1$。

## 3.11.4 推理

推理时，主模型给出 $h_i^0$ 和 C 后，MTP-1 产生 D，主模型验证；论文报告第二个 token 的接受率为 85%–90%，TPS 提升约 **1.8×**[^7]。如果需要预测更远的 token，也可以把同一个 MTP-1 反复迭代：把 MTP-1 输出的 $h_i^1$ 和采样出的 D 的 embedding 再次送入 MTP-1，继续生成后续草稿。但 MTP-1 只在“主模型隐状态 + 真实 token”的输入上训练过，迭代时看到的是自己的输出，分布不完全一致，越往后的草稿接受率越低。

## 3.11.5 代价与边界

- **改变预训练**：MTP 模块必须和目标模型一起训练，不能直接挂到任意一个已经训练好的模型上；
- **D>1 有额外成本**：每增加一个深度就多一个 Transformer block，训练和推理的模块开销都会增加；
- **推理支持**：推理引擎需要支持 MTP 模块，并设置验证和草稿生成的流程；
- **迭代复用有分布偏移**：用同一个 MTP-1 生成更远 token 时，越往后接受率越低。

## 参考文献

[^7]: DeepSeek-AI. *DeepSeek-V3 Technical Report*. 2024. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437).
