---
title: "3.13 DFlash：用块扩散一次生成整块草稿"
author: silverbeats
icon: book
---

# 3.13 DFlash：用块扩散一次生成整块草稿

![图 3-13 DFlash 结构图](/assets/speculative_decoding/ch03-dflash.png)


## 3.13.1 动机

自回归解码是串行，速度慢，之前的一些投机解码方法诸如 Medusa 虽然是并行（一次 forward 吐多个草稿 token）但彼此之前不建立因果联系，导致接受率上限低。EAGLE 和 MTP 虽然加速很多，但本质上也是串行出草稿。

DFlash[^8] 采用 Block Diffusion 一次性吐出多个草稿 token。将自回归的 draft 成本从 $T_{draft}=\gamma \cdot t_{step}$ 降低为 $T_{draft}\approx t_{step}$ 不再与生成长度成线性关系。

## 3.13.2 方法：草稿生成

假设目标模型已经处理完 prompt，并且生成了锚点 token  `A`。现在需要草稿模型在描点之后，一次性提出 4 个候选 token（位置 1、2、3、4），交给目标模型进行并行验证。假设目标模型实际会接受的续写是 `B C D E`，但草稿模型事先不知道。

DFlash 的草稿生成分为如下几步（与图 3-13 对应）：

::: steps
1. 准备 hidden states
目标模型处理 prompt 时，抽取若干中间层的 hidden states，融合成目标上下文特征$H_t$，注入草稿模型每一层注意力的 K/V 投影中。
_所谓 “若干中间层” ，通常抽 5 层，从 target model 等间距的抽取，例如 [1, 9, 17, 25, 33]_

$$
H_t=\operatorname{RMSNorm}\left(W_c\left[H^{(l_1)};\dots;H^{(l_5)}\right]\right).
$$

2. 构造草稿块
`[A, <mask>, <mask>, <mask>, <mask>]`，待预测的位置全部填入特殊字符。草稿模型的任务就是“去噪”

3. 并行预测
草稿模型前向传播一次，同时为 4 个 mask 位置输出 token 预测。假设输出 `B' C' D' E'`（其中 `B'` 大概等于target model 需要的 `B`，但往后就有偏差了）
:::

::: tip

EAGLE-3 也读目标特征，但它是把特征和 token embedding 拼接后从草稿模型入口喂进去，草稿层一深，这份目标信息就被逐层稀释；DFlash 把同一份 $H_t$ 放进每一层注意力，所以加深草稿层时目标信息仍然在场。

> 消融中把 KV 注入换成输入拼接，接受长度会下降：Qwen3-4B 用 5 层草稿、块大小 8 时，GSM8K 的平均接受长度从 4.2 降到 3.5[^8]。
:::

## 3.13.3 训练

训练时，DFlash 先让冻结的目标模型读入完整 prompt 和回答，取出并融合每个位置的目标特征，再按上面的方式注入草稿模型。为了让训练块与推理一致，训练器从回答里随机抽 anchor token，以它为块的第一位，后面 $B-1$ 位打 MASK，要求草稿模型一次预测这 $B-1$ 个位置；这正对应推理时每个块都从一个目标模型给出的干净锚点开始。

多个块拼成一条序列一起训练：块内 token 互相可见，块与块之间不可见，都能看到对应的目标特征；token embedding 和 LM head 与目标模型共享并冻结，只更新草稿模型自己的参数（草稿 Transformer 层和 $W_c$）。

块内越靠前的预测位置错了，它后面的候选都要作废，所以训练时给块内位置加权：

$$
w_k=\exp\left(-\frac{k-1}{\gamma_w}\right),
$$

其中 $k$ 是块内位置，$\gamma_w$ 控制衰减（论文在块大小 16、10、8 时分别取 7、5、4），越靠前权重越高。

## 3.13.4 推理

草稿过程可以写成：

::: code-tabs

@tab python

```python
def dflash_draft(anchor, H_t, block_size):
    block = [anchor] + [MASK] * (block_size - 1)
    h = target_embed(block)
    for layer in draft_layers:
        q = layer.Wq(h)
        k = concat(layer.Wk(H_t), layer.Wk(h))
        v = concat(layer.Wv(H_t), layer.Wv(h))
        h = layer.attn(q, k, v)  # 块内双向注意力
        h = layer.mlp(h)
    logits = shared_lm_head(h[1:])
    return sample(logits)  # 一次给出 block_size - 1 个 token
```

:::

这里的 `anchor` 是目标模型上一轮给出的干净 token，`H_t` 是目标模型给出的目标上下文特征；`target_embed` 和 `shared_lm_head` 都复用目标模型并冻结，代码省略了 mask 构造和采样细节。

论文报告在多个模型和任务上取得 6× 以上的无损加速，在 Qwen3-8B 上相对 EAGLE-3 的最高加速约为 2.5×[^8]。这些数字依赖模型、任务、批量、GPU 和块大小；论文默认的草稿模型是 5 层、块大小 16（LLaMA-3.1-8B 用 10），目标特征取 5 层。作者还报告，没有目标特征的 5 层扩散草稿模型只有约 2.7–3.7× 的加速，说明仅靠扩散结构还不够，目标特征是主要增益来源。

## 3.13.5 代价与边界

- **草稿模型仍要训练**：训练时需要冻结的目标模型给出多层特征，并保存或在线计算这些特征；目标模型换了，草稿模型要重训；
- **推理要多维护一份目标特征**：需要维护目标特征的 KV 缓存；草稿模型多了融合投影 $W_c$，每层的 K/V 投影复用原有矩阵，分别作用于 $H_t$ 和草稿隐状态再拼接；相对目标模型这些都很小（论文中 $D=2048$、BF16 的 $W_c$ 约 42 MB，而目标模型约 70 GB）；
- **块内条件仍然弱**：越靠后的位置条件越弱；块越大，一次草稿覆盖的位置越多，但前端一旦被拒，后面连带作废的候选也越多，目标模型验证的序列也越长；
- **块大小的权衡**：论文观察到，用较大块训练的草稿模型可以泛化到较小的推理块，反过来不行；在计算受限的大批量场景，大块的验证成本会吃掉一部分收益。

## 参考文献

[^8]: Chen et al. *DFlash: Block Diffusion for Flash Speculative Decoding*. ICML 2026. [arXiv:2602.06036](https://arxiv.org/abs/2602.06036).
