---
title: "3.6 Draft & Verify"
author: silverbeats
icon: book
---

# 3.6 Draft & Verify

## 3.6.1 动机

使用独立草稿模型要多一份模型参数、显存和草稿计算。Draft & Verify 的想法是：同一个目标模型，草稿阶段少算一部分子层，验证阶段再跑完整模型[^1]。它不引入新模型，也不引入新权重，草稿和验证共享同一套参数。

这里要先把“层”说清楚。以 LLaMA-2-13B 为例，它有 40 个 Transformer block，每个 block 包含一个 Attention 子层和一个 MLP 子层，共 80 个子层。Draft & Verify 跳过的不是连续的某个完整 block，而是这 80 个子层中指定的 Attention 或 MLP；被跳过的子层在草稿 forward 中完全不计算，模型的其他部分继续使用原来的权重。

## 3.6.2 方法：草稿生成

官方仓库对 LLaMA-2-13B 给出的跳过方案是 24 个 Attention 子层和 10 个 MLP 子层，层号从 0 开始：

::: code-tabs

@tab json

```json
{
  "llama2-13b": {
    "attention": [3, 5, 6, 8, 10, 11, 14, 15, 18, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37],
    "mlp": [6, 9, 10, 11, 15, 24, 25, 27, 28, 35]
  }
}
```

:::

::: note
论文 Appendix C 的文字写的是 24 个 Attention 和 12 个 MLP，和官方 `skip_layers.json` 的 10 个 MLP 存在一处不一致；这里按[官方配置](https://github.com/dilab-zju/self-speculative-decoding/blob/main/skip_layers.json)计算。
:::

这 34 个被跳过的子层里，多数落在模型后半段；论文用**贝叶斯优化搜索**跳过方案，优化目标是“每验证一个 token 的平均推理时间”，而不是单独最大化接受率 $\alpha$。搜索结果和消融都显示，后半段的子层更适合跳过；作者没有给出完整的理论解释，这属于实验规律。

拿三个 block 看这个方案怎么落到具体位置：block 3 只在 Attention 列表里，草稿 forward 跳过它的 Attention，MLP 照算；block 6 的 Attention 和 MLP 都在列表里，两个子层都不算；block 9 只在 MLP 列表里，Attention 照算。这里的层号是针对 LLaMA-2-13B 搜出来的，不是通用配方；==换一个目标模型，需要重新搜索==。

这个过程和这三个例子可以画成图 3-6：

![图 3-6 Draft & Verify 的草稿与验证共用同一套目标模型](/assets/speculative_decoding/ch03-draftverify.svg)

## 3.6.3 训练

Draft & Verify 不训练模型，也不需要额外权重。它需要在推理前离线搜索一组要跳过的子层；这个搜索只决定草稿阶段的跳过方案，不更新任何参数。论文用贝叶斯优化搜索每层被跳过的子层组合，搜索代价按模型和目标函数计算；换一个目标模型或换一个任务，通常需要重新搜索。

## 3.6.4 推理

推理时先用跳过方案构造残缺模型，让它自回归生成草稿；再用完整模型一次 forward 验证并向序列追加接受的 token。为什么跳层能加速、为什么不能无限制地跳，可以用第 2 章的加速比公式算一下。按子层数粗略估计，草稿阶段保留了 $46/80$ 的子层，因此草稿 forward 的相对成本约为

$$
c\approx\frac{46}{80}=0.575.
$$

如果 $\alpha=0.6$、$\gamma=4$，那么

$$
S\approx\frac{1-0.6^{5}}{(1-0.6)(1+0.575\times4)}
\approx 0.70.
$$

这个粗算说明，即使跳掉 42.5% 的子层，只要 $\alpha$ 掉到 0.6，投机解码仍然可能是负收益。实际上，当 $c=0.575,\gamma=4$ 固定后，$\alpha=0.8$ 时 $S=1.01$，才堪堪有所提升。

Draft & Verify 的搜索过程就是在 $\alpha$ 和 $c$ 之间找平衡；论文报告的最高加速为 1.99×，但这是特定模型、任务和硬件下的实测结果，不能把 0.575 当成普适的 $c$。

## 3.6.5 代价与边界

- **跳层方案与模型绑定**：跳层方案和目标模型结构、任务相关，换模型或换任务后需要重新搜索；
- **跳得越多，接受率越低**：草稿分布是目标模型去掉部分子层后的分布，跳层越激进，草稿越偏离目标；
- **验证仍需完整模型**：加速上限由“省下的草稿计算”决定，验证成本不会减少。

## 参考文献

[^1]: Zhang et al. *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding*. 2023. [arXiv:2309.08168](https://arxiv.org/abs/2309.08168).
