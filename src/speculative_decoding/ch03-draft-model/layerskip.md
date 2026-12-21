---
title: "3.7 LayerSkip"
author: silverbeats
icon: book
---

# 3.7 LayerSkip

## 3.7.1 动机

Draft & Verify 的跳层方案是离线搜出来的，它假设去掉某些子层之后，剩下的模型仍然能给出可用的草稿分布。LayerSkip 换了一个思路：**在训练阶段就让模型学会早退，使中间层也能直接输出 token，而不是等到推理时再临时拼一个残缺的模型**[^2]。这样草稿仍然来自同一个目标模型，验证也仍然由完整模型完成。

## 3.7.2 方法：草稿生成

训练完成后，推理阶段可以把第 $E$ 层当作草稿出口：只跑前 $E$ 层，用所有层共享的 LM head 读出下一个 token，再把这个 token 接回前缀继续跑前 $E$ 层，重复 $\gamma$ 次得到草稿。因为前 $E$ 层就是目标模型自身的层，草稿和验证不需要两套权重。

## 3.7.3 训练

LayerSkip 的关键是层 dropout 和早退损失。对一个有 $L$ 个 block 的模型，第 $l$ 层的 dropout 概率取

$$
p_{l,t}=S(t)D(l)p_{\max},\qquad D(l)=2^{l/(L-1)}-1.
$$

这里层号 $l$ 从 0 到 $L-1$，$D(l)$ 从 0 单调增加到 1，所以前面的层几乎不 drop，后面的层更容易被 drop；$p_{\max}$ 控制最大 drop 概率，论文取 $0.1$。$S(t)$ 是训练步数相关的调度，用来让模型先学会正常前向，再逐渐适应跳层。所有层共享同一个 LM head，并在每个中间层加一个早退损失，使第 $l$ 层的隐状态也能被直接读成下一 token 的分布。

这个式子可以代几个数看。若 $L=4$、$S(t)=1$、$p_{\max}=0.1$，四层的 $D(l)$ 依次是 $0$、$0.26$、$0.59$、$1$，对应的丢弃概率是 $0$、$0.026$、$0.059$、$0.1$。也就是说，最前面一层几乎不会被丢掉，最后一层最多有 10% 的概率被丢掉。图 3-7 的上半部分画出了这四个 block 和它们对应的丢弃概率。

层 dropout 让模型在训练中习惯“少算几层”；早退损失则让每一层都具备直接预测下一个 token 的能力。训练完成后，推理阶段才可以使用上面的早退出口。

## 3.7.4 推理

可以写成下面的伪代码：

::: code-tabs

@tab python

```python
def layer_skip_decode(prefix, gamma, E):
    # 草稿：只跑前 E 层，用共享 LM head 读出下一个 token
    draft = []
    state = prefix
    for _ in range(gamma):
        hidden = target.run_layers(state, 0, E)
        y = sample(shared_lm_head(hidden[-1]))
        draft.append(y)
        state = state + [y]

    # 验证：完整 L 层；复用前缀前 E 层的 KV 和草稿最后位置的 query
    logits = target.verify(prefix + draft, reuse_prefix_layers=E)
    return accept_prefix(prefix, draft, logits)
```

:::

LayerSkip 的草稿和验证分工可以画成图 3-7：

![图 3-7 LayerSkip 的早退训练与推理时的 KVQ 复用](/assets/speculative_decoding/ch03-layerskip.svg)

图 3-7 中，L=4、E=2：草稿只跑前两层，早退 LM head 给出草稿 token；验证仍跑完整四层，前缀前两层的 KV 和草稿最后一个位置的 query 通过 KVQ cache 复用，不需要重新计算前缀的前两层。

论文报告，LayerSkip 在 CNN/DM 上约 **2.16×**、代码补全约 **1.82×**、TOPv2 上约 **2.0×**；这些数字依赖早退层 $E$、草稿长度和模型。

## 3.7.5 代价与边界

- **需要训练**：层 dropout 和早退损失都要加到主模型训练中，不能直接挂到任意已训练模型上；
- **早退质量有限**：越早退出，草稿越容易偏离完整模型；
- **验证仍需完整模型**：加速来自草稿阶段的省算，验证成本不减少；
- **推理前的静态选择**：出口层 $E$ 和草稿长度 $\gamma$ 需要按模型、任务和硬件权衡。

## 参考文献

[^2]: Elhoushi et al. *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. ACL 2024. [arXiv:2404.16710](https://arxiv.org/abs/2404.16710).
