---
title: "3.8 Medusa"
author: silverbeats
icon: book
---

# 3.8 Medusa

## 3.8.1 动机

前面几节的草稿仍然是一步步串行产生的，或者在草稿阶段需要单独跑一个模型。Medusa 换了个方向：**保留目标模型原来的 LM head，再在最后一层隐状态上增加 $K$ 个解码头（head）**。原来的 LM head 预测位置 $t+1$ 的 C；第 $k$ 个 Medusa 头预测位置 $t+k+1$ 的 token，其中 $k=1,2,\dots,K$。这 $K$ 个头都只读同一个 $h_t$，彼此之间没有 token 级依赖，可以并行计算[^3]。

![图 3-8 Medusa 的 K 个解码头与一个头的内部结构](/assets/speculative_decoding/ch03-medusa.svg)

## 3.8.2 方法：草稿生成

第 $k$ 个头的输出是

$$
p_t^{(k)}=\mathrm{softmax}\left(W_2^{(k)}\left(\mathrm{SiLU}\left(W_1^{(k)}h_t\right)+h_t\right)\right).
$$

图 3-8 的下半部分画出了这个头的内部结构。训练开始时，$W_2^{(k)}$ 从目标模型的 LM head 复制初始化，$W_1^{(k)}$ 置零，所以每个头都退化成原来的下一 token 预测；训练开始后，第 $k$ 个头才逐渐学到 C 之后的第 $k$ 个位置。

::: warning

按自回归生成的条件，位置 $t+2$ 的真实分布应该以 C 为条件；但 Medusa 的第 1 个头只拿着 $h_t$ 去猜 C 之后的位置，第 2 个头也看不到 C 和 D。越靠后的头，缺少的条件信息越多，接受率通常越低。

:::

实际使用时，把各头在每一层预测出的 top-k 候选拼成一棵候选树：每个节点记录它来自哪一层、哪条路径；深度为 $k$ 的节点对应第 $k$ 个头的预测。因为各头之间没有 token 级依赖，这棵树不需要草稿模型逐 token 展开，只需要一次目标模型前向得到 $h_t$，再并行算所有头。

## 3.8.3 方法：草稿验证

Medusa 借助 **tree attention** 一次验证整棵候选树：把树按层展平后送进目标模型，用树状 attention mask 保证每个节点只能看到它的祖先路径，再读取每个候选位置的目标分布。得到分布后，按第 2 章的规则逐路径接受或拒绝即可。

::: note

Medusa 论文还提出 **typical acceptance**：不再严格按 $p/q$ 做拒绝采样，而是保留目标分布中概率较高的一批候选。它用“可能丢一点分布精确性”换取更高接受率，属于有损的推理加速选项；正文的主线仍是标准投机采样，它是无损的。

:::

## 3.8.4 训练

Medusa 有两种训练方式[^3]：

- **Medusa-1**：冻结目标模型，只训练这些解码头。各个头用对应的未来位置做交叉熵监督；
- **Medusa-2**：联合训练目标模型和 Medusa 头。目标模型的表示会随训练调整，更适合被多个头读取；论文还配合了自蒸馏目标，用来维持基础模型的生成质量。

初始化时 $W_2^{(k)}$ 复制 LM head、$W_1^{(k)}$ 置零，这使每个头一开始都等价于“预测下一个 token”；随着训练，它们才分别学向更远的位置。

## 3.8.5 推理

草稿生成可以写成：

::: code-tabs

@tab python

```python
def medusa_future(h_t, K):
    # 原 LM head 已经给出 C；下面 K 个头并行给出 C 之后的位置
    return [sample(medusa_head[k](h_t)) for k in range(1, K + 1)]
```

:::

推理时先用目标模型的一次 forward 得到 $h_t$，再用这 $K$ 个头并行构造候选树，最后由目标模型用 tree attention 验证。额外成本主要来自这些头和树的验证；不需要另一个草稿模型的完整前向。论文报告 Medusa-1 约 **2.2×**、Medusa-2 约 **2.3–2.8×**[^3]。

## 3.8.6 代价与边界

- **后头条件不足**：头之间没有 token 级依赖，$K$ 越大，靠后的位置越难猜；
- **需要训练**：Medusa-1 只增加轻量的头，Medusa-2 还要训练目标模型；
- **验证仍需目标模型**：一次 tree attention 验证要覆盖整棵候选树；候选树越大，验证成本越高；
- **typical acceptance 有损**：若使用该选项，输出分布不再与目标模型严格一致。

## 参考文献

[^3]: Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. 2024. [arXiv:2401.10774](https://arxiv.org/abs/2401.10774).
