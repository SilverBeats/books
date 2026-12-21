---
title: "3.9 EAGLE-1"
author: silverbeats
icon: book
---

# 3.9 EAGLE-1

![图 3-9 EAGLE-1 模型结构](/assets/speculative_decoding/ch03-eagle-arch.png)

## 3.9.1 动机

使用独立草稿模型时，草稿模型要从离散 token 出发预测下一个离散 token；同一个上下文可以采样出不同的 token，而不同 token 又会把后续隐藏状态带到不同方向，这使“只看当前特征预测下一个特征”变得不确定。EAGLE 提出在**特征层**做自回归草稿[^4]：连续的高维特征比离散 token 更平滑，草稿模型也更容易拟合。

在 EAGLE 的设定里，草稿模型不是从零开始预测。它读取目标模型中间层给出的特征，再把已经采样的 token embedding 一起作为输入，这样既利用了目标模型已经算出的上下文表示，也把“这一个 token 到底采样成了什么”显式注入下一步预测。

## 3.9.2 方法：草稿生成

记目标模型在当前位置给出的特征为 $f_t$（论文使用倒数第二层或指定中间层的隐状态），目标模型已经采样出的下一个 token 为 $x_{t+1}$。EAGLE 的草稿模型是一个轻量 decoder：

$$
f_{t+1}=\operatorname{Decoder}\left(f_t,\operatorname{Emb}(x_{t+1})\right),\qquad
p\left(x_{t+2}\mid \cdot\right)=\operatorname{LMHead}(f_{t+1}).
$$

草稿 token 的生成流程如下：

::: steps

1. 目标模型做一次正常 forward，得到中间层特征 $f_t$，并由原来的 LM head 采样出 $x_{t+1}$；
2. 把 $f_t$ 和 $\operatorname{Emb}(x_{t+1})$ 送入草稿 decoder，得到 $f_{t+1}$，再用目标模型的 LM head 得到 $x_{t+2}$ 的分布并采样；
3. 把 $f_{t+1}$ 和 $\operatorname{Emb}(x_{t+2})$ 继续送入同一个 decoder，重复得到更远的草稿 token。

:::

沿一条路径的伪代码如下：

::: code-tabs

@tab python

```python
# 沿一条路径；m 为树的深度，f_t 与 x_{t+1} 已由目标模型给出
feature = f_t
token = x_{t+1}
draft_tokens = []

for _ in range(m):
    feature = eagle_decoder(feature, Emb(token))
    token = sample(lm_head(feature))
    draft_tokens.append(token)

# 实际会对同一层的所有节点并行递推，重复 m 层得到深度 m 的静态树
```

:::

EAGLE-1 的候选树是**形状预先固定的静态树**：树的深度、每个节点展开多少个子节点都在运行前定好，但节点上的 token 仍由草稿模型按上下文产生。每个节点的特征由父节点的特征和父节点的 token embedding 递推得到；同一深度的节点可以并行计算，用树状 attention mask 隔开不同路径。

## 3.9.3 方法：草稿验证

验证阶段把草稿树交给目标模型，用 tree attention 一次算出树中所有候选位置的目标分布；每个候选节点对应一条从根到该节点的路径。得到这些分布后，按第 2 章的规则逐路径接受或拒绝即可。树 attention 只是让目标模型一次 forward 算出多个候选位置的条件分布；真正决定接受的是每个位置的目标输出分布，而不是隐状态或树中的位置。

## 3.9.4 训练

EAGLE-1 的草稿模型单独训练，目标模型冻结。训练目标是同时约束特征和 token：一边让草稿 decoder 输出的特征贴近目标的下一层特征（特征回归损失），一边用目标 LM head 约束它预测的 token（分类损失）。目标中间层特征和 token 序列都来自目标模型；换成其他模型或换一层特征时，草稿模型需要重训。

## 3.9.5 推理

推理时，目标模型产生特征和第一个采样 token；草稿模型按上面的递推生成固定形状的静态树；目标模型用一次 tree attention 验证整棵树。论文报告 EAGLE-1 在 LLaMA2-Chat 70B 上约 **2.7–3.5×** 加速[^4]。

## 3.9.6 代价与边界

- **需要单独训练草稿模型**：还要读取目标模型的中间特征；
- **静态树不随上下文调整**：树的深度和分支数预先固定，不能按当前上下文重新分配候选；
- **验证仍需完整目标模型**：加速来自草稿模型比目标模型轻，而不是省掉验证；
- **换目标模型或特征层要重训**。

## 参考文献

[^4]: Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. ICML 2024. [arXiv:2401.15077](https://arxiv.org/abs/2401.15077).
