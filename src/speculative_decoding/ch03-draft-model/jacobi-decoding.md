---
title: "3.4 Jacobi Decoding"
author: silverbeats
icon: book
---

# 3.4 Jacobi Decoding

## 3.4.1 动机

Prompt Lookup 和 REST 的候选 token 都来自确定性的 token 串。Jacobi Decoding 换了思路：不查外部文本，也不训练草稿模型，而是把贪心解码本身看成一个方程组[^3]，让多个位置同时更新。这样一次 forward 就能推进多个位置，而不是每生成一个 token 就等一次前向。

## 3.4.2 方法：草稿生成

设：

- $\boldsymbol{x}$：prompt；
- $\boldsymbol{y}=[y_1,y_2,\dots,y_m]$：待生成的序列；
- $m$：生成长度；
- $p(y\mid x)$：LLM 的分布。

贪心解码满足

$$
\left\{\begin{matrix}
\begin{aligned}
y_1&=\text{argmax}\,p(y_1|\boldsymbol{x})\\
y_2&=\text{argmax}\,p(y_2|y_1, \boldsymbol{x})\\
\vdots\\
y_m&=\text{argmax}\,p(y_m|y_{1:m-1},\boldsymbol{x})
\end{aligned}
\end{matrix}\right.
$$

把它改写成 Jacobi 迭代可以求解的方程组，即让每个方程表示“当前位置的预测与当前值的残差”：

$$
\left\{\begin{matrix}
\begin{aligned}
&y_1-\text{argmax}\,p(y_1|\boldsymbol{x})=0\\
&y_2-\text{argmax}\,p(y_2|y_1, \boldsymbol{x})=0\\
&\vdots\\
&y_m-\text{argmax}\,p(y_m|y_{1:m-1}, \boldsymbol{x})=0
\end{aligned}
\end{matrix}\right.
$$

每一轮用上一轮的整段猜测 $\boldsymbol{y}$ 作为条件，并行更新所有位置：

$$
y_i^{(t+1)}=\arg\max p(y_i\mid \boldsymbol{x},y_{<i}^{(t)}),\qquad i=1,\dots,m.
$$

注意右边的条件是上一轮的 $y_{<i}^{(t)}$，不是这一轮已经更新的 token。具体步骤如下：

::: steps
1. **初始化**

   给 $\boldsymbol{y}=[y_1,\dots, y_m]$ 设置初始猜测；猜测可以随机，也可以用简单的策略填充（论文用 `[PAD]`）。

2. **并行前向传播**

   把 $[\boldsymbol{x},\boldsymbol{y}]$ 输入模型做一次 forward，得到每个位置上的 token 分布。

3. **贪婪更新**

   对每个位置取 argmax，得到新的猜测 $\boldsymbol{y}'$。

4. **迭代与收敛**

   重复 Step 2 和 Step 3，直到某次更新后序列不再变化。
:::

![图 3-3 Jacobi 迭代示例](/assets/speculative_decoding/ch03-jacobi.svg)

![图 3-4 Jacobi 迭代示例2](/assets/speculative_decoding/ch03-jacobi-2.webp)

::: note
论文还给出三种具体实现。PJ 把整段序列当作一个块，所有位置同时更新；PGJ 把序列分成大小为 $b$ 的块，块内用 Jacobi 更新，块间按从左到右的顺序推进；HGJ 在生成长度未知时先并行生成前 $h$ 个位置，再回退到自回归，直到遇到 `[EOS]`。上面的公式描述的是 PJ；PGJ 和 HGJ 在此基础上做块级或长度上的处理。
:::

## 3.4.3 方法：草稿验证

Jacobi 没有另外的草稿模型，也没有第 2 章那种独立的接受/残差验证阶段。它的“草稿”是上一轮的猜测，“验证”由同一个目标模型完成：每轮 forward 给出的 argmax 同时修正所有位置；当 $\boldsymbol{y}^{(t+1)}=\boldsymbol{y}^{(t)}$ 时，所有位置都满足各自的贪心方程，序列就是贪心解码的不动点。

因此它保持的是贪心输出的等价性，而不是采样分布：若改用随机采样，迭代过程并不能直接保证输出分布与目标模型一致。这也是它没有 $\alpha$、接受长度和残差分布这些量的原因。需要保持采样分布时，应该用第 2 章或本章其他方法的验证规则。

## 3.4.4 训练

不需要训练，也不加载额外权重。Jacobi 只改变解码循环，模型本身不变，因此可以用于任何自回归 Transformer。

## 3.4.5 推理

每一步推理都对整段当前猜测做一次 forward，取 argmax 更新所有位置，直到序列不再变化。已经稳定的位置在下一轮仍会被重新计算；迭代次数可能接近生成长度，因此收益依赖并行硬件和批量。

论文的 PJ 比自回归基线慢，约 $0.66$–$0.88\times$；PGJ 取块长 $b=3$ 时，在 Opus 上约 $1.34$–$1.38\times$，在 MBart50 的 GPU 设置下约 $1.03$–$1.08\times$。论文报告最高约 $38\%$ 的加速，在更多并行计算资源上接近 $2\times$。

## 3.4.6 代价与边界

- **只保证贪心**：与贪心自回归等价，不直接适用于随机采样；
- **迭代与重算**：每个位置要等上一轮更新，稳定位置也会被重复计算；
- **依赖并行资源**：普通单请求下 PJ 可能比自回归更慢；
- **固定长度与初始化**：未知长度需要额外处理，初值也会影响迭代轮数。

## 参考文献

[^3]: Santilli et al. *Accelerating Transformer Inference for Translation via Parallel Decoding*. ACL 2023. [arXiv:2305.10427](https://arxiv.org/abs/2305.10427).
