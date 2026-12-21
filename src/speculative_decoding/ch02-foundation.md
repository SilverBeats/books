---
title: 2 范式的开始
author: silverbeats
icon: book
---
# 2 范式的开始

::: tip 一些术语

- 质量：probability mass，是指分布落在某个 token 上的概率，而非物理意义上的重量
- 残差重抽：residual resampling，是指从残差分布 $\max(0,p-q)$ 归一化后采样

:::

2022 年，Google 一篇论文[^1] 正式给出投机解码具体方案：一个独立的小模型 $q$（草稿模型）连着猜 $\gamma$ 词，目标模型 $p$ 一次前向验证，当要拒绝草稿时，在**残差分布**上进行重采样。

虽然草稿模型与目标模型不同，但是通过**残差分布**是可以保证最后输出的分布与目标模型一致。

## 2.1 流程概述

![图 2-1 投机采样 overall](/assets/speculative_decoding/ch02-overall.svg)

流程图如图 2-1 所示，那么加速在哪？

草稿模型的参数量通常远小于目标模型，差好几个量级，例如在 Leviathan[^1] 中目标模型是 T5-XXL (11B)，而草稿模型是 T5-small (77M=0.077B, $\approx 1/143$), T5-base (250M=0.25B, $= 1/44$), T5-large (800M=0.8B, $1/13.75$)。

按照图 2-1 所示的投机解码示例，耗费的时间：3 次「草稿模型 forward」 + 1 次「目标模型 forward」，得到 3 个输出 token；如果不用投机解码，那么输出 3 个 token 就需要 3 次「目标模型 forward」。

::: tip

从示例中也可以看出，接受的草稿长度越高，加速越多，如何让草稿 token 尽可能多地 被接收这也是后续研究的内容之一。

:::

## 2.2 定义问题

接着图 2-1，假设词表 $\mathcal{V}=\{A,B,C\}$，在 $x_3$ 这个位置上，草稿模型分布 $q(x_3)=(0.5, 0.3, 0.2)$，目标模型分布 $p(x_3)=(0.7, 0.2, 0.1)$。

先定义两个符号：

- $u(x)$：草稿抽到 $x\in\mathcal{V}$ 时收下它的概率
- $b(x)$：残差分布。本轮被拒后重新按分布 $b$ 采样，抽到 $x\in\mathcal{V}$ 的概率，$b(A)+b(B)+b(C)=1$

---

先看 A，什么情况下 $x_3$ 这个位置会输出 A？有两条路：

1. 草稿抽到 A 并收下：$q(x_3=A)u(A)=0.5\,u(A)$；
2. 草稿抽到的词被拒，再按分布 $b$ 重采得到 A，概率 $R\,b(A)$，其中 $R$ 是拒绝的总概率。其中拒绝概率 $R$ 等于 1 减去所有被接受的质量（概率）：

$$
\begin{aligned}
R&=1-\left(q(x_3=A)u(A)+q(x_3=B)u(B)+q(x_3=C)u(C)\right)\\
&=1-\left(0.5u(A)+0.3u(B)+0.2u(C)\right)
\end{aligned}
$$

综上，$P(A)=0.5\,u(A) + R\,b(A)$。

B、C 同理：$P(B)=0.3\,u(B) + R\,b(B)$，$P(C)=0.2\,u(C) + R\,b(C)$

一般表达式为：

$$
P(x)=q(x)u(x) + \underbrace{\left(1 - \sum_y^{\mathcal{V}} q(y)u(y)\right)}_{R}b(x)
$$

==**定义问题**：$P(x)$ 是一个耦合了 $p,q$ 两个分布的分布。如何设置 $u(x),b(x)$ 才能让 $P(x)$ 与目标模型输出分布 $p(x)$ 一致？即：==

$$
p(x)=q(x)u(x) + \underbrace{\left(1 - \sum_y^{\mathcal{V}} q(y)u(y)\right)}_{R}b(x)
$$

## 2.3 求解方程

上节定义的问题，是道解方程问题。已知条件：

- $p(A)=0.7, p(B)=0.2, p(C)=0.1$
- $b(A)+b(B)+b(C)=1$

去求解 $u(A), u(B), u(C), b(A), b(B), b(C)$，方程少，未知数多，解不唯一。所以还要加一条偏好：**能接受就尽量接受**。因为拒绝意味着这一轮要重新采样，接受率越高，走得越远，加速越快。

### 2.3.1 求解 $u(x)$

易知，$R\,b(x) \ge 0$，故

$$
\begin{aligned}
p(x)&=q(x)\,u(x)+R\,b(x)\\
q(x)\,u(x) &\le p(x) \\
u(x) & \le \frac{p(x)}{q(x)}
\end{aligned}
$$

考虑到 $\frac{p(x)}{q(x)}$ 可能大于 1，但概率最多就是 1，再结合预设的“尽可能多地接受”的偏好，所以最终：

$$
\begin{aligned}
u(x)&=\min\left(1, \frac{p(x)}{q(x)}\right)\\
\alpha&=\mathbb{E}_{x\sim q}[u(x)]\\
&=\sum_{y\in\mathcal{V}} q(y)\min\left(1, \frac{p(y)}{q(y)}\right)\\
&=\sum_{y\in\mathcal{V}} \min\left(q(y), p(y)\right)
\end{aligned}
$$

::: note

这里 $\alpha$ 是给定位置（给定前缀）下，对草稿分布 $q$ 取平均后的接受率

:::

现在知道了 $u(x)$，那么拒绝的总概率 $R$ 亦可求出：

$$
\begin{aligned}
R&=1-\sum_{x\in\mathcal{V}}q(x)u(x)\\
&=1-\sum_{x\in\mathcal{V}}q(x)\min\left(1, \frac{p(x)}{q(x)}\right)\\
&=1-\sum_{x\in\mathcal{V}}\min\left(q(x),p(x)\right)\\
&=\frac{1}{2}\sum_{x\in\mathcal{V}} |p(x)-q(x)|\\
&=\sum_{x\in\mathcal{V}}\left(p(x)-q(x)\right)^+\\
&=\sum_{x\in\mathcal{V}}\max\left(0, p(x)-q(x)\right)\\
&=1-\alpha
\end{aligned}
$$

回到例子，对应的数值为：

$$
u(A)=1,\qquad u(B)=\frac23,\qquad u(C)=\frac12,\qquad \alpha=0.8,\qquad R=0.2
$$

### 2.3.2 求解 $b(x)$

目前，已知 $p(x)=P(x)=q(x)u(x)+Rb(x)$，并且 $u(x),R$ 都已经求出，所以 $b(x)$ 的值为：

$$
\begin{aligned}
b(x)&=\frac{p(x) - q(x) \min(1, p(x) / q(x))}{R}\\
&=\frac{p(x) -\min(q(x), p(x))}{R}\\
&=\frac{\max(p(x) - q(x), 0)}{R} \\
&=\frac{\max(p(x) - q(x), 0)}{\sum_{x\in\mathcal{V}}\max\left(0, p(x)-q(x)\right)}
\end{aligned}
$$

回到例子，对应的数值为：

$$
b(A)=1,\qquad b(B)=0,\qquad b(C)=0
$$

### 2.3.3 示例结果汇总

$u(x),b(x)$ 这三个公式是需要理解并记住的

| Token | $p$ | $q$ | $u(x)$ | $\max(p-q,0)$ | $b$(归一化) |
| ----- | ----- | ----- | ---------- | --------------------- | ------------- |
| A     | 0.7   | 0.5   | 1          | 0.2                   | 1             |
| B     | 0.2   | 0.3   | 2/3        | 0                     | 0             |
| C     | 0.1   | 0.2   | 1/2        | 0                     | 0             |

该位置的平均接受率为 $\alpha=\sum_x q(x)u(x)=0.8$，拒绝总概率 $R=1-\alpha=0.2$。

呼应开头，通过上述公式推导，我们就能明白，虽然草稿模型与目标模型不同，但是通过**残差分布 $b(x)$** 是可以保证最后输出的分布与目标模型一致的。

### 2.3.4 伪代码

投机解码，保底生成 1 个 token，最多 $\gamma + 1$ 个

::: code-tabs#python

@tab python

```python
# Step 1: 草稿模型生成 γ 个 token 和对应分布
# draft_tokens = [x_1, ..., x_γ]
# q_list[i] 是生成 x_i 时的分布 q_i
draft_tokens, q_list = Draft(x, γ)

# Step 2: 目标模型一次 forward
# p_list[0] 对应 p_1，用来验证 x_1
# p_list[γ] 对应 p_{γ+1}，用于最后补采样
p_list = Target([x] + draft_tokens)

tokens = []
all_accepted = True

# Step 3: 逐个验证
for i in range(γ):
    x_i = draft_tokens[i]  # token id
    # 注意, p_i, q_i 都是形如 (vocab_size, ) 的 tensor
    p_i = p_list[i]        # 目标分布
    q_i = q_list[i]        # 草稿分布

    # 计算具体 token x_i 的接受概率 u_i(x_i)
    accept_prob = min(1.0, p_i[x_i] / q_i[x_i])

    if U(0, 1) <= accept_prob:
        tokens.append(x_i)          # 接受
    else:
        # 拒绝：从残差分布采样修正 token
        residual = torch.clamp(p_i - q_i, min=0)
        residual = residual / residual.sum()
        tokens.append(sample(residual))
        all_accepted = False
        break

# Step 4: 全部接受时，目标模型再补一个 token
if all_accepted:
    tokens.append(sample(p_list[γ]))   # p_{γ+1}

return tokens
```

:::

## 2.4 其他公式

### 2.4.1 期望生成长度 $\mathbb{E}(L)$

定义指示变量：

$$
I_i= \begin{cases}
 1 & \text{ if 前 } i \text{ 个草稿 token 都被接受}  \\
 0 & \text{ otherwise}
\end{cases}
$$

对任意 0/1 变量 $I$，满足 $\mathbb{E}(I)=0\cdot P(I=0)+1\cdot P(I=1)=P(I=1)$

第 $i$ 个草稿 token 能被接收，需要前 $i-1$ 个都接受，且第 $i$ 个也接受，因此：

$$
P(I_i=1)=\prod_{j=1}^i\alpha_j
$$

故，期望接受的草稿 token 数 $\mathbb{E}(N)$ 为：

$$
\begin{aligned}
\mathbb{E}(N)=\mathbb{E}(I_1)+\dots + \mathbb{E}(I_\gamma)=\sum_{i=1}^{\gamma}\prod_{j=1}^i\alpha_j
\end{aligned}
$$

通过上节，在已知某个位置的 token 的草稿、目标模型分布后，我们可以很快地算出该位置的平均接受率 $\alpha$。如果每个位置的平均接受率 $\alpha_i$ 都近似为同一个 $\alpha$，则：

$$
\mathbb{E}(N)=\alpha + \alpha^2 + \dots + \alpha^\gamma=\frac{\alpha(1-\alpha^\gamma)}{1-\alpha}
$$

那如果算上 bonus token，则期望生成的 token 数 $\mathbb{E}(L)=1+\mathbb{E}(N)=\frac{1-\alpha^{\gamma + 1}}{1-\alpha}$

### 2.4.2 加速比 $S$

正如前文所言，每进行一次投机解码，付出的代价是：1 次目标模型 forward + $\gamma$ 次草稿模型 forward。

假设草稿 forward 的成本是目标模型 forward 的 $c$ 倍，一轮投机解码耗时为：

$$
t_{\text{round}}\approx (1 + c\gamma)t_{\text{target}}
$$

所谓加速比，就是快了多少倍。原来直接使用 Target 模型生成 $\mathbb{E}(L)$ 个 token 耗时 $\mathbb{E}(L)t_{\text{target}}$，而现在只需要 $t_\text{round}$，故加速比 $S$：

$$
\begin{aligned}
S&=\frac{\mathbb{E}(L)t_{\text{target}}}{t_{\text{round}}}\approx\frac{\mathbb{E}(L)}{1+c\gamma}\approx\frac{1-\alpha^{\gamma + 1}}{(1-\alpha)(1+c\gamma)}
\end{aligned}
$$

### 2.4.3 一些观察

1. **$\mathbb{E}(L)$ 有上限**。当 $\gamma\rightarrow \infty$ 时，$\mathbb{E}(L)\rightarrow \frac{1}{1-\alpha}$
2. **$S$ 先升后降**。刚开始随着 $\gamma$ 的增加，虽然分子分母都在变大，但因分母有 $c\gamma$，故分子增幅更大，$S$ 上升。但 $\mathbb{E}(L)$ 有上限，$\gamma$ 达到一定程度后分子增幅很小，分母后来居上，$S$ 下降。总体呈先升后降。

## 2.5 需要记忆的公式

| 符号              | 描述                               | 公式                                                    |
| ----------------- | ---------------------------------- | ------------------------------------------------------- |
| $u(x)$            | 具体 token 的接受概率              | $\min(1, p(x)/q(x))$                                    |
| $\alpha$          | 给定位置的平均接受率               | $\sum_x \min(p(x),q(x))$                                |
| $R$               | 拒绝总概率                         | $1-\alpha=\sum_x \max(p(x)-q(x),0)$                     |
| $r(x_i)$          | 残差质量                           | $\max(p(x_i)-q(x_i),0)$                                 |
| $b(x_i)$          | $x_i$ 在残差分布 $b(x)$ 上的取值   | $r(x_i)/\sum_y r(y)$                                    |
| $\mathbb{E}(L)$   | 期望生成长度                       | $\frac{1-\alpha^{\gamma + 1}}{1-\alpha}$                |
| $S$               | 加速比                             | $\frac{1-\alpha^{\gamma + 1}}{(1-\alpha)(1+c\gamma)}$   |

## 参考文献

[^1]: Leviathan et al. *Fast Inference from Transformers via Speculative Decoding*. ICML 2023 Oral. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).