---
title: "3.3 REST"
author: silverbeats
icon: book
---

# 3.3 REST

## 3.3.1 动机

Prompt Lookup 只在当前 prompt 内找候选。如果 prompt 里没有可复用的片段，或者任务依赖的是模型在训练时见过、但当前 prompt 没写出来的文本，PLD 就查不到。

Retrieval-Based Speculative Decoding（REST）把查找范围扩大到离线构建的 datastore：先把大量文本 token 化并建立索引，推理时按当前前缀的后缀检索候选续写，再把这些续写组织成树交给目标模型验证[^2]。

## 3.3.2 方法：草稿生成

离线阶段把大量文本 token 化，存进语料库，并为它建立 suffix array；在线阶段用当前前缀的最后 $n_{\max}=16$ 个 token 作为查询，在 suffix array 中定位所有以这个后缀开头的文本段，取出它们后面的 token 作为候选续写。

例如，当前前缀是 `The capital of South`，datastore 中有 `... South Korea is Seoul` 和 `... South Africa is Pretoria`。suffix array 找到这两条记录后，REST 得到两条候选续写：`Korea is Seoul` 和 `Africa is Pretoria`。多条候选共享前缀时还要合并成一棵 Trie：每个节点最多保留 $c=64$ 个分支，树深最多 $m=10$。这样后续验证可以共享前缀，不必为每条候选单独跑一遍目标模型。流程与验证示例如图 3-2 所示。

![图 3-2 REST 示例](/assets/speculative_decoding/ch03-rest.svg)

::: note
REST 的候选来自检索，不是模型生成的。因此检索命中率高度依赖 datastore：如果 datastore 覆盖了当前任务的领域和写法，候选就容易命中；反过来，如果任务内容不在 datastore 中，REST 也找不到可用的续写。
:::

## 3.3.3 方法：草稿验证

和 PLD 一样，REST 的每条候选路径都是确定性的 token 串，路径上每个位置的草稿分布都是 one-hot。区别在于，REST 同时保留多条路径，它们共享前缀；验证时，这些路径会被放进一棵 Trie，让目标模型用一次 forward 算出所有分支的条件分布。

以图 3-2 为例。datastore 命中两条续写：

- $A\to B\to C$，记作绿色分支；
- $A\to C\to D$，记作红色分支。

::: note
两条路径共用根节点 $A$。词表是 $\mathcal{V}=\{A,B,C,D\}$。这里的红色、绿色只是用来区分 Trie 中两个不同位置的 $C$，不是两种不同的 token，也不表示接受或拒绝。
:::

目标模型验证时，把 Trie 铺平成

$$
[\text{Prompt}, A, B, C_{\text{红}}, C_{\text{绿}}, D],
$$

再用 tree attention mask 限制每个节点只能看到自己的前缀。图 3-2 中间的 $\text{query}\times\text{key}$ 表就是这件事：$B$ 行只看见 $A,B$；$C_{\text{红}}$ 行只看见 $A,C_{\text{红}}$；$C_{\text{绿}}$ 行只看见 $A,B,C_{\text{绿}}$；$D$ 行只看见 $A,C_{\text{红}},D$。Prompt 对所有节点可见，所以没有单独占一列。

这里要注意：mask 表中 $A$ 行是 token $A$ 所在位置的 query，它给出的是 $P(B\mid A)$ 和 $P(C_{\text{红}}\mid A)$；$P(A)$ 来自 Prompt 最后位置的 query，所以图上没有单独画这一行。另外，铺平后的下标不是树中的位置编号；$B$ 与 $C_{\text{红}}$ 在同一深度，要共用同一个 position id，$C_{\text{绿}}$ 与 $D$ 也一样。

这样一次 forward 就能读出每个节点所需的目标概率：

| 节点 | 条件 | 读出的概率 |
|---|---|---|
| $A$ | Prompt | $P(A)$ |
| $B$ | Prompt, $A$ | $P(B\mid A)$ |
| $C_{\text{红}}$ | Prompt, $A$ | $P(C_{\text{红}}\mid A)$ |
| $C_{\text{绿}}$ | Prompt, $A,B$ | $P(C_{\text{绿}}\mid A,B)$ |
| $D$ | Prompt, $A,C_{\text{红}}$ | $P(D\mid A,C_{\text{红}})$ |

这里没有额外假设。每个位置的目标分布都是对 $\mathcal{V}$ 的四维分布；我们只取该节点对应 token 的那一维。$P(C_{\text{红}}\mid A)$ 和 $P(C_{\text{绿}}\mid A,B)$ 是两个不同位置的条件概率；它们都由同一次 forward 得到，不需要分别为两条分支再跑模型。

路径的草稿分布仍然是 one-hot，所以路径上每个 token 的接受概率就是目标概率 $P(\cdot\mid\cdot)$；一条路径被完整接受的概率是路径上各条件概率的乘积：

$$
\begin{aligned}
P(A\to B\to C_{\text{绿}}) &= P(A)P(B\mid A)P(C_{\text{绿}}\mid A,B),\\
P(A\to C_{\text{红}}\to D) &= P(A)P(C_{\text{红}}\mid A)P(D\mid A,C_{\text{红}}).
\end{aligned}
$$

两条路径在第二层分叉，是替代关系：目标模型在 $A$ 之后选中 $B$ 就沿绿色分支走，选中 $C_{\text{红}}$ 就沿红色分支走；选中其他 token 就停在这一层。

图 3-2 最右侧画的是其中一轮：目标模型先采到 $A$，在 $A$ 后采到 $B$，于是绿色路径 $A\to B\to C_{\text{绿}}$ 全部被接受；$C_{\text{红}}$ 在第二层落选，$D$ 不参与这一轮验证。

把整棵树放在一轮里看，记 $N$ 为这一轮接受的草稿 token 数。这个 case 的树深为 3，所以 $N\le3$。按 REST 的验证规则，目标模型在每个位置采样一个 token，等于当前路径上的草稿 token 就接受并继续；在分叉处采到 $B$ 就沿绿色分支，采到 $C_{\text{红}}$ 就沿红色分支。按层算：

$$
\begin{aligned}
P(N\ge1)&=P(A),\\
P(N\ge2)&=P(A)\bigl(P(B\mid A)+P(C_{\text{红}}\mid A)\bigr),\\
P(N\ge3)&=P(A)\bigl(P(B\mid A)P(C_{\text{绿}}\mid A,B)+P(C_{\text{红}}\mid A)P(D\mid A,C_{\text{红}})\bigr).
\end{aligned}
$$

所以

$$
\mathbb{E}[N]=P(N\ge 1)+P(N\ge 2) + P(N\ge 3).
$$

这个式子也可以看成五个节点各自的接受概率之和：$A$ 的 $P(A)$，$B$ 的 $P(A)P(B\mid A)$，$C_{\text{红}}$ 的 $P(A)P(C_{\text{红}}\mid A)$，$C_{\text{绿}}$ 的 $P(A)P(B\mid A)P(C_{\text{绿}}\mid A,B)$，$D$ 的 $P(A)P(C_{\text{红}}\mid A)P(D\mid A,C_{\text{红}})$。

REST 的路径是确定性 token 串，所以这里 $q=1$；如果换成训练出来的草稿模型，每个节点不再是 one-hot，接受率要改用 $\min(1,p/q)$。目标模型按第 2 章的接受/残差规则验证每条路径：接受与目标采样一致的前缀，在被拒绝的位置从修正后的目标分布重新采样。

## 3.3.4 训练

REST 不训练草稿模型，也不增加草稿模型权重。它需要准备的是离线 datastore 和 suffix array 索引；这部分是数据处理和索引构建，不是模型训练。

## 3.3.5 推理

每一步推理时，REST 先取当前前缀的后缀做检索，把命中的续写合并成 Trie，再把 Trie 铺平后用一次目标模型 forward 计算整棵树的条件分布，按上面的规则接受一条路径。若检索没有命中，则退回普通自回归。

REST 的额外开销主要来自两处：一是离线构建 datastore 和 suffix array，二是在线检索后构建 Trie、再用 tree attention 验证多个分支。论文报告检索开销低于 $6\%$，每次 token 的检索时间约 $0.2$–$0.7$ ms；随着候选树变宽、变深，验证本身也会变重。论文报告，REST 在 CodeLlama-7B 上约 **2.36×**、在 CodeLlama-13B 上约 **2.27×**，在 MT-Bench 上约 **1.62–1.69×**。这些数字依赖 datastore 和任务，不能和 PLD 的数字直接横比。

## 3.3.6 代价与边界

- **依赖 datastore 覆盖**：datastore 没覆盖的内容就查不到；覆盖领域和写法时更容易命中。
- **内存与维护**：suffix array 需要额外内存，datastore 更新后要维护或重建索引。
- **验证开销**：检索、Trie 构造和 tree attention 都不是零成本；候选树越宽、越深，验证开销越大。

## 参考文献

[^2]: He et al. *REST: Retrieval-Based Speculative Decoding*. NAACL 2024. [arXiv:2311.08252](https://arxiv.org/abs/2311.08252).
