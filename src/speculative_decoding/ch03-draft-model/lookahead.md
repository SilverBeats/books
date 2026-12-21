---
title: "3.5 Lookahead"
author: silverbeats
icon: book
---

# 3.5 Lookahead

## 3.5.1 动机

Jacobi Decoding 会反复更新一个窗口直到收敛，中间轮次产生的大量猜测在收敛后就丢掉了。Lookahead 的出发点是：这些中间猜测本身就是目标模型给出的文本片段，可以把其中的 n-gram 收集起来作为候选，再用目标模型一次验证，从而跳跃式推进生成过程，显著降低推理延迟[^4][^5]。

## 3.5.2 方法：草稿生成

Lookahead 维护一个二维窗口。记窗口的前瞻位置数为 $W$，回看的迭代步数为 $N$，一次验证最多取 $G$ 条候选。每个解码步里：

1. **lookahead 分支**：用目标模型对窗口中的 $W$ 个位置做 Jacobi 式并行更新，重复 $N-1$ 步；
2. 每一轮更新都会产生新的 token 片段，把这些片段切成 n-gram 放入 n-gram pool；
3. pool 中保存的是目标模型自己猜出来的局部片段，而不是检索库里的文本。

用一个只有三个位置的玩具例子看这个过程。设当前前缀是 $A$，目标模型的贪心续写是 $B,C,A$；窗口初始猜测为 $(B,B,B)$。第一轮：位置 1 看到前缀 $A$，改成 $B$；位置 2 看到 $A,B$，改成 $C$；位置 3 看到错误前缀 $A,B,B$，假设模型仍输出 $B$，于是得到 $(B,C,B)$。第二轮：位置 3 现在看到正确前缀 $A,B,C$，改成 $A$，得到 $(B,C,A)$；第三轮不变，迭代收敛。注意第二轮用的是第一轮的 $(B,C,B)$，而不是同一轮刚改出来的 $B,C,A$，这正是 Jacobi 并行更新的含义。收敛后，pool 里就出现了正确的 n-gram $B,C,A$，验证分支可以把它当作候选。

![图 3-5 Lookahead 示例](/assets/speculative_decoding/ch03-lookahead.gif)

## 3.5.3 方法：草稿验证

验证分支维护当前序列，并从 n-gram pool 中找出以当前 token 开头的候选，取至多 $G$ 条；这些候选被拼进同一个输入序列，用自定义 attention mask 限制每条候选只能看到自己的前缀，然后让目标模型做**一次 forward** 验证。目标模型接受与自身采样一致的候选前缀，接受的部分接回当前序列，拒绝的部分丢弃。

Lookahead 和 Prompt Lookup、REST 有一个本质区别：它没有独立的草稿分布 $q$，候选来自目标模型自己的 Jacobi 轨迹。因此不能直接套用第 2 章的 $\alpha$ 定义；它更接近“目标模型先猜，再用目标模型验证”的并行解码。验证分支保持目标模型的输出分布，所以在标准验证规则下是无损的。

```python
for step in range(num_steps):
    # 1. lookahead 分支：W 个位置并行猜测
    guesses = target.jacobi_step(window)      # window 为 W x N
    pool.add(ngrams(guesses, n=N))

    # 2. verification 分支：取 G 条以当前 token 开头的候选
    candidates = pool.search(current_token, max_candidates=G, length=N)
    accepted = target.verify(candidates, mask=lookahead_mask(candidates))

    # 3. 把接受的前缀接回序列；拒绝的部分丢弃
    append(accepted)
```

## 3.5.4 训练

不需要训练草稿模型，也不需要额外权重。候选完全由目标模型自己的 lookahead 轨迹产生；需要配置的只是窗口和候选参数 $(W,N,G)$。

## 3.5.5 推理

Lookahead 每一步都要让目标模型多算一些 token。lookahead 分支一次更新 $W$ 个位置，验证分支最多检查 $G$ 条 n-gram；论文给出的每步输入 token 量级是 $(W+G)(N-1)$。此外，n-gram pool 要保存和筛选候选，验证还需要自定义 attention mask；接入 FlashAttention 时也要针对这个 mask 做实现。论文默认取 $N=5,W=15,G=15$，并建议 $G$ 与 $W$ 同量级以平衡生成和验证。

论文报告，Lookahead 在整体任务上约 **1.5×–2.3×**，MT-Bench 上约 **1.8×**，代码补全约 **2.3×**，多 GPU 下最高 **4×**；在 FlashAttention 下还有约 **20%** 的端到端提升。这些数字依赖任务、并行配置和是否启用 FlashAttention，不能和 PLD、REST 的数字直接横比。

## 3.5.6 代价与边界

- **额外并行计算**：每一步都有 lookahead 和验证分支的额外计算，$W$、$N$、$G$ 越大越重；
- **实现成本**：需要自定义 attention mask，接入 FlashAttention 等优化时需要专门实现；
- **硬件依赖**：论文报告在张量并行、流水线并行设置下会出现 $0.75$–$0.82\times$ 的减速，说明它并不是在所有硬件布局下都能加速；
- **候选来源**：候选来自目标模型自己的轨迹，不依赖 prompt 或 datastore，但仍受文本局部可预测性的影响。

## 参考文献

[^4]: Fu et al. *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding*. ICML 2024. [arXiv:2402.02057](https://arxiv.org/abs/2402.02057).
[^5]: Se7en. *Speculative Decoding 推测解码方案详解*. 知乎 2025. [URL](https://zhuanlan.zhihu.com/p/1920447613800547342)
