---
title: 3.6 什么时候停、怎么调度（D5）
author: silverbeats
icon: book
---

# 3.6 什么时候停、怎么调度（D5）

## 3.6.1 固定 $\gamma$ 的两处浪费

这一节要回答一个问题：一轮草稿该猜多长、在什么 batch 与上下文下猜，以及这两个问题为什么必须一起回答。

> **本节用到的第 2 章符号**：$\alpha$ 单 token 接受率，本节按位置记为 $\alpha_d$；$\gamma$ 草稿长度；$\mathbb{E}[L]=(1-\alpha^{\gamma+1})/(1-\alpha)$ 是一轮期望接受长度（2.5）；$c$ 草稿单步相对成本；$S\approx\mathbb{E}[L]/(1+c\gamma)$。2.5 求最优 $\gamma$ 时假设 $\alpha$ 固定，本节要放开这个假设。


第 2 章把 $\alpha$ 当成常数，实际它随位置衰减：第一位接受率 0.9，第三位可能只有 0.6，第五位不到 0.4。固定的 $\gamma$ 于是两头浪费——$\alpha$ 高的样本上 $\gamma$ 太短，本可以多收；$\alpha$ 低的样本上 $\gamma$ 太长，后几位基本是白算的草稿成本。SpecDec++ 的实测里，仅把固定长度换成自适应，就比固定长度基线再高 7–11%（论文报告）[^1]。

## 3.6.2 自适应停止：SpecDec++ 的 MDP 与阈值

把一轮看成一个决策过程：状态是「已经接受了 $d$ 位」，动作是「继续验下一位」或「在这里停」，奖励是这一轮产出除以耗时。继续一步的期望增量是下一位被接受的概率，成本是草稿多一步的 $c$，于是最优决策是一条阈值规则：

$$
\text{继续}\iff \beta_{d+1}>c
$$

这个式子想说的是：当且仅当下一位被接受的概率高过草稿成本，继续才划算；右边不依赖已经走了多远，所以最优策略必然是阈值形式。SpecDec++ 用一个轻量预测头在草稿过程中估计 $\beta_{d+1}$，卡阈值决定长度，LLaMA-2-7B/70B 上报 2.04–2.26×（论文报告）。

这个结论的普适性比它的实现更重要：它把「$\gamma$ 该多长」从超参变成了在线估计，也解释了为什么 2.5 节的表只能给一个平均最优值——真实的 $\gamma^\ast$ 是逐样本、逐位置的。

## 3.6.3 大 batch 与长上下文：两个反例

「batch 一大，投机解码就失效」曾经是共识。理由是：大 batch 下解码从带宽受限转向算力受限，目标模型一次前向已经吃满算力，验证 $\gamma+1$ 个位置不再免费，草稿的串行成本却照付。

MagicDec[^2] 指出这个判断漏了一个变量：瓶颈会随 batch 与序列长度转移。长上下文时 KV cache 的读取成为主导，于是它用稀疏 KV 的草稿模型，并给出选择草稿策略的理论模型；Llama3.1-8B 在 batch 32–256 下最高 2.51×（论文报告）。这说明「大 batch 无效」不是定律，而是「在某个区间、某种瓶颈下无效」。

LongSpec[^3] 处理的是另一头：长上下文里草稿模型的 KV 过大、短文本训练与长文本推理的位置不匹配、树注意力在长序列上低效。对应三招是常数大小的 KV、修正位置索引、注意力聚合；五个长文数据集上 3.26×，QwQ 的 AIME24 长推理上墙钟时间缩短 2.25×（论文报告）。

两个工作指向同一件事：**D5 不是「调一个长度」，而是「判断当前瓶颈在哪，再决定草稿怎么跑」**。

## 3.6.4 多请求调度：batch 内 $\gamma$ 不一致

单请求的实验可以给每个请求单独定 $\gamma$，服务系统里不行。continuous batching 会把不同请求拼进同一个 batch，而每个请求的 $\alpha$ 不同，最优 $\gamma$ 也不同。

三种处理方式各有代价。取 batch 内最小的 $\gamma$：实现最简单，但高 $\alpha$ 的请求被拖累，等于退回固定长度。取各自 $\gamma$ 再 padding：验证的 batch 形状不齐，kernel 利用率下降，padding 的位置还要占 KV。按 $\gamma$ 分桶：把相近长度的请求拼在一起，代价是多一层调度逻辑，且请求到达不均匀时分桶会变空。

**表 3-15　四种调度策略**

| 策略 | 机制 | 收益 | 代价 | 适用 |
|---|---|---|---|---|
| 固定 $\gamma$ | 全局一个长度 | 实现最简单 | 两头浪费，比自适应低 7–11% | 基线、负载稳定 |
| 请求级自适应 | 每请求按 $\beta_{d+1}>c$ 停 | 难样本省、易样本多收 | 需要一个预测头 | 通用服务 |
| 分桶调度 | 按 $\gamma$ 或 $\alpha$ 分桶 | 减少 padding 与等待 | 调度复杂、桶会空 | 大集群、请求量大 |
| 统一 max $\gamma$ + 提前退出 | 全 batch 用最长，各自提前停 | 兼容现有 kernel | 仍有部分浪费 | 改造 vLLM/SGLang 的过渡方案 |

## 3.6.5 与 serving 系统集成

把投机解码接进 vLLM/SGLang 这类系统，要改三个层次。

第一层是模型管理。草稿模型是一个独立的 model runner，有自己的权重、自己的 KV；多请求共享同一份草稿权重，但 KV 必须按请求隔离。显存预算因此变成「目标权重 + 草稿权重 + 目标 KV + 草稿 KV + 树 KV」，`max_num_seqs` 要按这个总账重算。

第二层是 attention kernel。树验证需要自定义 mask，草稿侧的多候选需要一次前向多位置，这两件事都要求 kernel 支持非常规的 batch 形状。EAGLE-3 在 SGLang v0.4.4 上（H100、LLaMA-Instruct 3.1 8B、MT-Bench、链长 3 且不用树）batch=64 时吞吐提升 38%，同文另一处写 40%（论文报告）[^4]，这类数字背后往往就是 kernel 与调度的联合优化。

第三层是调度器。它要知道「这一轮是投机轮」，才能决定怎么拼 batch、什么时候触发验证、验证失败后怎么回收 KV。这一层最容易出问题：投机轮的 KV 生命周期比普通解码长，回收晚了就显存泄漏，回收早了就重算。

**表 3-16　集成的三个层次**

| 层次 | 要改什么 | 主要风险 |
|---|---|---|
| 模型管理 | 草稿权重与 KV 独立分配、按请求隔离 | 显存预算超限、`max_num_seqs` 失效 |
| attention kernel | 树 mask、多位置前向、非常规 batch 形状 | kernel 效率低，抵消算法收益 |
| 调度器 | 识别投机轮、拼 batch、KV 回收 | 生命周期错配导致泄漏或重算 |

**记住这个**：固定 $\gamma$ 是次优的，最优停止是「预测下一位接受概率、低于 $c$ 就停」的阈值策略；batch 与上下文改变瓶颈位置，所以调度要跟着瓶颈走；多请求下 $\gamma$ 是每请求的，不是全局的。

## 参考文献

[^1]: Huang et al. *SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths*. 2024. [arXiv:2405.19715](https://arxiv.org/abs/2405.19715).
[^2]: Chen et al. *MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding*. 2024. [arXiv:2408.11049](https://arxiv.org/abs/2408.11049).
[^3]: Yang et al. *LongSpec: Long-Context Speculative Decoding with Efficient Drafting and Verification*. 2025. [arXiv:2502.17421](https://arxiv.org/abs/2502.17421).
[^4]: Li et al. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*. 2025. [arXiv:2503.01840](https://arxiv.org/abs/2503.01840).
