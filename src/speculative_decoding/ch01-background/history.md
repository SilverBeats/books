---
title: 1.7 四年简史
author: silverbeats
icon: book
---

# 1.7 四年简史

## 1.7.1 2018：思想源头

Stern 等人提出 blockwise parallel decoding[^1]：一次为多个位置并行预测，然后从前往后接受最长的正确前缀。这是「一次算多个词」最早的形态，但有两个问题：判定用贪心，没有输出分布的保证；候选仍来自同一个模型，速度没有本质提升。之后四年，这个方向基本沉寂。

## 1.7.2 2022：范式确立

2022 年，Leviathan 与 Chen 几乎同时给出今天意义上的方案[^2]：一个独立的小模型连着猜 $\gamma$ 个词，目标模型一次前向验证，接受/拒绝规则用拒绝采样修正，因此输出分布与目标模型严格一致。Leviathan 报告 2–3×，Chen 报告 2–2.5×。

这两篇定下了此后所有论文的骨架与术语：草稿模型（draft model）、目标模型（target model）、接受率（acceptance rate）、接受长度（acceptance length）。今天读任何一篇投机解码论文，都能在它的记号里找到这四个名字。

## 1.7.3 2023：第一次扩张

范式确立后，论文沿着几个方向迅速铺开：

- **系统化**：SpecInfer[^3] 把「多个草稿」组织成一棵 token 树，用 tree attention 一次验证多条候选路径，并解决了因果模型并行解码带来的输出不一致问题，端到端做到 1.5–2.8×。
- **免训练草稿**：LLMA 从参考文本里抄片段，REST[^4] 从语料或上下文里检索草稿。它们不训练新模型，在摘要、RAG、代码补全这类「有参考」的任务上非常划算。
- **理论**：SpecTr[^5] 把逐 token 的接受判定推广成「每个位置 k 个候选」的序列级最优传输问题，给出了更大的优化空间，2.13×。
- **训练**：DistillSpec[^6] 系统研究了草稿器该用什么散度、训练数据从哪来，比标准投机解码再快 10–45%；Online SD 用真实请求在线更新草稿器。

到 2023 年底，「草稿怎么来」成了主战场，独立小模型不再是唯一答案。

## 1.7.4 2024：自投机与特征级

这一年有两个标志性转向。

一是**不再依赖第二个模型**。Medusa[^7] 在目标模型上挂多个解码头，一次前向长出多条候选；Draft&Verify 用跳层自投机，完全免训练就有 1.99×；LayerSkip 把早退写进训练目标。

二是**特征级外推**。EAGLE 发现，在目标模型倒数第二层的特征上做自回归，接受率显著高于在 token 或隐藏状态上做，报告 2.7–3.5×；半年后的 EAGLE-2 用置信度动态扩展树，做到 3.05–4.26×。

调度侧也在这一年成形：SpecDec++[^8] 把「一轮跑多长」建模成马尔可夫决策过程，证明最优策略是一个简单阈值；MagicDec 则证明在长上下文、大 batch 下投机解码依然有效（2.51×），打破了「batch 一大就没收益」的旧结论。

## 1.7.5 2025–2026：三条新前线

- **推理模型**：长链式思维上，token 级接受率随 $\gamma$ 快速衰减，加速比被算术性地封顶。于是出现步骤级并行（Lookahead Reasoning，1.4×→2.1×）和思想级起草（SCoT，延迟降 48–66%）。
- **扩散草稿**：DFlash[^9] 用 block diffusion 一次前向出一整块草稿，把「起草」本身也并行掉，报告 >6×。
- **长上下文与 agent**：LongSpec 用常量 KV 的草稿模型、专门的位置索引与混合树注意力做到 3.26×；RAPID 用检索增强的草稿应对长上下文；还有工作把投机执行推广到工具调用。

## 1.7.6 时间线

表 1-5 把上面的叙述压成一条线：

| 年份 | 代表工作 | 主要贡献 | 报告加速 |
|---|---|---|---|
| 2018 | Stern et al. | 块并行 + 贪心前缀接受，思想源头 | 未强调 |
| 2022 | Leviathan、Chen | 独立草稿 + 拒绝采样，输出无损 | 2–3× |
| 2023 | SpecInfer、REST、SpecTr、DistillSpec | 树 + 系统、检索、最优传输、训练 | 1.5–3.5× |
| 2024 | Medusa、EAGLE、EAGLE-2、SpecDec++、MagicDec | 多头、特征级、自适应、长上下文 | 2.2–4.3× |
| 2025–26 | EAGLE-3、LongSpec、DFlash、Lookahead Reasoning、SCoT | 训练时测试、长上下文、扩散、推理模型 | 最高 6.5× |

## 1.7.7 一个规模数字

2026 年 12 月在 arXiv 上检索 `all:"speculative decoding"`，共 986 条结果，其中 2024 年 109 篇、2025 年 263 篇、2026 年 600 篇。热度在加速上涨，但骨架仍然是第 1.6 节的五个维度。

## 参考文献

[^1]: Stern et al. *Blockwise Parallel Decoding for Deep Autoregressive Models*. NeurIPS 2018. [arXiv:1811.03115](https://arxiv.org/abs/1811.03115).
[^2]: Leviathan et al. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192); Chen et al. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318).
[^3]: Miao et al. *SpecInfer*. ASPLOS 2024. [arXiv:2305.09781](https://arxiv.org/abs/2305.09781).
[^4]: Yang et al. *REST*. 2023. [arXiv:2311.08252](https://arxiv.org/abs/2311.08252).
[^5]: Wang et al. *SpecTr*. NIPS 2023. [arXiv:2310.15141](https://arxiv.org/abs/2310.15141).
[^6]: Zhou et al. *DistillSpec*. ICLR 2024. [arXiv:2310.08461](https://arxiv.org/abs/2310.08461).
[^7]: Cai et al. *Medusa*. 2024. [arXiv:2401.10774](https://arxiv.org/abs/2401.10774); Li et al. *EAGLE*. 2024. [arXiv:2401.15077](https://arxiv.org/abs/2401.15077).
[^8]: Huang et al. *SpecDec++*. 2024. [arXiv:2405.19715](https://arxiv.org/abs/2405.19715); MagicDec [arXiv:2408.11049](https://arxiv.org/abs/2408.11049).
[^9]: LongSpec [arXiv:2502.17421](https://arxiv.org/abs/2502.17421); DFlash [arXiv:2602.06036](https://arxiv.org/abs/2602.06036); Lookahead Reasoning [arXiv:2506.19830](https://arxiv.org/abs/2506.19830).
