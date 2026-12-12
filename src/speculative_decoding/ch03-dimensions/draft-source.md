---
title: 3.2 草稿从哪来（D1）
author: silverbeats
icon: book
---

# 3.2 草稿从哪来（D1）

## 3.2.1 分野：草稿的成本从哪来

这一节要回答一个问题：验证框架不变，草稿可以由什么产生，五种来源各自把 $\alpha$ 和 $c$ 推到什么位置。

> **本节用到的第 2 章符号**：$p$ 目标模型分布，$q$ 草稿分布；$\alpha=1-\mathrm{TV}(p,q)$ 是单 token 接受率（2.3）；$\gamma$ 是每轮草稿长度；$c$ 是草稿单步相对目标单步的墙钟成本；端到端加速比 $S\approx(1-\alpha^{\gamma+1})/\big((1-\alpha)(1+c\gamma)\big)$（2.5）。


草稿的本质是「能便宜地给出分布 $q$ 的东西」。五派的差别只在两处：$q$ 从哪里来，每轮为它付多少钱。前者定 $\alpha$ 的天花板——$q$ 与 $p$ 的 TV 由模型与数据决定，验证规则改不了；后者定 $c$ 的下限——多一份权重、多一次前向、多一段串行，都记在分母上。

## 3.2.2 独立小模型：最直白，也最受 tokenizer 约束

直觉是「同家族的 1B 和 70B 想法接近」，小模型先写，大模型批改。两篇同期论文给出上界：Leviathan 等在 T5-XXL 上报 2–3×[^1]，Chen 等在 Chinchilla 70B 上报 2–2.5×（均为论文报告）[^2]。它免训练、实现简单，代价是多一份显存、$c$ 约等于参数量之比（0.5B 配 7B 约 0.07），两个模型还必须共用 tokenizer。

**表 3-3　独立小模型**

| 机制 | 代表方法 | 典型加速（论文报告） | 成本 | 适用场景 |
|---|---|---|---|---|
| 同家族小模型起草 | Leviathan、Chen | 2–3×；2–2.5× | 一份额外权重，$c\approx0.07$ | 有同家族小模型、词表一致 |
| 小模型跑一段，大模型回滚纠正 | BiLD | 2.12×（T4） | 同上，另加回滚逻辑 | 允许有损的延迟优化 |

## 3.2.3 自投机：让目标模型自己降级

草稿模型难找、难对齐、还占显存，于是让目标模型自己降级。跳层最省：Draft & Verify[^3] 草稿阶段跳过若干中间层、验证用完整模型，免训练、零额外显存，LLaMA-2 上最高 1.99×（论文报告），代价是 $\alpha$ 明显下降。早退把降级写进训练：LayerSkip 用「前层低、后层高」的层 dropout 加所有层共享的早退损失，让中间层自己产出可用分布，CNN/DM 摘要 2.16×、代码 1.82×、TOPv2 2.0×（论文报告）[^4]。多头走另一条路：Medusa[^5] 在最后一层挂多个解码头，一次前向预测未来第 1 到 $k$ 个 token，再用树注意力并行验证；Medusa-1 只训头，约 2.2×，Medusa-2 联合微调，2.3–2.8×（论文报告）。

**表 3-4　自投机**

| 机制 | 代表方法 | 典型加速（论文报告） | 成本 | 适用场景 |
|---|---|---|---|---|
| 草稿跳层，验证用全模型 | Draft & Verify | 1.99× | 零额外显存，免训练 | 不加模型、可接受低 $\alpha$ |
| 训练时注入早退能力 | LayerSkip | 2.16×（摘要）/ 1.82×（代码）/ 2.0×（TOPv2） | 一次微调 | 愿意为 $\alpha$ 付训练成本 |
| 多个解码头预测未来 token | Medusa | 2.2×；联合训练 2.3–2.8× | 头参数 + 树验证 | 单模型部署、一次前向多候选 |
| 循环头起草 | ReDrafter | 2.4× | 一个轻量头 | 摘要类任务、显存紧张 |

省掉第二个模型，代价落在 $\alpha$、成本或验证复杂度之一。

## 3.2.4 特征级：在隐状态上外推

token 空间离散，错一位就全错；倒数第二层的隐状态连续、平滑，在特征上自回归比在 token 上容易。但特征有不确定性，EAGLE 把「已确定的下一个 token」一起喂进去，用 token 锚住特征。这是当前工程默认：EAGLE[^6] 在 LLaMA2-Chat-70B 上 2.7–3.5×，EAGLE-2 用动态树 3.05–4.26×，EAGLE-3 改回直接预测 token 并用训练时测试融合多层特征，最高 6.5×、比 EAGLE-2 再快约 1.4×（均为论文报告）。$c$ 低不靠参数量，靠草稿一侧不串行：一次小前向吐出多个候选，摊到每个候选上远低于小模型跑 $\gamma$ 步。

**表 3-5　特征级**

| 机制 | 代表方法 | 典型加速（论文报告） | 成本 | 适用场景 |
|---|---|---|---|---|
| 在倒数第二层特征上自回归 | EAGLE | 2.7–3.5× | 一个单层草稿头 + 训练 | 通用对话、拿得到目标特征 |
| 特征自回归 + 置信度动态树 | EAGLE-2[^7] | 3.05–4.26× | 同上，另加树调度 | 上下文差异大的混合负载 |
| 直接预测 token + 训练时测试 | EAGLE-3[^8] | 最高 6.5× | 训练要跑目标多层特征 | 数据充足、追求极限加速 |

## 3.2.5 检索与复制：把上下文当草稿

很多任务在「抄」：RAG 抄文档、摘要抄原文、代码编辑抄旧代码、多轮对话重复用户措辞。于是有了最便宜的一类草稿：不训练，直接从上下文或语料取片段。REST[^9] 用上下文后缀在前缀树或语料库里找续写，7B/13B 上 1.62–2.36×（论文报告），免训练、即插即用；LLMA 从参考文本复制片段、一步并行校验，报告超过 2×，且与贪心输出逐字一致；Prompt Lookup Decoding 直接取 prompt 里的 n-gram，零成本，工程实现报告 2.8×。$\alpha$ 完全取决于重复度：开放域闲聊无效，代码、编辑、摘要、文档问答可能超过模型草稿。

**表 3-6　检索与复制**

| 机制 | 代表方法 | 典型加速（论文报告） | 成本 | 适用场景 |
|---|---|---|---|---|
| 后缀匹配前缀树/语料库 | REST | 1.62–2.36× | 一个检索索引，$c\approx0$ | 编辑、RAG、模板化输出 |
| 从参考文本复制片段 | LLMA | >2× | $c\approx0$，需参考文本 | 摘要、检索增强、多轮对话 |
| prompt 内 n-gram 续写 | PLD | 2.8×（工程报告） | 无 | 代码补全、复制型任务 |

## 3.2.6 无草稿：Jacobi 迭代与 n-gram 池

Lookahead[^10] 把「草稿必须来自模型」也去掉：Jacobi 迭代并行生成多条猜测轨迹，同时维护 n-gram 池复用历史续写。MT-bench 上最高 1.8×，代码补全在多卡强扩展下 4×（论文报告）。它证明草稿能来自任何给出候选的机制；代价是每步 FLOPs 更多，算力紧张时不划算，分母也不再是 $1+c\gamma$——并行算的那些位置要按 FLOPs 另记。

**表 3-7　无草稿**

| 机制 | 代表方法 | 典型加速（论文报告） | 成本 | 适用场景 |
|---|---|---|---|---|
| Jacobi 迭代 + n-gram 池 | Lookahead | 1.8×；多卡代码 4× | 每步 FLOPs 增加，无额外权重 | 算力富余、代码与结构化输出 |

## 3.2.7 三条硬约束：$\alpha$ 的上限、$c$ 的下限、tokenizer

五派并排，$\alpha$ 与 $c$ 见下表。

**表 3-8　五个流派的 $\alpha$ 与 $c$**

| 流派 | $\alpha$ 上限 | $c$ 下限 | 主要风险 |
|---|---|---|---|
| 独立小模型 | 中，由家族相似度定 | 参数量比，约 0.07 起 | 词表不一致则完全不可用 |
| 自投机 | 中—高，取决于降级程度 | 近似 0，但可能要训练 | 跳层掉 $\alpha$，多头要训练 |
| 特征级 | 最高 | 远低于参数量比 | 绑定目标结构，迁移难 |
| 检索 | 任务相关，方差大 | $\approx0$ | 开放域几乎无效 |
| 无草稿 | 低—中 | 无草稿成本，但 FLOPs 上升 | 算力受限不划算 |

第一条是 tokenizer：$p$ 与 $q$ 必须同一词表，否则 $\min(p,q)$ 没有意义，原始两篇都以此为前提。第二条是家族相似度：$\alpha$ 由两个模型对同一前缀的续写偏好决定，换家族等于换天花板。第三条是 $c$ 的下限：草稿再小，kernel 启动与 KV 读取的固定开销仍在，$c$ 降不到零。

## 3.2.8 混合：能叠，但收益会被挤占

检索草稿与模型草稿互补：一个在高重复片段上准，一个在开放域稳，2026 年出现了同一步跑两类草稿、按每 token 价格择优的系统（如 Hybrid Spark）。但叠一层就有一次挤占——第一层已经吃掉容易猜的位置，第二层只剩难位置，边际 $\alpha$ 远低于单独使用；还多一份显存与一条调度路径。所以混合方案报出的加速比，通常显著低于两个单独加速比的乘积，3.7 节会用数字再算一遍。

**记住这个**：流派决定 $\alpha$ 的上限与 $c$ 的下限，tokenizer 与家族相似度是改不动的硬约束；混合方案能叠，但每叠一层，第二层的边际收益都比第一层小。

## 参考文献

[^1]: Leviathan et al. *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
[^2]: Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318).
[^3]: Zhang et al. *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding*. 2023. [arXiv:2309.08168](https://arxiv.org/abs/2309.08168).
[^4]: Elhoushi et al. *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. 2024. [arXiv:2404.16710](https://arxiv.org/abs/2404.16710).
[^5]: Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. 2024. [arXiv:2401.10774](https://arxiv.org/abs/2401.10774).
[^6]: Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. 2024. [arXiv:2401.15077](https://arxiv.org/abs/2401.15077).
[^7]: Li et al. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees*. 2024. [arXiv:2406.16858](https://arxiv.org/abs/2406.16858).
[^8]: Li et al. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*. 2025. [arXiv:2503.01840](https://arxiv.org/abs/2503.01840).
[^9]: He et al. *REST: Retrieval-Based Speculative Decoding*. 2023. [arXiv:2311.08252](https://arxiv.org/abs/2311.08252).
[^10]: Fu et al. *Breaking the Sequential Dependency of LLM Inference Using Lookahead Decoding*. 2024. [arXiv:2402.02057](https://arxiv.org/abs/2402.02057).
