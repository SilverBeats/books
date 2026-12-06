---
title: 5.9 评估基准
icon: clipboard-check
order: 9
---

# 5.9 评估基准

## 5.9.1 一个基准由什么构成

看一个评测集，先看四件事，缺一件就没法用：

| 维度 | 要看什么 |
| --- | --- |
| 规模 | 多少题；太小则方差大，±5 分可能只是运气 |
| 难度 | 天花板在哪；顶配模型 95 分的集合，分不出优劣 |
| 防污染 | 是否公开、是否在训练数据里；越新越难被污染 |
| 判分方式 | 精确匹配 / 规则 / 模型判分；后者自身有方差 |

后两点最容易被忽略：**一个被训练数据污染过的基准，分数只反映记忆能力；一个用模型判分的基准，两次评测可能差 3 分。**

## 5.9.2 知识类

| 名称 | 规模 | 特点 | 下载 |
| --- | --- | --- | --- |
| MMLU | 约 1.4 万测试题，57 学科 | 四选一，覆盖 STEM/人文/社科，事实性知识为主 | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) |
| C-Eval | 13,948 题，52 学科 | 中文版 MMLU，含初中到专业级四档难度 | [cevalbenchmark.com](https://cevalbenchmark.com/) |
| GPQA | 448 题（Diamond 子集 198） | 研究生级物理/化学/生物，专家出题、非专家易错 | [idavidrein/gpqa](https://github.com/idavidrein/gpqa) |

样例（MMLU 风格，简化示意）：

> 以下哪种情形最可能导致梯度消失？
> A. 使用 ReLU 激活　B. 使用 Sigmoid 激活　C. 使用残差连接　D. 使用批量归一化

## 5.9.3 数学与推理类

| 名称 | 规模 | 特点 | 下载 |
| --- | --- | --- | --- |
| GSM8K | 8,500 题（7,500 训练 / 1,000 测试） | 小学应用题，答案唯一，考多步算术 | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) |
| MATH-500 | 500 题 | 从 MATH 抽出的高难子集，答案需化简 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) |
| AIME | 每年 30 题 | 竞赛级，答案是非负整数，几乎无冗余步骤 | [AI-MO/aimo-validation-aime](https://huggingface.co/datasets/AI-MO/aimo-validation-aime) |

样例（AIME 风格，简化示意）：

> 正整数 $n$ 满足 $n^2$ 的末两位是 44，求最小的 $n$。（答案为整数）

AIME 的价值在"答案短、判分确定、难度高"：它几乎不可能靠猜，也不会因为判分规则产生分歧。代价是题量小（一年 30 题），单次评测的方差很大，通常要跑多套或多次采样。

## 5.9.4 代码类

| 名称 | 规模 | 特点 | 下载 |
| --- | --- | --- | --- |
| HumanEval | 164 题 | 函数补全，用单元测试判分 | [openai/human-eval](https://github.com/openai/human-eval) |
| MBPP | 974 题 | 入门级 Python 任务，描述更口语 | [google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp) |
| LiveCodeBench | 随时间滚动 | 只收新题，天然抗污染；分难度与场景 | [livecodebench.github.io](https://livecodebench.github.io/) |

样例（HumanEval 风格，简化示意）：

```python
def count_vowels(s: str) -> int:
    """返回字符串中元音字母的个数。"""
```

判分是"跑测试用例"，所以对输出格式极敏感：多一句解释、少一个缩进就判错。这也是为什么代码评测通常要配一个提取器，把代码块从自然语言里剥出来。

## 5.9.5 长上下文类

| 名称 | 规模 | 特点 | 下载 |
| --- | --- | --- | --- |
| RULER | 合成，4K–128K 多档 | 检索、多针、聚合、追踪四类任务，可自己生成 | [NVIDIA/RULER](https://github.com/NVIDIA/RULER) |
| LongBench v2 | 503 题，8K–200 万词 | 真实长文档，六类任务，含"深层推理" | [THUDM/LongBench](https://github.com/THUDM/LongBench) |

RULER 的关键设计是"长度可配"：同一套任务在 4K、8K、32K、128K 各跑一遍，画出"准确率随长度衰减"的曲线。**长上下文能力不是一个是非题，而是一条曲线**——很多模型在 8K 内接近满分，到 32K 掉到 60%，这个拐点比单一分数有用得多。

## 5.9.6 多模态与工具调用

| 名称 | 规模 | 特点 | 下载 |
| --- | --- | --- | --- |
| MMMU | 约 1.15 万题，30 学科 | 大学级多模态理解，图 + 文 + 表混合 | [mmmu-benchmark.github.io](https://mmmu-benchmark.github.io/) |
| BFCL | 数千条函数调用样本 | 考"该调哪个函数、参数对不对"，多轮多语言 | [gorilla.cs.berkeley.edu](https://gorilla.cs.berkeley.edu/leaderboard.html) |

## 5.9.7 自建评测集

公开基准有两个绕不过去的问题：**被污染**与**不贴业务**。所以严肃的团队都会自建一套，通常包含三类：

1. **代码生成**：从自家仓库的真实提交里抽任务（给注释与签名，要求补实现），用仓库里的测试判分；
2. **问答**：从客服/文档里抽问题，答案由人工标注，判分用规则 + 人工抽检；
3. **复杂推理**：多步、需要调用工具、答案可验证（数值、日期、ID）。

自建集的规模不必大（几百条即可），但要求**答案可机器判定**、**题目不泄露到训练语料**、**有难度分层**。

## 5.9.8 怎么选一组

三个层次，按需要组合：

| 层次 | 用途 | 推荐 |
| --- | --- | --- |
| 广覆盖 | 确认没有整体退化 | MMLU + C-Eval + GSM8K |
| 深度 | 看出高低差别 | GPQA + AIME + LiveCodeBench |
| 长度 | 确认长上下文没崩 | RULER（多档）+ LongBench v2 |

评测时的四个坑：

- **few-shot 数不一致**：5-shot 与 0-shot 的分数不可比，报数必须写明；
- **采样温度**：温度 0 与 0.7 的方差差一个量级，推理类基准建议 temperature=0 多次取平均；
- **答案提取失败**：模型答对了但格式不对，被判错——这是分数波动的主要来源之一；
- **数据污染**：新基准 > 旧基准；闭源模型分数 > 开源模型分数时，先怀疑污染。

## 小结

基准分五类：知识（MMLU/C-Eval/GPQA）、数学推理（GSM8K/MATH-500/AIME）、代码（HumanEval/MBPP/LiveCodeBench）、长上下文（RULER/LongBench v2）、多模态与工具（MMMU/BFCL）。选基准要覆盖"广度、深度、长度"三层，报数必须写清 few-shot、温度、判分方式。公开基准有污染风险，严肃评测应配一套自建的、答案可判定的业务集。
