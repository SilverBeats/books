---
title: 2.8 GPTQ
author: silverbeats
icon: brain
---
# 2.8 GPTQ

## 2.8.1 一句话概括

简单来说，GPTQ[^1] 对某个 block 内的所有参数**逐个量化**，每个参数量化后，需要适当调整这个 block 内**其他未量化的参数**，以弥补量化造成的精度损失。

思想起源于 Yann LeCun 在 1989 年提出的 **OBD** 算法（NIPS 1989，论文集 1990 年出版，故有 1990 的说法），随后 **OBS**、**OBQ** 等方法不断改进，**GPTQ 是 OBQ 方法的加速版**。

所以，如果要理解 GPTQ，需要先补充 OBD → OBS → OBC & OBQ 的演进过程。

::: tip 前置阅读
[GPTQ 的数学背景](./gptq-evolution.md) —— 泰勒展开、OBD、OBS、OBC & OBQ 的完整推导。
:::

## 2.8.2 GPTQ 的工程加速

GPTQ 继承 "OBC & OBQ" 的思想——**逐权重量化 + Hessian 补偿**——并进行工程加速：**近似 Hessian、Cholesky 分解、批处理更新 Hessian 逆**，把大模型量化从"不可行"变成"几十分钟可行"。

### 变化一：贪心选择 → 固定顺序

GPTQ 作者提出一个经验发现：对于大规模、参数众多的层，即便不使用贪心策略，只要采用**任意固定顺序**来量化每一列的权重，最终误差几乎与贪心顺序一致。

能这么做的原因如下：

1. **大模型冗余性高。** 单个权重引入的误差影响微小，统一顺序导致的次最优选择不会积累为显著性能损失。
2. **量化误差可补偿。** 每次量化都会补偿其他权重，抑制了误差的累计、传播。
3. **计算加速。** OBC / OBQ 每列并发处理，实际上无法使用矩阵计算加速，因为每列的量化顺序不同，导致每列的 $H^{-1}$ 变化不同，从而不得已每列都要维护一个 $H^{-1}$ 副本。但现在每列的量化顺序一致后，就可以利用矩阵计算加速库，每列都可以**共享同一个 $H^{-1}$**。除此之外，$H^{-1}$ 只需在初始化时计算一次，全程不需要更新；剩余变量的有效 Hessian 逆直接由完整 $H^{-1}$ 的右下块给出（Schur 补）。

```Plain
1. 计算 Hessian H=X^TX，O(kn^2)
2. 计算 Hessian 逆，O(n^3)

# 一行行量化，每行 m 个权重
3. Loop i ∈ 1 ... n:
    3.1 量化当前行，O(m)
    3.3 补偿剩余行，O(nm)

总复杂度：O(kn^2 + n^3 + nm + n^2m)
```

### 变化二：Lazy Batch-Updates

延迟一部分参数的更新，能够缓解带宽压力。

- **原本**：量化第 1 行，更新第 2～n 行；量化第 2 行，更新第 3～n 行；量化第 3 行，更新第 4～n 行……可以看到第 $i$ 行在量化前被反复更新了 $i-1$ 次。
- **改进**：量化 1～$(i-1)$ 行时，记下更新量；等到量化第 $i$ 行时，再一次性更新参数，减少 IO 次数。

### 变化三：Cholesky 分解

分解 Hessian 逆，在增强稳定性的同时，不再需要对 Hessian 矩阵做更新计算，进一步减少计算量。

## 2.8.3 校准集怎么选？

### 筛选标准：优先考虑激活空间中的覆盖度与多样性

**代表性：** 校准数据应从与模型预期使用场景分布相近的数据源中选取。常见来源包括：

- 原始训练数据的子集（最能反映模型学到的表征分布）
- 验证集子集（已知代表目标任务分布）
- 特定任务数据（如代码生成任务选用代码数据集、对话任务选用对话语料）。

重要的是校准数据不需要与训练数据完全一致，只需能代表模型实际会处理的典型输入即可[^2]。

**多样性：** 高多样性数据能够覆盖更广泛的激活模式，尤其是稀有和极端的激活值，放置量化时被“截断”而造成精度损失。策略包括：

- 多语言/混合领域：对于通用模型，混合多语言、代码、数学等数据的校准集，通常能取得最稳健的平均性能。[^3]
- 基于聚类：通过前向传播提取未压缩模型在各候选样本上的层级激活模式，利用随机投影降维后进行k-means聚类，从每个簇中选择最接近质心的样本，最大化激活空间的覆盖度，比随机采会更有效[^2]。

**格式与分词匹配：** 校准数据的序列长度和格式应尽量与推理时的输入匹配（如对话模型用对话格式，RAG用带上下文的查询）。必须使用与模型预训练时完全相同的 Tokenizer，分词不匹配是常见的精度损失来源[^2]。

### 数据规模：需要多少样本

**数据的“质”远比“量”关键**

| 规模    | 适用场景                                                         |
| ------- | ---------------------------------------------------------------- |
| 32-64   | 适合快速实验调试                                                 |
| 128-256 | 提供良好的速度与质量平衡（也是AutoGPTQ等工具的默认值）           |
| 256-512 | 可获得更好的统计特性但量化时间更长，适合对精度有更高要求的场景。 |
| >1024   | 收益递减明显                                                     |

研究表明[^4]，在某些情况下，仅 8-32 个精心挑选的、长度足够的序列（如2048 tokens） 就足以让模型压缩算法产生稳健的结果。这再次印证了

## 2.8.4 代码实操

::: details 安装 packages

```shell
# 不推荐: 2025-4-11 停止更新
# https://github.com/AutoGPTQ/AutoGPTQ
pip install auto-gptq

# 推荐
# https://github.com/ModelCloud/GPTQModel
pip install gptq
```

:::

::: details GPTQModel使用示例

```python
import os
from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig
from transformers import AutoTokenizer
model_dir = "/mnt/i/pretrained_models/Qwen3/0.6B"
quantized_dir = "/mnt/i/pretrained_models/Qwen3/0.6B/gptq"
os.makedirs(quantized_dir, exist_ok=True)
quantize_config = QuantizeConfig(bits=4, group_size=128)
tokenizer = AutoTokenizer.from_pretrained(model_dir)
\# 校准数据相关的配置
calibration_config = CalibrationConfig(
    dataset=[
        "AutoGPTQ is a quantization library for large language models.",
        "GPTQ quantizes weight matrices row by row to minimize error.",
    ]
)
model = GPTQModel.load(
    model_id_or_path=model_dir,
    quantize_config=quantize_config,
    tokenizer=tokenizer,
    trust_remote_code=True,
)
model.quantize(calibration_config)
model.save(quantized_dir)
tokenizer.save_pretrained(quantized_dir)
print(f"Save to {quantized_dir}")
```

:::

通常 `group size = 128` 就行

| bits | group size | 原大小 | 量化后大小 | 缩小倍数 |
| ---- | ---------- | ------ | ---------- | -------- |
| 4    | 128        | 1.39GB | 516MB      | × 2.76  |
| 4    | 512        | 1.39GB | 510MB      | × 2.79  |
| 4    | 2048       | 1.39GB | 509MB      | × 2.80  |

## 2.8.5 与 OBQ 的差别

| 维度       | OBC / OBQ          | GPTQ                              |
| ---------- | ------------------ | --------------------------------- |
| 量化顺序   | 每列贪心选择       | 全局固定顺序                      |
| Hessian 逆 | 每列一份、持续更新 | 全局一份、Cholesky 分解后只算一次 |
| 并行性     | 列间无法用矩阵加速 | 可用矩阵加速库                    |
| 适用规模   | 小模型 / 理论分析  | 大模型工程落地                    |

## 小结

GPTQ 的三项工程改造，本质上都是「用一点点最优性换巨大的速度」：固定量化顺序换来矩阵加速，惰性更新换来更少的 IO，Cholesky 换来稳定的 $H^{-1}$。它把 OBQ 从「理论正确」变成「工程可用」，但也继承了同一个盲点——它只盯着权重自身的舍入误差，对激活里的离群通道视而不见。

## 参考文献

[^1]: Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323).
    
[^2]: *大模型量化*. [Link](https://cloud.tencent.cn/developer/techpedia/2672).
    
[^3]: Chimoto et al. *Calibrating Beyond English: Language Diversity for Better Quantized Multilingual LLM*. EACL 2026. [arXiv:2601.18306](https://arxiv.org/abs/2601.18306).
    
[^4]: Nobari et al. *Activation-Informed Merging of Large Language Models*. 2025. [arXiv:2502.02421](https://arxiv.org/abs/2502.02421).
