---
title: 量化方法
icon: layer-group
order: 5
---

# 量化方法

## 4.1 量化感知训练（QAT）

QAT（Quantization-Aware Training），又名在线量化（On Quantization）。

需要利用**额外的训练数据**，在量化的同时结合反向传播对权重进行调整，意在确保量化模型的精度不掉点。

## 4.2 后训练量化（PTQ）

PTQ（Post-Training Quantization，训练后量化），核心在于模型训练完成后，使用**少量校准数据（或者不用）**，对模型量化过程进行校准，无需重新训练或者微调模型。

其中又分为两类：

#### 训练后动态量化（Post-Dynamic Quantization）

不使用校准数据集，直接对每一层 Layer 通过量化公式进行转换。比如 PyTorch 的 `quantize_dynamic` / `LLM.int8()`（权重量化离线做，激活的 scale 在运行时按 batch 现算）。

::: warning 注意
QLoRA **不属于**这一类：它只量权重（NF4 + 双重量化 + 分块），根本不碰激活，是"数据无关的静态权重量化"。
:::

#### 训练后校正量化（Post Calibration Quantization）

需要输入**有代表性的数据集**，根据模型每一层 Layer 的输入输出调整量化权重。比如 GPTQ。

## 方法对比

| 技术名 | 概述 | 适用场景 | 不足 |
| --- | --- | --- | --- |
| **GPTQ** | GPTQ 是较早的让 LLM 在消费级显卡上跑起来的 PTQ 方法，几乎是当时唯一的选择，利用 OBS 思想，量化权重，产生的误差通过调整其他权重进行补偿 | 几乎是 2022 年左右唯一的选择，适合追求极致压缩，对精度损失有一定容忍性的场景 | 1. 只考虑权重的量化。它虽然用校准数据集的前向激活统计来补偿权重量化误差，但**没有显式处理激活中的离群通道**。校准集中的离群 $x$ 会影响 Hessian 估计和误差补偿<br>2. 依赖校准集，可能过拟合 |
| **SmoothQuant** | 既然权重本身没有离群值、分布良好，那就通过一个数学上等价的缩放变换，把激活中的离群"难度"的一部分迁移到权重上。具体来说，它把激活值除以一个缩放因子 $s$（使激活变得平滑好量化），同时把权重乘以 $s$（让权重"吃掉"这些动态范围）。这样一来，权重和激活值都变得适合量化 | W8A8 在支持 INT8 Tensor Core 的 N 卡上，相比 FP16 可以带来端到端约 1.5 倍的加速（INT8 Tensor Core 的算力上限是 FP16 的 2～4 倍，但受访存限制，实际拿不到这个上限）。适合追求极致推理吞吐、高并发批处理的数据中心 GPU 服务场景 | 止步于 INT8<br>依赖硬件是否支持 INT8 |
| **AWQ** | 识别显著权重 + 等价缩放（类似 SmoothQuant）<br>在不改变数学结果的前提下，提升显著权重在量化时的有效分辨率，从而保护它们免受量化误差的过度影响 | vLLM、SGLang 上推理的首选，精度普遍优于 GPTQ，而且推理更快 | 依旧是 W4A16，无法获得 INT8 Tensor Core 的计算加速，收益主要在于省显存 |
| **GGUF** | 分组量化 + 双重量化 + 混合精度 | 个人本地推理、CPU/边缘设备、以及苹果 Mac 生态的绝对王者 | 缺乏 PagedAttention、连续批处理等为大规模服务设计的优化，在多用户并发、复杂调度和监控方面，与 vLLM 等专用服务框架存在生态差距 |

## 选型速查

| 你的场景 | 推荐 |
| --- | --- |
| 消费级显卡跑 7B/13B | [GPTQ](./gptq.md)（生态最成熟，llama.cpp / auto-round 生态齐全） |
| vLLM / SGLang 线上服务 | [AWQ](./awq.md)（W4A16，Marlin 内核，吞吐与精度平衡最好） |
| 追求 INT8 端到端加速 | [SmoothQuant](./smoothquant.md)（W8A8，需硬件支持 INT8 Tensor Core） |
| 本地 CPU / Mac / 边缘设备 | [GGUF](./gguf.md) |
| 微调场景 | [NF4](./nf4.md)（QLoRA 基础，显存友好） |
| 有充足算力、追求不掉点 | [QAT](#_4-1-量化感知训练-qat) |

## 深入阅读

- [GPTQ](./gptq.md) —— 以及它的推导链条 [OBD → OBS → OBC & OBQ](./gptq-evolution.md)
- [AWQ](./awq.md)
- [SmoothQuant](./smoothquant.md)
- [GGUF](./gguf.md)
