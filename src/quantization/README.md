---
title: 模型量化
icon: compress
order: 0
---

# 第 1 章 · 模型量化

> 量化：用更少的比特表示权重、激活值与输入，在压缩体积、降低访存压力的同时，把精度损失控制在可接受范围内。

## 本章导读

| 小节 | 内容 | 一句话 |
| --- | --- | --- |
| [概述](./overview.md) | 为什么需要量化 | 成本与精度的权衡 |
| [量化精度](./precision.md) | 浮点数格式与常见精度 | 位宽决定了动态范围与精度 |
| [NF4](./nf4.md) | 4-bit NormalFloat | 为正态分布设计的非均匀码本 |
| [量化流程](./workflow.md) | 对称量化 / 非对称量化 | scale 与 zero_point 的计算 |
| [量化方法](./methods.md) | QAT / PTQ 方法全景 | 方法选型对照表 |
| [GPTQ](./gptq.md) | 基于二阶信息的逐列量化 | OBD → OBS → OBC → OBQ → GPTQ |
| [GPTQ 的数学背景](./gptq-evolution.md) | 泰勒展开 / OBD / OBS / OBC & OBQ | 误差补偿的推导链条 |
| [AWQ](./awq.md) | 激活感知的权重量化 | 用等效缩放保护显著权重 |
| [SmoothQuant](./smoothquant.md) | 激活离群值迁移 | 把量化难度从激活转移到权重 |
| [GGUF](./gguf.md) | llama.cpp 的量化格式 | 分组量化 + 双重量化 + 混合精度 |

## 阅读顺序建议

1. 先读 [概述](./overview.md) 与 [量化精度](./precision.md)，建立"位宽 ↔ 范围/精度"的直觉；
2. 再读 [量化流程](./workflow.md)，掌握 `scale` / `zero_point` 的手工计算；
3. [NF4](./nf4.md) 是 QLoRA 的基础，值得单独精读；
4. [量化方法](./methods.md) 给出方法全景与选型结论；
5. 最后按需深入 [GPTQ](./gptq.md) 及其 [数学背景](./gptq-evolution.md)，这是本章最硬的部分。

## 术语约定

- **W4A16 / W8A8**：`W` 代表权重位宽，`A` 代表激活位宽；
- **scale（缩放因子）**：把浮点区间映射到目标整数区间的比例系数；
- **zero_point（零点/偏移量）**：非对称量化中保证"浮点 0 精确映射到整数 0"的偏移量；
- **离群值（outlier）**：分布中远离主体、数值显著偏大的激活通道；
- **校准集（calibration set）**：PTQ 中用于统计激活分布、估计 Hessian 的少量代表性样本。
