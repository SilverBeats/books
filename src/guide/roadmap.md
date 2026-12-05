---
title: 学习路线
icon: route
order: 1
---

# 学习路线

## 已完成

### 第 1 章 · 模型量化

| 阶段 | 页面 | 目标 |
| --- | --- | --- |
| 基础 | [概述](../quantization/overview.md) | 建立"成本 vs 精度"的动机 |
| 基础 | [量化精度](../quantization/precision.md) | 记住 FP32 的符号/阶码/尾数布局与偏置 |
| 基础 | [量化流程](../quantization/workflow.md) | 手算一遍对称 / 非对称量化的 scale 与 zero_point |
| 进阶 | [NF4](../quantization/nf4.md) | 理解非均匀码本、分块归一化与反量化 |
| 进阶 | [量化方法](../quantization/methods.md) | 记住 QAT / PTQ 的分野与方法选型 |
| 深入 | [GPTQ](../quantization/gptq.md) | 理解"逐个量化 + 误差补偿"的工程加速 |
| 深入 | [GPTQ 的数学背景](../quantization/gptq-evolution.md) | 吃透 OBD → OBS → OBC → OBQ 的推导链条 |
| 拓展 | [AWQ](../quantization/awq.md) | 激活感知的显著权重保护 |
| 拓展 | [SmoothQuant](../quantization/smoothquant.md) | 激活离群值向权重的迁移 |
| 拓展 | [GGUF](../quantization/gguf.md) | llama.cpp 的 K-quants 格式 |

## 规划中

以下章节为后续规划，页面尚未建立：

| 章节 | 主题 | 备注 |
| --- | --- | --- |
| 第 2 章 | Attention 与 KVCache | KVCache 显存占用、量化、PagedAttention、GQA/MQA |
| 第 3 章 | 推理引擎 | vLLM 架构、调度、连续批处理、张量并行 |
| 第 4 章 | 显存与性能 | 训练/推理显存计算、roofline、瓶颈定位 |
| 第 5 章 | 面试题精选 | Transformer 长文本瓶颈、显存计算等 |

::: tip 建议
做笔记时按"**问题 → 方案 → 取舍**"三段式组织，量化这章是最好的范式：先说清"要解决什么问题"，再给"怎么做"，最后给"什么时候不该用"。
:::
