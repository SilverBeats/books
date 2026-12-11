---
title: 2.12 总结
author: silverbeats
icon: flag-checkered
---
# 2.12 总结

这一章从"一个数怎么存"讲到"整包权重怎么部署"，中间穿过四条方法路线。现在把散在各节的东西收拢起来：先摆一张总表，再给选型判断，最后交代这一章没讲到的地方、下一章从哪里接。

## 2.12.1 四条方法路线放在一起

|            | GPTQ                   | AWQ                      | SmoothQuant            | GGUF / K-quants        |
| ---------- | ---------------------- | ------------------------ | ---------------------- | ---------------------- |
| 一句话     | 逐个量化，实时补偿误差 | 按激活重要性保护关键通道 | 把激活的难度搬到权重   | 打包成可直接加载的文件 |
| 动的是什么 | 权重，逐个次序更新     | 权重的缩放               | 权重与激活同时反向缩放 | 格式、分块、元数据     |
| 依赖什么   | Hessian、校准集        | 激活统计量               | 激活统计量 + INT8 内核 | 无（纯格式）           |
| 压缩范围   | W4A16 / W3             | W4A16                    | W8A8                   | W2~W6                  |
| 主要代价   | 量化本身耗时（分钟级） | 校准 + 网格搜 α         | 必须具备 INT8 GEMM     | 精度上限由格式决定     |
| 典型场景   | GPU 上的高吞吐推理     | 端侧、显存紧张           | 数据中心 W8A8          | 本地部署、CPU/混合     |

从表的排布能看出一条线索：**前三行解决的是"误差怎么补"，最后一行解决的是"补完的东西怎么装"**。它们不是竞争关系——实践中经常先做平滑、再用 GPTQ，最后打成 GGUF。

## 2.12.2 怎么选

四个问题，按顺序问下来基本就有答案：

1. **只能改权重，还是也能改内核？** 只能改权重 → GPTQ 或 AWQ；能改内核 → 可以上 SmoothQuant 走 W8A8。
2. **显存紧不紧？** 紧到必须 4 bit 以下 → GPTQ / AWQ；8 bit 就能放下 → SmoothQuant 的收益更稳。
3. **部署环境是什么？** 有 CUDA 生态直接用现成 kernel → GPTQ/AWQ；要在 CPU、Mac 或混合设备上跑 → GGUF 几乎是唯一选择。
4. **能接受多少掉点？** 要求几乎无损 → W8A8（SmoothQuant）或 W4 的 group size 取小；能容忍 1~2 个点 → W4A16 的 GPTQ/AWQ 更划算。

## 2.12.3 深入阅读

| 主题       | 文献            | 读完应该搞懂                         |
| ---------- | --------------- | ------------------------------------ |
| 激活离群   | SmoothQuant[^2] | 为什么 8 位激活比 8 位权重难得多     |
| 混合精度   | LLM.int8()[^3]  | 离群维度单独走 FP16 的工程做法       |
| 权重保护   | AWQ[^1]         | 为什么"按激活大小"就能判断权重重要性 |
| 误差补偿   | GPTQ[^4]        | $H^{-1}$ 的推导与 Cholesky 加速    |
| 低比特存储 | QLoRA[^5]       | NF4 为什么够用，以及它不加速推理     |
| 工程格式   | llama.cpp[^6]   | K-quants 的分块设计取舍              |

## 2.12.4 还没覆盖的内容

到这里，权重侧的量化已经讲完：误差从哪来（[2.5](./error-analysis.md)）、怎么补（[2.6](./methods.md)–[2.10](./smoothquant.md)）、怎么装（[2.11](./gguf.md)）都有了答案。但有三件事这一章没有碰：

- **KV Cache 没有压**。权重只在每步读一次，KV Cache 却随序列长度线性增长；长上下文下，它比权重更占显存、更占带宽。
- **注意力计算仍是浮点**。量化的收益止步于 GEMM，注意力里的 $QK^\top$ 和 $P V$ 还是 FP16。
- **结构本身可以改**。GQA、MLA 这些做法不改数值精度，而是从根上减少要存的字节数——它们和量化是两条正交的路。

这三件事构成[下一章](../ch03-kvcache/overview.md)：先看 KV Cache 有多大、为什么它会长成瓶颈，再看怎么压它、怎么让注意力也跑在低精度上。

## 参考文献

[^1]: Lin et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978).
    
[^2]: Xiao et al. *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. ICML 2023. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438).
    
[^3]: Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339).
    
[^4]: Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323).
    
[^5]: Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs*. 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).
    
[^6]: *llama.cpp*. [Link](https://github.com/ggerganov/llama.cpp).
