---
home: true
icon: book
title: LLM 推理手册
heroImage: /assets/image/logo.svg
bgImage: /assets/image/bg.svg
bgImageDark: /assets/image/bg-dark.svg
bgImageStyle:
  background-attachment: fixed
heroText: LLM 推理手册
tagline: 大模型推理与优化笔记 —— 量化 / Attention 与 KVCache / 推理引擎 / 性能
actions:
  - text: 开始阅读
    icon: book
    link: /quantization/
    type: primary

  - text: 学习路线
    icon: route
    link: /guide/roadmap.html

  - text: 关于
    icon: circle-user
    link: /about.html

features:
  - header: 模型量化
    description: 已完成 —— 从浮点格式到 GPTQ / AWQ / SmoothQuant / GGUF 的完整推导链
    image: /assets/image/logo.svg
    bgImage: /assets/image/bg.svg
    bgImageDark: /assets/image/bg-dark.svg
    highlights:
      - title: 量化精度
        icon: table-cells
        details: FP32 的符号位 / 阶码 / 尾数布局，FP16 / BF16 / FP8 / FP4 / INT8 的范围与精度对比
        link: /quantization/precision.html

      - title: 量化流程
        icon: arrows-split-up-and-left
        details: 对称量化与非对称量化中 scale 与 zero_point 的手工计算
        link: /quantization/workflow.html

      - title: NF4
        icon: table-cells
        details: 为正态分布设计的非均匀码本，分块归一化与反量化
        link: /quantization/nf4.html

      - title: GPTQ
        icon: brain
        details: OBD → OBS → OBC & OBQ → GPTQ 的完整数学推导与工程加速
        link: /quantization/gptq.html

      - title: AWQ 与 SmoothQuant
        icon: magnifying-glass
        details: 激活感知的显著权重保护，与激活离群值向权重的迁移
        link: /quantization/methods.html

      - title: GGUF
        icon: file-zipper
        details: llama.cpp 的 K-quants：分组量化、双重量化与混合精度
        link: /quantization/gguf.html

  - header: Attention 与 KVCache
    description: 规划中 —— KVCache 显存占用、量化、PagedAttention 与 GQA / MQA
    image: /assets/image/logo.svg
    bgImage: /assets/image/bg.svg
    bgImageDark: /assets/image/bg-dark.svg
    highlights:
      - title: KVCache 显存计算
        icon: calculator
        details: 规划中

      - title: KVCache 量化
        icon: compress
        details: 规划中

      - title: PagedAttention
        icon: table-cells
        details: 规划中

  - header: 推理引擎与性能
    description: 规划中 —— vLLM 架构、连续批处理、显存与瓶颈定位
    image: /assets/image/logo.svg
    bgImage: /assets/image/bg.svg
    bgImageDark: /assets/image/bg-dark.svg
    highlights:
      - title: vLLM 架构
        icon: server
        details: 规划中

      - title: 连续批处理与调度
        icon: clock
        details: 规划中

      - title: 显存与性能分析
        icon: chart-line
        details: 规划中

footer: MIT 协议 · 内容持续更新中
copyright: false
---

## 关于这本手册

这是一本关于 **大模型推理与优化** 的个人笔记，记录我在工程实践与论文阅读中的梳理。

当前完成 **第 1 章 · 模型量化**，后续章节按 [学习路线](./guide/roadmap.md) 推进。

- 所有结论尽量给出出处（论文链接、官方文档、源码仓库）；
- 无法确认的地方显式标注「存疑」；
- 站内搜索、KaTeX 公式、代码高亮已启用。
