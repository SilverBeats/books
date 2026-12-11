export const speculative_decoding_sidebar = [
  {
    text: "Chapter1 背景概述",
    icon: "book",
    collapsible: true,
    expanded: false,
    prefix: "ch01-background",
    children: [
      { text: "1.1 本章导读", link: "overview" },
      { text: "1.2 从 Transformer 讲起", link: "transformer" },
      { text: "1.3 解码为什么慢", link: "latency" },
      { text: "1.4 其他加速路线", link: "alternatives" },
      { text: "1.5 投机解码是什么", link: "what-is-sd" },
      { text: "1.6 五个维度、五个流派", link: "taxonomy" },
      { text: "1.7 四年简史", link: "history" },
      { text: "1.8 小结", link: "summary" }
    ]
  },
  {
    text: "Chapter2 数学背景",
    icon: "list",
    collapsible: true,
    expanded: false,
    prefix: "ch02-math",
    children: [
      { text: "2.1 本章导读", link: "overview" },
      { text: "2.2 生成的概率语言", link: "sampling" },
      { text: "2.3 两个分布有多远", link: "divergence" },
      { text: "2.4 拒绝采样修正", link: "rejection" },
      { text: "2.5 期望接受长度与加速比", link: "length" },
      { text: "2.6 树与并行验证", link: "tree" },
      { text: "2.7 k 候选与最优传输", link: "transport" },
      { text: "2.8 自适应停止与无损边界", link: "adaptive" },
      { text: "2.9 小结", link: "summary" }
    ]
  },
  {
    text: "Chapter3 设计维度",
    icon: "grid",
    collapsible: true,
    expanded: false,
    prefix: "ch03-dimensions",
    children: [
      { text: "3.1 概述", link: "overview" },
      { text: "3.2 草稿从哪来（D1）", link: "draft-source" },
      { text: "3.3 候选形状：为什么是树（D2）", link: "candidate-shape" },
      { text: "3.4 验证不只是拒绝采样（D3）", link: "verification" },
      { text: "3.5 把草稿器训好（D4）", link: "training" },
      { text: "3.6 什么时候停、怎么调度（D5）", link: "scheduling" },
      { text: "3.7 小结", link: "summary" }
    ]
  },
  {
    text: "Chapter4 代表性方法详解",
    icon: "bolt",
    collapsible: true,
    expanded: false,
    prefix: "ch04-methods",
    children: [
      { text: "4.1 概述：怎么写这一章的读法", link: "overview" },
      { text: "4.2 Leviathan 2022：范式的起点", link: "leviathan" },
      { text: "4.3 SpecInfer：树与系统", link: "specinfer" },
      { text: "4.4 Medusa：多头与典型接受", link: "medusa" },
      { text: "4.5 EAGLE 家族：从特征到动态树", link: "eagle" },
      { text: "4.6 REST：从语料里检索草稿", link: "rest" },
      { text: "4.7 Lookahead：不要草稿模型", link: "lookahead" },
      { text: "4.8 SpecTr：把验证做成最优传输", link: "spectr" },
      { text: "4.9 SpecDec++：什么时候停", link: "specdec-pp" },
      { text: "4.10 MagicDec：长上下文与大 batch", link: "magicdec" },
      { text: "4.11 前沿速览：2025–2026", link: "frontier" },
      { text: "4.12 小结", link: "summary" }
    ]
  },
  {
    text: "Chapter5 数据集与评估",
    icon: "table",
    collapsible: true,
    expanded: false,
    prefix: "ch05-evaluation",
    children: [
      { text: "5.1 概述：评估到底评什么", link: "overview" },
      { text: "5.2 任务与数据集", link: "datasets" },
      { text: "5.3 指标", link: "metrics" },
      { text: "5.4 实验设计规范", link: "protocol" },
      { text: "5.5 五个常见陷阱", link: "pitfalls" },
      { text: "5.6 小结", link: "summary" }
    ]
  }
]
