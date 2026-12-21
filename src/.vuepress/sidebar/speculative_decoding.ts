export const speculative_decoding_sidebar = [
  {
    text: "Chapter1 背景概述",
    icon: "book",
    collapsible: true,
    expanded: false,
    link: "ch01-background"
  },
  {
    text: "Chapter2 范式的开始",
    icon: "book",
    collapsible: true,
    expanded: false,
    link: "ch02-foundation"
  },
  {
    text: "Chapter3 方法介绍",
    icon: "book",
    collapsible: true,
    expanded: true,
    prefix: "ch03-draft-model",
    children: [
      { text: "3.1 章节导言", link: "intro" },
      { text: "3.2 PLD", link: "prompt-lookup-decoding" },
      { text: "3.3 REST", link: "rest" },
      { text: "3.4 Jacobi Decoding", link: "jacobi-decoding" },
      { text: "3.5 Lookahead", link: "lookahead" },
      { text: "3.6 Draft & Verify", link: "draft-verify" },
      { text: "3.7 LayerSkip", link: "layerskip" },
      { text: "3.8 Medusa", link: "medusa" },
      { text: "3.9 EAGLE-1", link: "eagle-1" },
      { text: "3.10 EAGLE-2", link: "eagle-2" },
      { text: "3.11 MTP", link: "mtp" },
      { text: "3.12 EAGLE-3", link: "eagle-3" },
      { text: "3.13 DFlash", link: "dflash" },
      { text: "3.14 DSpark", link: "dspark" },
      { text: "3.15 DFly-1", link: "dfly-1" },
      { text: "3.16 DFlash-2", link: "dflash-2" },
      { text: "3.17 DFly-2", link: "dfly-2" }
    ]
  },
  {
    text: "Chapter4 数据集与评估",
    icon: "book",
    collapsible: true,
    expanded: true,
    prefix: "ch04-evaluation",
    children: [
      { text: "4.1 章节导言", link: "intro" },
      { text: "4.2 任务与数据集", link: "datasets" },
      { text: "4.3 指标", link: "metrics" },
      { text: "4.4 实验设计规范", link: "protocol" },
      { text: "4.5 注意事项", link: "pitfalls" },
    ]
  }
]
