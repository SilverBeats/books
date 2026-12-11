---
home: true
icon: book
title: 首页
heroImage: /assets/image/logo.svg
bgImage: /assets/image/bg.svg
bgImageDark: /assets/image/bg-dark.svg
bgImageStyle:
  background-attachment: fixed
heroText: 个人笔记
tagline: 把散在各处的笔记收成一个能读下去的地方
actions:
  - text: 开始阅读
    icon: book
    link: /infer_accelerate/
    type: primary

footer: MIT 协议 · 内容持续更新中
copyright: false
---
## 这是什么

这里是我的笔记集合：学习笔记、读书笔记、技术手记、还有暂时没想好归到哪一类的零散记录，都往这里放。

它不是一本写完了的书，而是一个持续生长的仓库。每个部分独立成册、独立成章，各自有开头有结尾，也可以随时加新的一册。目前整理得最完整的是《LLM 推理加速》，其余部分会陆续以同样的方式补齐。

## 现在有什么

- **[LLM 推理加速](/infer_accelerate/)**：从 roofline 出发，讲清楚推理为什么慢、量化与 KV Cache 各自省了什么、系统层（批处理、分页、调度、vLLM、并行）又能挤出多少。五章，每章自成一个问题。
- **[投机解码](/speculative_decoding/)**：从自回归解码为什么慢开始，一步步引出投机解码，并介绍投机解码的前提、性质，以及研究的路线。

内容会持续修订——发现有错的地方会直接改，并在修订记录里留痕。
