import { defineUserConfig } from "vuepress";

import theme from "./theme.js";

export default defineUserConfig({
  // 部署在 GitHub Pages 项目页：https://silverbeats.github.io/llm_infer_book/
  base: "/llm_infer_book/",

  locales: {
    "/": {
      lang: "zh-CN",
      title: "LLM 推理手册",
      description:
        "大模型推理与优化笔记手册：模型量化、Attention 与 KVCache、推理引擎、显存与性能。",
    },
  },

  theme,
});
