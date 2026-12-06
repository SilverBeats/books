import { defineUserConfig } from "vuepress";

import theme from "./theme.js";

export default defineUserConfig({
  // 部署在 GitHub Pages 项目页：https://silverbeats.github.io/llm_infer_book/
  base: "/llm_infer_book/",

  locales: {
    "/": {
      lang: "zh-CN",
      title: "个人笔记",
      description:
        "个人笔记集：学习笔记、读书笔记与技术手记。收录大模型推理与优化、模型量化、KV Cache、推理系统与性能评测等内容，持续扩充。",
    },
  },

  theme,
});
