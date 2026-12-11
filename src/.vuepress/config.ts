import { viteBundler } from "@vuepress/bundler-vite";
import { defineUserConfig } from "vuepress";

import theme from "./theme.js";

export default defineUserConfig({
  // 部署在 GitHub Pages 项目页：https://silverbeats.github.io/books/
  base: "/books/",

  locales: {
    "/": {
      lang: "zh-CN",
      title: "个人笔记",
      description:
        "个人笔记集：学习笔记、读书笔记与技术手记。收录大模型推理与优化、模型量化、KV Cache、推理系统与性能评测等内容，持续扩充。",
    },
  },

  theme,

  // mermaid 依赖 dayjs（UMD/CJS），开发模式下必须让 Vite 预打包 mermaid，
  // 否则浏览器直接加载未打包的 dayjs 会报
  // "The requested module ... does not provide an export named 'default'"，
  // 导致 mermaid 图表在 dev 模式下渲染不出来。
  // 生产构建由打包器处理 CJS interop，不受此影响。
  // 注意：VuePress 2 的用户配置不认 "vite" 字段，必须通过 bundler 传入。
  bundler: viteBundler({
    viteOptions: {
      optimizeDeps: {
        include: ["mermaid"],
      },
    },
  }),
});

