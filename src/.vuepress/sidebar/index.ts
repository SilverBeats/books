import { sidebar } from "vuepress-theme-hope";

export const zhSidebar = sidebar({
  "/infer_accelerate/": [
    {
      text: "Chapter1 背景概述",
      icon: "book",
      link: "ch01-background"
    },
    {
      text: "Chapter2 权重量化",
      icon: "list",
      collapsible: true,
      expanded: true,
      prefix: "ch02-quantization",
      children: [
        { text: "2.1 概述", link: "overview" },
        { text: "2.2 量化精度", link: "precision" },
        { text: "2.3 NF4", link: "nf4" },
        { text: "2.4 量化流程", link: "workflow" },
        { text: "2.5 量化方法", link: "methods" },
        { text: "2.6 GPTQ 的数学背景", link: "gptq-evolution" },
        { text: "2.7 GPTQ", link: "gptq" },
        { text: "2.8 AWQ", link: "awq" },
        { text: "2.9 SmoothQuant", link: "smoothquant" },
        { text: "2.10 GGUF", link: "gguf" },
      ]
    }
  ],
});
