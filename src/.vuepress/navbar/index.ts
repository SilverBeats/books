import { navbar } from "vuepress-theme-hope";

export const zhNavbar = navbar([
  "/",
  {
    text: "指南",
    icon: "compass",
    prefix: "/guide/",
    children: [
      { text: "阅读指南", icon: "book", link: "/guide/" },
      { text: "学习路线", icon: "route", link: "/guide/roadmap.html" },
    ],
  },
  {
    text: "模型量化",
    icon: "compress",
    prefix: "/quantization/",
    children: [
      { text: "章节导读", icon: "book", link: "/quantization/" },
      { text: "概述", icon: "circle-info", link: "/quantization/overview.html" },
      { text: "量化精度", icon: "table-cells", link: "/quantization/precision.html" },
      { text: "NF4", icon: "table-cells", link: "/quantization/nf4.html" },
      { text: "量化流程", icon: "arrows-split-up-and-left", link: "/quantization/workflow.html" },
      { text: "量化方法", icon: "layer-group", link: "/quantization/methods.html" },
      { text: "GPTQ", icon: "brain", link: "/quantization/gptq.html" },
      { text: "GPTQ 的数学背景", icon: "function", link: "/quantization/gptq-evolution.html" },
      { text: "AWQ", icon: "magnifying-glass", link: "/quantization/awq.html" },
      { text: "SmoothQuant", icon: "compress", link: "/quantization/smoothquant.html" },
      { text: "GGUF", icon: "file-zipper", link: "/quantization/gguf.html" },
    ],
  },
  {
    text: "关于",
    icon: "circle-user",
    link: "/about.html",
  },
]);
