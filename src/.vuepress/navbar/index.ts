import { navbar } from "vuepress-theme-hope";

export const zhNavbar = navbar([
  {
    text: "首页",
    icon: "home",
    link: ""
  },
  {
    text: "模型推理加速",
    icon: "book-open",
    prefix: "/infer_accelerate/",
    children: [
      { text: "前言", link: "" },
      { text: "Chapter1 背景概述", link: "ch01-background" },
      { text: "Chapter2 权重量化", icon: "list", link: "ch02-quantization/overview" },
      { text: "Chapter3 KVCache", icon: "list", link: "ch03-kvcache/overview" },
      { text: "Chapter4 少算", icon: "list", link: "ch04-less-compute/overview" },
      { text: "Chapter5 推理系统", icon: "list", link: "ch05-system/overview" }
    ],
  }
]);


// children: [
//   { text: "2.1 概述", link: "overview" },
//   { text: "2.2 量化精度", link: "precision" },
//   { text: "2.3 NF4", link: "nf4" },
//   { text: "2.4 量化流程", link: "workflow" },
//   { text: "2.5 量化方法", link: "methods" },
//   { text: "2.6 GPTQ 的数学背景", link: "gptq-evolution" },
//   { text: "2.7 GPTQ", link: "gptq" },
//   { text: "2.8 AWQ", link: "awq" },
//   { text: "2.9 SmoothQuant", link: "smoothquant" },
//   { text: "2.10 GGUF", link: "gguf" },
// ]