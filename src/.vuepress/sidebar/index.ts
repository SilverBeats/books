import { sidebar } from "vuepress-theme-hope";

export const zhSidebar = sidebar({
  "/guide/": ["", "roadmap"],
  "/quantization/": [
    "",
    "overview",
    "precision",
    "nf4",
    "workflow",
    "methods",
    "gptq",
    "gptq-evolution",
    "awq",
    "smoothquant",
    "gguf",
  ],
  "/about.html": [
    {
      text: "关于",
      icon: "circle-user",
      link: "/about.html",
    },
  ],
});
