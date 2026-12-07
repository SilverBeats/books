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
      expanded: false,
      prefix: "ch02-quantization",
      children: [
        { text: "2.1 概述", link: "overview" },
        { text: "2.2 数值格式", link: "precision" },
        { text: "2.3 量化机制", link: "mechanics" },
        { text: "2.4 非均匀量化", link: "nonuniform" },
        { text: "2.5 误差从哪来", link: "error-analysis" },
        { text: "2.6 两条总路线", link: "methods" },
        { text: "2.7 GPTQ 的数学背景", link: "gptq-evolution" },
        { text: "2.8 GPTQ", link: "gptq" },
        { text: "2.9 AWQ", link: "awq" },
        { text: "2.10 SmoothQuant", link: "smoothquant" },
        { text: "2.11 GGUF", link: "gguf" },
        { text: "2.12 总结", link: "summary" },
      ]
    },
    {
      text: "Chapter3 KVCache",
      icon: "list",
      collapsible: true,
      expanded: false,
      prefix: "ch03-kvcache",
      children: [
        { text: "3.1 概述", link: "overview" },
        { text: "3.2 KV Cache 有多大", link: "size" },
        { text: "3.3 改结构", link: "structure" },
        { text: "3.4 KV Cache 量化", link: "kv-quant" },
        { text: "3.5 注意力计算", link: "attention" },
        { text: "3.6 线性注意力", link: "linear-attention" },
        { text: "3.7 深入 KDA", link: "kda" },
        { text: "3.8 复用与共享", link: "sharing" },
        { text: "3.9 组合与取舍", link: "summary" },
      ]
    },
    {
      text: "Chapter4 少算",
      icon: "list",
      collapsible: true,
      expanded: false,
      prefix: "ch04-less-compute",
      children: [
        { text: "4.1 概述", link: "overview" },
        { text: "4.2 稀疏激活：MoE", link: "moe" },
        { text: "4.3 更小的模型：剪枝与蒸馏", link: "pruning-distill" },
        { text: "4.4 更少的串行步数：投机解码", link: "speculative" },
        { text: "4.5 历史怎么压缩", link: "memory" },
        { text: "4.6 长度怎么延伸", link: "long-context" },
        { text: "4.7 组合与取舍", link: "summary" },
      ]
    },
    {
      text: "Chapter5 推理系统",
      icon: "list",
      collapsible: true,
      expanded: false,
      prefix: "ch05-system",
      children: [
        { text: "5.1 概述", link: "overview" },
        { text: "5.2 批处理", link: "batching" },
        { text: "5.3 显存管理", link: "memory" },
        { text: "5.4 调度策略", link: "scheduling" },
        { text: "5.5 vLLM 的架构", link: "vllm" },
        { text: "5.6 vLLM-Ascend", link: "vllm-ascend" },
        { text: "5.7 并行与通信", link: "parallel" },
        { text: "5.8 评估指标", link: "metrics" },
        { text: "5.9 评估基准", link: "benchmarks" },
        { text: "5.10 综合", link: "synthesis" },
        { text: "5.11 总结", link: "summary" },
      ]
    }
  ],
});
