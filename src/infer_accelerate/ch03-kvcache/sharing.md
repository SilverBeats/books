---
title: 3.8 复用与共享
author: silverbeats
icon: share-nodes
---
# 3.8 复用与共享

前面三节都在压"一份 KV 有多少字节"。但在真实服务里，很多时候**同一份 KV 根本不需要算第二遍**——系统提示词是共享的、多轮对话的前缀是重叠的、同一个文档会被反复问。这一节讲的是在这层"浪费"上做文章。

## 3.8.1 前缀缓存

一个请求进来，前面往往跟着几百到几千 token 的系统提示词。如果每条请求都重新 prefill 一遍，那部分计算就是纯浪费。

前缀缓存的做法是：把已经算过的 token 的 KV 按内容索引起来，新请求来了先做最长前缀匹配，命中的部分直接复用，只对剩下的部分做 prefill[^2]。因为匹配是按 token 序列做的，天然适合用前缀树（radix tree）组织，相同前缀的多个分支共享同一段 KV。

收益取决于命中率：系统提示词长、流量集中、多轮对话时命中率很高；开放式问答几乎不命中。**它不减少单请求的成本，而是减少平均成本**。

## 3.8.2 分页管理

KV Cache 的大小事先不可知，如果按"预留最大长度"分配，会浪费大量显存；如果按需增长，又会产生碎片。vLLM 的 PagedAttention 借用了操作系统的虚拟内存思路[^1]：

- 把 KV 切成固定大小的块（比如 16 个 token 一块）。
- 每个请求维护一张块表，逻辑上连续、物理上可以不连续。
- 块可以共享：多个请求的相同前缀指向同一批物理块，只有写时才复制。

它解决的不只是碎片，还顺带让"共享前缀"变成了零成本的指针复制——这也是前缀缓存能落地的前提。

## 3.8.3 PD 分离

prefill 和 decode 的瓶颈完全不同：prefill 是计算密集的（大矩阵乘法），decode 是带宽密集的（每一步读全量 KV）。把两者放在同一张卡上跑，会互相干扰——一个长 prefill 进来，正在跑的 decode 就被拖慢，token 间隔（TPOT）抖动。

PD 分离（prefill-decode disaggregation）把它们拆到不同的机器池：prefill 池算完 KV，再通过网络把 KV 传给 decode 池[^3]。这样两边的扩缩容可以独立进行，各自的资源利用率都能拉满。

## 3.8.4 代价：KV 要搬一次

PD 分离的代价很直接：一份 KV 要在网络上走一趟。还是那个 32K 上下文的例子，一份 KV 是 10 GB。按不同互联算一下传输时间：

| 互联            | 带宽     | 传 10 GB  |
| --------------- | -------- | --------- |
| PCIe 5.0 ×16   | 64 GB/s  | 约 160 ms |
| InfiniBand 400G | 50 GB/s  | 约 200 ms |
| NVLink（同机）  | 900 GB/s | 约 12 ms  |

与 decode 每步 3 ms 的量级相比，跨机的 200 ms 是一笔不小的开销——它必须被"prefill 与 decode 重叠执行"掩盖掉，否则 PD 分离就是亏的。这也解释了为什么 KV 量化和 PD 分离会一起用：**把 KV 压到 4 bit，传输量直接降到 1/4**，跨机传输从 200 ms 变成 50 ms。

## 3.8.5 什么时候值得

- 系统提示词长、流量集中 → 前缀缓存几乎白赚。
- 多轮对话、agent 反复读同一份文档 → 前缀缓存 + 块共享收益最大。
- 长上下文、高并发、SLA 对 TPOT 敏感 → PD 分离值得，但需要高速互联。
- 短请求、低并发 → 以上机制的管理开销可能超过收益。

## 小结

前缀缓存省掉重复的 prefill，分页管理省掉碎片并让共享变便宜，PD 分离让两种不同瓶颈的资源各自独立伸缩。三者都在"系统层"动手，与 [3.3](./structure.md)–[3.5](./attention.md) 的算法层改动可以叠加。但它们都把问题从"算"转移到了"搬"：一旦跨机，KV 的字节数就直接决定延迟。到这里，这一章的四条路线都摆齐了，下一节把它们放回同一张 roofline 上比较。

## 参考文献

[^1]: Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
    
[^2]: Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs*. 2023. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
    
[^3]: Qin et al. *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*. 2024. [arXiv:2407.00079](https://arxiv.org/abs/2407.00079).
