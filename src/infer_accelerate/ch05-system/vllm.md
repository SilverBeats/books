---
title: 5.5 vLLM 的架构
author: silverbeats
icon: cubes
---
# 5.5 vLLM 的架构

## 5.5.1 先读一个 1200 行的实现

vLLM 本身有几十万行，直接读会淹在分布式、量化、多模态的分支里。但前面三节讲的机制——连续批处理、分页 KV、前缀缓存、抢占——其实只对应很小的几块代码。

nano-vllm 是一个教学级实现[^2]：约 1200 行 Python，保留核心机制，砍掉干扰项。它只支持一种模型（Qwen3）、没有量化、没有投机解码，但**调度、分页、前缀缓存、张量并行、CUDA graph 全都在**。它的 README 里给出的吞吐与同配置的 vLLM 处于同一水平，说明被砍掉的部分不是性能的来源。

读它的价值在于建立三个心智模型：请求怎么流动、KV 为什么要分页、prefill 与 decode 为什么分开优化。这三个模型建起来之后，再看生产版 vLLM 就只是"多了哪些分支"。

## 5.5.2 目录即架构

```
nanovllm/
├── config.py            全局配置：块大小、块数、最大并发、TP 规模
├── sampling_params.py   采样参数
├── engine/
│   ├── sequence.py      一个请求的全部状态
│   ├── block_manager.py KV 块的分页与复用
│   ├── scheduler.py     每步决定谁进模型
│   ├── model_runner.py  权重加载、前向、采样、CUDA graph
│   └── llm_engine.py    主循环
├── layers/              算子：attention / linear / rotary / layernorm / sampler
├── models/qwen3.py      模型定义：把 layers 拼起来
└── utils/               前向上下文、权重加载
```

五层职责：

| 层                      | 管什么                             | 对应本书   |
| ----------------------- | ---------------------------------- | ---------- |
| `llm_engine`          | 主循环：调度、执行、更新状态       | 5.2        |
| `scheduler`           | 这一步算谁、是 prefill 还是 decode | 5.4        |
| `block_manager`       | 块怎么分、怎么共享、怎么回收       | 5.3        |
| `model_runner`        | 怎么算：前向、写 KV、采样          | 第 2–4 章 |
| `layers` / `models` | 算子长什么样                       | 5.6        |

读代码的顺序建议：`example.py`（怎么用）→ `llm_engine.py`（主循环）→ `scheduler.py`（选谁）→ `block_manager.py`（存哪）→ `model_runner.py`（怎么算）。不要从 `models/` 开始，那里只有一层层的矩阵乘。

## 5.5.3 一个请求的完整路径

```
LLM.generate(prompts, sampling_params)
  └── 每个 prompt 建一个 Sequence，加入 waiting 队列
  └── 循环直到全部结束：
        seqs, is_prefill = scheduler.schedule()       # 选谁
        outputs = model_runner.run(seqs, is_prefill)  # 算
        scheduler.update(seqs, outputs)               # 更新状态、回收块
        未结束的请求继续留在 running，结束的返回结果
```

三个要点：

- **循环的粒度是一次前向**，不是一次请求。每一步都可能换一批请求。
- **`schedule()` 返回一个 flag**：这一步是 prefill 批还是 decode 批。教学实现里不混批，生产版会混（对应 5.2.3 的分块预填充）。
- **`update()` 里做两件事**：把新生成的 token 追加到 Sequence，把用完的块还给 BlockManager。

## 5.5.4 Sequence 与 BlockManager

`Sequence` 是一个请求在内存里的全部状态：

| 字段                  | 作用                         |
| --------------------- | ---------------------------- |
| `token_ids`         | prompt + 已生成的 token      |
| `block_table`       | 逻辑块号 → 物理块号         |
| `status`            | waiting / running / finished |
| `num_cached_tokens` | 已算过、KV 还在的 token 数   |

`block_table` 就是 5.3.2 那张表，也是 PagedAttention[^1] 的核心数据结构。`num_cached_tokens` 决定 prefill 要不要重算——前缀缓存命中时，它等于命中长度，prefill 只需算剩下的部分。

`BlockManager` 做三件事：

- `allocate`：按需分配块，必要时触发抢占；
- `free`：请求结束或换出时归还；
- 前缀复用：为每个块算哈希（内容 + 父块哈希），命中就走引用计数，不重新分配。

## 5.5.5 Scheduler

核心只有两个队列：

```python
self.waiting = deque()   # 还没开始算的
self.running = deque()   # 正在 decode 的
```

每一步的决策顺序：

1. 如果 `waiting` 非空且显存够，优先让新请求做 prefill（prefill 优先，保证 TTFT）；
2. 否则从 `running` 里挑一批做 decode；
3. 显存不够时 `preempt`：把 `running` 里的某个请求退回 `waiting`，释放它的块。

它**没有**的东西：优先级、SLA、公平性、准入控制。生产框架在这一层加了几百行，但骨架就是这个 if-else。

## 5.5.6 ModelRunner

它是唯一碰 GPU 的部件，做四件事：

- **加载权重**：从 safetensors 读进来，按 TP 切分到各卡；
- **分配 KV 显存**：启动时按 `num_kvcache_blocks × block_size` 预分配一大块，之后由 BlockManager 切；
- **前向**：prefill 一次喂整段 prompt（变长，用累计长度索引），decode 一次喂一个 token（定长）；
- **采样**：logits → temperature / top-p → 下一个 token。

一个关键优化是 **CUDA graph**：decode 的形状固定（每步每请求一个 token），可以把整个前向捕获成一张图，之后重放，省掉每步几十微秒的 CPU 调度开销。prefill 长度可变，捕不了。

多卡时用 `mp.spawn` 起多个进程，中间结果走共享内存——不用 Ray，因为只支持单机。

## 5.5.7 layers 与 models

- `attention.py`：注意力本体。prefill 走变长 kernel，decode 走带块表的 kernel（按 `block_table` 把散落的 KV 块拼起来）。
- `linear.py`：列并行与行并行两个包装。列并行把输出维度切开、各卡算一半；行并行把输入维度切开、算完做一次 all-reduce——TP 的全部秘密就在这两个类里。
- `rotary_embedding.py` / `layernorm.py` / `activation.py` / `sampler.py`：小算子，但换成别的硬件时往往都要重写。
- `models/qwen3.py`：把上面这些拼成一层，再堆 $N$ 层。

**这一节真正要记住的是"一个后端必须提供什么"**：矩阵乘、注意力、归一化、位置编码、采样。生产版 vLLM 把这五件事抽象成 `Platform`、`AttentionBackend`、`LinearMethod` 等接口，nano 则直接写死成 CUDA 调用。这正是 5.6 要对照的地方。

## 5.5.8 从 nano 到生产版 vLLM

按"读者最可能踩到"排序，生产版多出来的是：

| 多出来的                                            | 解决什么         |
| --------------------------------------------------- | ---------------- |
| 调度策略（优先级、SLA、chunked prefill 配比）       | 5.4 的那些旋钮   |
| 量化（各种 kernel、按需反量化）                     | 第 2、3 章       |
| 分布式（多机、PD 分离、专家并行）                   | 5.7              |
| 前端与服务化（OpenAI 兼容 API、流式、指标）         | 5.8              |
| 动态 shape 与编译（多档 CUDA graph、torch.compile） | 减少每步固定开销 |

一句话：**nano 是骨架，生产版是骨架 + 每根骨头上长出来的肌肉**。读骨架能懂原理，读肌肉才知道为什么线上要调那么多参数。

## 5.5.9 关键点清单与延伸阅读

决定吞吐的五个地方：

1. `max_num_seqs`（一步最多几个请求）——直接决定批大小；
2. `block_size`（每块几个 token）——影响碎片率与 kernel 效率；
3. 块总数（KV 显存池大小）——决定并发上限；
4. prefill 与 decode 是否混批、chunk 多大——决定 TTFT 与 TPOT 的分配；
5. 是否开 CUDA graph——决定每步的固定开销。

一改就容易出问题的三个参数：块数（算错就 OOM）、TP 规模（不能整除就崩）、块大小（与 kernel 的对齐要求）。

延伸阅读：

- nano-vllm 仓库：`GeeeekExplorer/nano-vllm`（约 1200 行，README 里有与 vLLM 的吞吐对比）
- vLLM 的 PagedAttention 论文（见参考文献）
- 社区的两份源码解读：一份从 `example.py` 入手按调用链走，一份按模块拆（`Scheduler` / `BlockManager` / `ModelRunner` 各一章）

## 小结

vLLM 的架构可以分成"引擎—调度—块管理—执行器—算子"五层，nano-vllm 用 1200 行把这个骨架完整实现了一遍：主循环每步调一次调度、执行一次前向、更新一次状态；调度器两个队列决定谁进；块管理器用块表和哈希做分页与共享；执行器负责前向、写 KV、采样。生产版多出来的部分是策略、量化、分布式与服务化，骨架不变。把这一节当作 5.2–5.4 的代码版，下一节看同一套骨架换到另一块芯片上时，哪几层必须重写。

## 参考文献

[^1]: Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
    
[^2]: *nano-vllm: A lightweight vLLM implementation built from scratch*. [Link](https://github.com/GeeeekExplorer/nano-vllm).
