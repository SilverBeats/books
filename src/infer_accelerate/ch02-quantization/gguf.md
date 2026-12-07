---
title: 2.11 GGUF
author: silverbeats
icon: file-zipper
---
# 2.11 GGUF

![Modelscope 上的 GGUF 文件名示例：Q4_K_M 与 Q8_0](/assets/infer_accelerate/gguf-repo-filenames.png)

GGUF 有两种格式：

- **GGUF Legacy**：早期版本，命名格式通常为 `Qx_0`、`Qx_1`，例如左图的 `Q8_0`（`Q8` 表示位宽 8bit；`_0` 表示对称量化；`_1` 表示非对称量化）。
- **GGUF K-quants**：当下推荐版本，命名格式通常为 `Qx_K_x`，例如左图 `Q4_K_M`（`Q4` 表示位宽 4bit；`_K` 表示使用 K-quants 算法；`_M` 表示 K-quants 内部使用"中等"档位的精度混合策略，还有 `_S`、`_L` 两个档位）。

GGUF Legacy 过程较为简单，分组量化（见 [NF4](./nonuniform.md) 章节），对称/非对称量化都讲过，这里就不再赘述。**重点放在 K-quants。**

## 2.11.1 K-quants 概览

GGUF K-quants 可以理解为 llama.cpp 中一种**"精打细算"的智能压缩方案**。它不同于传统量化对所有参数"一刀切"，而是通过**分块管理、双重量化和混合精度策略**，在压缩体积和保持模型质量之间找到平衡。

![K-quants 超级块分组、双重量化与元数据再量化流程](/assets/infer_accelerate/kquants-superblock.png)

## 2.11.2 一些需要关注的知识点

### 超级块（super-block）

K-quants 中的所有计算都以 super-block 为单位，**1 块 = 256 个权重（定死的）**。

每个超级块能够划分成几组，也是定死的（能自定义但是要申请 type id）：

| 量化类型                       | 子块组数 | 每组（子块）权重数 |
| ------------------------------ | -------- | ------------------ |
| `Q4_K` / `Q5_K`            | 8 组     | 32                 |
| `Q2_K` / `Q3_K` / `Q6_K` | 16 组    | 16                 |

### 计算 scale（缩放因子）$s_j$ 和 min（偏移量）$m_j$

```Python
def make_qkx3_quants(x, weights, nmax, rmin=-0.9, rdelta=0.05, nstep=36, use_mad=False):
    """
    x       : 长度为 32 的浮点权重子块
    weights : 每个权重的误差权重 (可为 None，此时默认用 x[i]^2)
    nmax    : 量化等级上限 (Q4_K 中为 15)
    rmin    : 网格搜索的起始比例 (-0.9)
    rdelta  : 网格搜索的步长 (0.05)
    nstep   : 网格搜索的迭代次数 (36)
    use_mad : True 用 MAE，False 用 MSE
    返回    : (best_scale, best_min, L)
    """

    # ---------- 1. 扫描数据，确定初始范围并统计加权和 ----------
    data_min = min(x)
    data_max = max(x)

    # 保证零点可被表示：如果所有值都为正，则把 min 强制拉回 0
    if data_min > 0:
        data_min = 0.0

    # 全零或退化数据：无法量化，直接返回零尺度
    if data_max <= data_min:
        return 0.0, 0.0, [0] * len(x)

    # 计算加权统计量，供后续解析求解 (scale, min) 使用
    sum_w  = 0.0   # Σ w_i
    sum_x  = 0.0   # Σ w_i * x_i
    for i in range(len(x)):
        w = weights[i] if weights else x[i] * x[i]
        sum_w += w
        sum_x += w * x[i]

    # ---------- 2. 用初始范围得到一个基准量化结果 ----------
    initial_iscale = nmax / (data_max - data_min)
    initial_scale  = 1.0 / initial_iscale

    best_mad = 0.0
    L = [0] * len(x)
    for i in range(len(x)):
        # 伪代码中用 round 表示 nearest_int
        l = round(initial_iscale * (x[i] - data_min))
        l = clamp(l, 0, nmax)
        L[i] = l

        reconstructed = initial_scale * l + data_min
        diff = reconstructed - x[i]
        diff = abs(diff) if use_mad else diff * diff
        w = weights[i] if weights else x[i] * x[i]
        best_mad += w * diff

    # 如果 nstep < 1，不进行搜索，直接返回基准结果
    if nstep < 1:
        return initial_scale, -data_min, L

    # ---------- 3. 网格搜索：对每个候选 iscale 解析求最优 (scale, min) ----------
    best_scale = initial_scale
    best_min   = data_min
    Laux       = [0] * len(x)

    for step in range(nstep + 1):
        # 生成候选逆尺度；rmin=-0.9, rdelta=0.05 使搜索略低于和略高于基准值
        iscale = (rmin + rdelta * step + nmax) / (data_max - data_min)

        # 先用当前 iscale 粗量化一次，得到 Laux
        sum_l  = 0.0
        sum_l2 = 0.0
        sum_xl = 0.0
        for i in range(len(x)):
            l = round(iscale * (x[i] - data_min))
            l = clamp(l, 0, nmax)
            Laux[i] = l

            w = weights[i] if weights else x[i] * x[i]
            sum_l  += w * l
            sum_l2 += w * l * l
            sum_xl += w * l * x[i]

        # 加权最小二乘的闭式解分母
        D = sum_w * sum_l2 - sum_l * sum_l
        if D <= 0:
            continue

        # 解析求出让加权误差最小的 scale 和 min
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
        this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D

        # 约束：min 不能为正（否则原点外推会出问题）
        if this_min > 0:
            this_min = 0.0
            this_scale = sum_xl / sum_l2

        # 计算这组 (scale, min) 对应的加权误差
        mad = 0.0
        for i in range(len(x)):
            diff = this_scale * Laux[i] + this_min - x[i]
            diff = abs(diff) if use_mad else diff * diff
            w = weights[i] if weights else x[i] * x[i]
            mad += w * diff

        # 如果找到更优解，就更新最终输出
        if mad < best_mad:
            best_mad   = mad
            best_scale = this_scale
            best_min   = this_min
            L          = Laux.copy()

    # the_min 返回的是 -min，与 llama.cpp 的接口保持一致
    return best_scale, -best_min, L
```

::: tip 这段代码在做什么
它是 K-quants 的核心：对一个 32 元素（Q4_K/Q5_K）子块，用**网格搜索 + 加权最小二乘闭式解**，同时求出最优的 `scale` 与 `min`（非对称的两个参数），而不是简单地对称量化。
:::

### K-quants 文件名后缀 `_S` / `_M` / `_L` 的含义

例如量化类型是 Q4 表示权重量化为 4bit，但实际上会有部分的权重以高精度保存，`_S`、`_M`、`_L` 决定了哪些权重会以非 4bit 进行保存。

- **`_S`**：部分 embedding/output 张量可能被保留为 Q6\_K，除此之外几乎所有其他张量都以 Q4\_K 存储，故而 `_S` 版本的**体积最小，损失最大**。
- **`_M`**：经常被选择的版本（默认版本）。在 `_S` 基础上扩大了高精度张量的保护范围，典型的 Q4\_K\_M 配置会将部分 `ffn_down` 提升为 Q6\_K。
- **`_L`**：在 `_M` 的基础上，将 `attn_o` 提升为 Q6\_K。注意力输出关系到模型整合信息、生成回复的能力，提升 `attn_o` 的精度是对模型思考质量的**投资**。

::: warning 存疑
三档的方向（S < M < L：体积递增、精度递增）可靠；但"具体保留哪些张量"（embedding/output、`ffn_down`、`attn_o`）与 llama.cpp 官方说明不完全对得上，引用时以官方 README / `--help` 为准。
:::

### $L_s, L_m$ 的位数

| 量化类型              | $L_s, L_m$ 位数 |
| --------------------- | ----------------- |
| Q2\_K                 | 4 bit             |
| Q3\_K / Q4\_K / Q5\_K | 6 bit             |
| Q6\_K                 | INT8              |

## 小结

GGUF 把前面所有零件打包成一个能直接加载的文件：超级块钉死 256 个权重、子块决定 scale 的粒度、K-quants 用网格搜索解出非对称的 scale 与 min、`_S`/`_M`/`_L` 决定哪些张量被特殊照顾。它回答的是「部署时长什么样」，不是「误差怎么补」。到这里，方法层面已经走完，剩下的是怎么在一堆方案里[选中一个](./summary.md)。
