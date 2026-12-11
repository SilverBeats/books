---
title: 2.7 GPTQ 的数学背景
author: silverbeats
icon: function
---
# 2.7 GPTQ 的数学背景

要理解 GPTQ，需要先补充 **OBD → OBS → OBC & OBQ** 的演进过程。

::: tip 参考文档

- [QLoRA、GPTQ：模型量化概述](https://zhuanlan.zhihu.com/p/646210009)
- [一文搞懂大模型量化技术：GGUF、GPTQ、AWQ](https://zhuanlan.zhihu.com/p/1899107168172630461)
- [\[LLM 量化系列\] GPTQ &amp; SmoothQuant &amp; AWQ 代码解析](https://zhuanlan.zhihu.com/p/697860995)
  :::

## 2.7.1 数学背景补充（泰勒展开式）

切线是一条直线，算起来非常简单；但曲线算起来就麻烦。**切线近似**就是：在 $x=x_0$ 附近，用这条直线代替曲线。

以 $f(x)=x^2$ 为例，$f(x)$ 在 $x=1$ 处的斜率是 2，切线方程是 $g(x)=2x-1$。现在利用 $g(x)$ 切线方程去估算 $f(1+\delta)$ 的取值：

$$
g(1+\delta) = 2(1+\delta) - 1 = 1 + 2\delta = f(1) + 2\delta
$$

**几何直觉**：从 $x=1$ 出发，沿着切线方向走一小段 $\delta$，达到的高度就是近似值。

既然是近似，就会存在误差，$\delta$ 越大，误差也会越大，毕竟曲线是弯的。所以在看泰勒展开式的时候会看到公式的末尾会有余项 $R_n(x)$，这是修正项，表示多项式与实际函数之间的误差。

**泰勒展开式**：设 $f(x)$ 在 $x_0$ 处有 $n+1$ 阶的连续导数，则其在 $x_0$ 附近的泰勒展开式为

$$
f(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + R_n(x)
$$

- $x_0$ 是展开的展开点（基准点），对应示例中的 $x=1$
- $x$ 是展开点附近的新点，对应示例中的 $x=1+\delta$
- $x-x_0$ 就是基准点走到新点的距离 / 改动量

**多元泰勒展开式**：

$$
f(x) = f(x_0) + (\nabla f(x_0))^T(x-x_0) + \frac{1}{2}(x-x_0)^T H(x_0)(x-x_0) + o(\|x-x_0\|^2)
$$

## 2.7.2 OBD[^1]

### 变量定义

假设模型就是一个简单的线性层，其中 $w$ 是原始权重（已训练好），$\hat{w}$ 是量化/剪枝后的权重，$x$ 是输入的校准数据。

$$
\begin{aligned}
y &= w_1 x_1 + w_2 x_2 \\
\hat{y} &= \hat{w}_1 x_1 + \hat{w}_2 x_2 \\
w &= \begin{bmatrix} w_1 \\ w_2 \end{bmatrix} = \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} \\
x^{(1)} &= \begin{bmatrix} 1.0 \\ 1.0 \end{bmatrix}, \quad x^{(2)} = \begin{bmatrix} 2.0 \\ 0.0 \end{bmatrix}
\end{aligned}
$$

目标是要求量化后的权重 $\hat{w}$ 在这两个输入上的输出，尽量接近原始权重 $w$ 的输出。这是一种**"自蒸馏"**：原始 FP 权重当老师，量化后的权重当学生。

### 计算损失（使用 MSE）

$$
\begin{aligned}
\hat{y}^{(1)} - y^{(1)} &= (\hat{w}_1 - w_1)x^{(1)}_1 + (\hat{w}_2 - w_2)x^{(1)}_2 \\
\hat{y}^{(2)} - y^{(2)} &= (\hat{w}_1 - w_1)x^{(2)}_1 + (\hat{w}_2 - w_2)x^{(2)}_2
\end{aligned}
$$

记 $\hat{w} = w + \delta$（参考上一节的内容，这里的 $w$ 就相当于 $x_0$，是基准点，近似后的权重 $\hat{w}$ 是新点）。那么上述公式变为（把 $x$ 的取值也代入）：

$$
\begin{aligned}
\hat{y}^{(1)} - y^{(1)} &= \delta_1 x_1^{(1)} + \delta_2 x_2^{(1)} = \delta_1 + \delta_2 \\
\hat{y}^{(2)} - y^{(2)} &= \delta_1 x_1^{(2)} + \delta_2 x_2^{(2)} = 2\delta_1
\end{aligned}
$$

所以，总损失为

$$
\begin{aligned}
\mathcal{L}(\hat{w}) &= \frac{1}{2}\sum_{k=1}^{2}\left(y^{(k)} - \hat{y}^{(k)}\right)^2 \\
&= \frac{1}{2}\left[(\delta_1 + \delta_2)^2 + (2\delta_1)^2\right] \\
&= \frac{1}{2}\left(5\delta_1^2 + 2\delta_1\delta_2 + \delta_2^2\right) \\
&= \frac{1}{2}\begin{pmatrix} \delta_1 & \delta_2 \end{pmatrix}\begin{pmatrix} 5 & 1 \\ 1 & 1 \end{pmatrix}\begin{pmatrix} \delta_1 \\ \delta_2 \end{pmatrix} \\
&= \frac{1}{2}\delta^T H \delta = \frac{1}{2}\sum_i\sum_j H_{ij}\delta_i\delta_j
\end{aligned}
$$

### 朴素的办法（一个个试过去）

① 将 $\hat{w}_1 = 0$，其他的权重 $\hat{w}_{i \neq 1} = w_{i \neq 1}$ 保持不变。可以得到 $\delta_1 = -w_1 = -1$，$\delta_2 = 0$，$\mathcal{L}(\hat{w}) = \frac{1}{2}(5(-1)^2 + 0 + 0) = 2.5$

② 将 $\hat{w}_2 = 0$，其他的权重 $\hat{w}_{i \neq 2} = w_{i \neq 2}$ 保持不变。可以得到 $\delta_1 = 0$，$\delta_2 = -w_2 = -0.5$，$\mathcal{L}(\hat{w}) = \frac{1}{2}(0 + 0 + (-0.5)^2) = 0.125$

所以，就会发现，将 $w_2$ 设置为 0 带来的影响最小，剪枝的结果即为

$$
\begin{bmatrix} w_1 = 1 \\ w_2 = 0.5 \end{bmatrix} \rightarrow \begin{bmatrix} 1.0 \\ 0 \end{bmatrix}
$$

### 权重重要性分数定义

通过朴素办法走完流程后可以发现，当仅修改一个参数为 0，其他参数保持不变时，会得到 $\delta_k = -w_k$，$\delta_{i \neq k} = 0$。

将这个设置代入 $\mathcal{L}(\hat{w}) = \frac{1}{2}\sum_i\sum_j H_{ij}\delta_i\delta_j$ 会得到 $\frac{1}{2}H_{kk}\delta_k^2 = \frac{1}{2}H_{kk}w_k^2$。

OBD 方法中，将 $\frac{1}{2}H_{kk}w_k^2$ 定义为权重 $w_k$ 的**重要性分数**，记作 $s_k$。

另外，关键的 $H$ 依赖于输入 $x$，可直接构建。在上述示例中，输入的两个样本

$$
X = \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} 1 & 1 \\ 2 & 0 \end{pmatrix}, \quad H = X^T X = \begin{pmatrix} 5 & 1 \\ 1 & 1 \end{pmatrix}
$$

### OBD 整个流程归纳

- 基于输入构建 $H$
- 基于 $s_k$ 公式，计算每个权重的重要性分数
- 选择 $n$ 个重要性最低的权重设置为 0

### OBD 的强假设

从泰勒展开式的视角进行打开：

$$
\begin{aligned}
\hat{w} &= w + \delta \\
f(\hat{w}) &= \frac{f(w)}{0!}\delta^0 + \frac{f'(w)}{1!}\delta^1 + \frac{f''(w)}{2!}\delta^2 + o(\delta^2)
\end{aligned}
$$

- **假设 1**：模型权重已经收敛 $\Rightarrow$ 一阶导数为 0
- **假设 2**：忽略高阶项
- **假设 3**：只删除 1 个参数，其他参数不变

故，上述公式变更为

$$
\begin{aligned}
f(\hat{w}) &\approx \frac{f(w)}{0!}\delta^0 + \frac{f''(w)}{2!}\delta^2 \\
&\approx f(w) + \frac{f''(w)}{2!}\delta^2 \\
\underbrace{f(\hat{w}) - f(w)}_{\mathcal{L}} &\approx \underbrace{\frac{f''(w)}{2!}\delta^2}_{\frac{1}{2}\delta^T H \delta}
\end{aligned}
$$

## 2.7.3 OBS[^2]

### OBD 的问题

- **误差会累积。** 即便置零的是影响最小的那一批权重，累计的损失也是实实在在的。
- **不补偿。** 权重与权重都是互相影响的，例如示例中 $H_{12} = 1 \neq 0$，这就说明 $w_1, w_2$ 之间存在耦合。若是调整 $w_1$ 的取值，是可以再进一步降低损失的，但 OBD 显然是放弃了这部分收益。
- **对角近似存在偏颇。** 可以发现 OBD 给每个权重重要性打分，就用到了 H 矩阵的对角线。但如果 Hessian（也就是矩阵 H）的非对角项很大时，OBD 的独立打分可能出错（偏颇）。

所以，基于 OBD 的不足，OBS 研究的问题就比较清晰了：

- 如何利用矩阵 H 的非对角线元素，综合对权重进行重要性评估？
- 将 $w_i$ 置零后，其他权重该怎么调整才能让损失进一步变小？

### 定义优化问题

当 $\hat{w}_i = 0$ 后会产生误差 $\delta_i = -w_i$，这是一个约束。其余的 $\delta_j (j \neq i)$ 是自由的，我们要选它们来最小化 $\mathcal{L}(\delta)$。

OBS 的解就是：

$$
\underset{\delta}{\text{min}}\;\;\frac{1}{2}\delta^T H \delta \quad s.t. \quad e^T_i \delta = -w_i
$$

$e_i^T$ 是第 $i$ 个单位向量，$e_i^T \delta = \delta_i$。

### 拉格朗日乘子法解决约束问题

::: details 拉格朗日-百度百科

 ![拉格朗日乘子法求解带约束的极值问题](/assets/infer_accelerate/lagrange-multiplier.png)
:::

$$
\begin{aligned}
\mathcal{F}(\delta, \lambda) &= \frac{1}{2}\delta^T H \delta + \lambda(e_i^T \delta + w_i) \\
\frac{\partial F}{\partial \delta} &= H\delta + \lambda e_i = 0 \\
&\rightarrow \delta = -\lambda H^{-1} e_i \\
\frac{\partial F}{\partial \lambda} &= e_i^T \delta + w_i = 0 \\
&\rightarrow e_i^T(-\lambda H^{-1}e_i) + w_i = 0 \\
&\rightarrow \lambda = \frac{w_i}{e^T_i H^{-1}e_i} = \frac{w_i}{[H^{-1}]_{ii}} \\
\delta &= -\frac{w_i}{[H^{-1}]_{ii}}H^{-1}e_i
\end{aligned}
$$

上述推导中，$[H^{-1}]_{ii}$ 是指"取逆矩阵 i-th 行 i-th 列的元素"，另外推导中涉及矩阵求偏导，请自行补全相关内容。

$\delta = -\frac{w_i}{[H^{-1}]_{ii}}H^{-1}e_i$ 可以告诉我们两件事：

- **补偿的方向：** $H^{-1}e_i$ 是逆矩阵的第 $i$ 列，它给出了"删掉 $w_i$ 后，其余每个权重应该往哪个方向调整、调整多少比例"的完整方案。
- **补偿幅度：** $\frac{w_i}{[H^{-1}]_{ii}}$ 是标量，决定了整体补偿的力度。

### OBS 中的权重重要性公式定义

通过上述推导得到的 $\delta = -\frac{w_i}{[H^{-1}]_{ii}}H^{-1}e_i$ 代入损失方程：

$$
\begin{aligned}
\mathcal{L}_i &= \frac{1}{2}\left[-\frac{w_i}{[H^{-1}]_{ii}}H^{-1}e_i\right]^T H \left[-\frac{w_i}{[H^{-1}]_{ii}}H^{-1}e_i\right] \\
&= \frac{w_i^2}{2([H^{-1}]_{ii})^2}(e_i^T H^{-1}) H (H^{-1}e_i) \\
&= \frac{w_i^2}{2[H_{ii}^{-1}]^2}e^T_i H^{-1}e_i = \frac{w_i^2}{2[H^{-1}]_{ii}}
\end{aligned}
$$

即，当以 $e^T_i \delta = -w_i$ 为约束时，$\underset{\delta}{\text{min}}\;\;\frac{1}{2}\delta^T H \delta = \frac{1}{2}\frac{w_i^2}{[H^{-1}]_{ii}}$。

因此，$w_i$ 的重要性分数 $s_i$ 定义为：

$$
s_i = \frac{1}{2}\frac{w_i^2}{[H^{-1}]_{ii}}
$$

### 用上一节的例子走一遍流程

- 计算 $H^{-1} = \begin{pmatrix} 0.25 & -0.25 \\ -0.25 & 1.25 \end{pmatrix}$
- 计算权重的重要性分数：

  - $s_1 = \frac{1}{2}\frac{1^2}{0.25} = 2$
  - $s_2 = \frac{1}{2}\frac{0.5^2}{1.25} = 0.1$

  $s_2 < s_1$，所以要删掉 $w_2$。
- 套公式：

  $$
  \delta = -\frac{w_2}{[H^{-1}]_{22}}H^{-1}e_2 = -\frac{0.5}{1.25}\begin{pmatrix} 0.25 & -0.25 \\ -0.25 & 1.25 \end{pmatrix}\begin{pmatrix} 0 \\ 1 \end{pmatrix} = \begin{pmatrix} 0.1 \\ -0.5 \end{pmatrix}
  $$

  即 $\delta_1 = 0.1$，$\delta_2 = -0.5$，再结合 $\hat{w} = w + \delta$ 可得 $\hat{w}_1 = 1.1$，$\hat{w}_2 = 0$。

可以发现，相较于 OBD，OBS 调整了 $\hat{w}_1 = 1.1$，损失从原先的 0.125 降为 0.1。

## 2.7.4 OBC & OBQ [^3]

- OBC：假设 **同一列权重相关，不同列权重不相关** ，相较于OBS，OBC选择是“本列”的最不重要权重，而不是OBS的全局最不重要权重，复杂度降低。并且由于假设，不同列可以并发推进。
- OBQ：将 OBC 的思想用于数据量化：在每次量化一个权重后，动态调整其他未量化的权重，抵消/降低误差的累计。OBQ 流程是与 OBC 一致的，但由于量化的是所有权重，而不是OBC 剪枝 $r$ 个权重，所以复杂度高很多。

## 2.7.5 OBD/OBS/OBC/OBQ 流程汇总

假设 $W \in \mathbb{R}^{n \times m}$，$X \in \mathbb{R}^{k \times n}$，$Y = XW \in \mathbb{R}^{k \times m}$，$k$ 是校准的样本数量，裁剪掉 $r$ 个权重。

::: details OBD 时间复杂度： $O(kn^2 + nm + nm\log(nm) + r)$

```Plain
1. 用校准数据，计算 Hessian H = x^T X，时间复杂度 O(kn^2)
2. 计算每个权重的重要性分数，时间复杂度 O(nm)
3. 按照重要性分数排序，假设是快排，时间复杂度 O(nm log(nm))
4. 将最不重要的 r 个权重置零，时间复杂度 O(r)
```

:::

::: details OBS（原版） 时间复杂度： $O(kN^2 + N^3 + r(N^2+3N))$

```Plain
1. 将权重矩阵拉平 N=nm
2. 计算全参数量的 Hessian 矩阵 ，时间复杂度 O(kN^2)
3. 计算 Hessian 逆，时间复杂度 O(N^3)
4. Loop 1 ... r:
    # 重要性分数依赖 Hessian 逆，因每次剪枝后，Hessian 逆会发生变化
    # 所以权重的重要性分数也会发生变化，所以重要性计算这一步放在 Loop 中进行
    4.1 计算未处理的权重的重要性分数，O(N)
    4.2 找重要性最小的权重，O(N)
    4.2 裁剪 1 个权重，补偿其他权重，O(N)

    # 使用增量更新，如果重新计算逆则为 O(N^3)
    4.3 更新 Hessian 逆，O(N^2)

综上，OBS 时间复杂度：O(kN^2 + N^3 + r(N^2+3N))
```

:::

::: details OBS（改进版） 时间复杂度： $O(kn^2 + n^3 + n^2m + r(2nm+n+n^2))$

```Plain
全参数的 Hessian 矩阵是块对角结构，利用此性质进行计算简化，不再使用全参数量的 Hessian，流程如下

1. 计算 Hessian H=X^TX，O(kn^2)
2. 计算 Hessian 逆，O(n^3)
3. 每一列维护一个 Hessian 逆副本，O(mn^2)
4. Loop 1 ... r:
    4.1 **全局**剩余未处理的权重，计算重要性，O(nm)
    4.2 **全局**选择最小的，O(nm)
    4.3 裁剪，假设是 w_{ij}，补偿 j 列其他元素，O(n)
    4.4 更新**本列**的 Hessian 逆，O(n^2)

综上，OBS（改进版）时间复杂度：O(kn^2 + n^3 + n^2m + r(2nm+n+n^2))
```

:::

::: details OBC 时间复杂度: $O(kn^2 + n^3 + n^2m + r(n^2+3n))$

```Plain
1. 计算 Hessian H=X^TX，O(kn^2)
2. 计算 Hessian 逆，O(n^3)
3. 每一列维护一个 Hessian 逆副本，O(mn^2)

# 剪枝 r 个权重，一共 m 列，每列减去 r_j 个元素
# 约束：r_1 + r_2 + ... + r_m = r
4. Loop 1 ... r_j:
    4.1 **本列**剩余未处理的权重，计算重要性，O(n)
    4.2 **本列**选择最小的，O(n)
    4.3 裁剪，补偿**本列**其他元素，O(n)
    4.4 更新**本列**的 Hessian 逆，O(n^2)
```

由于并发，实际的时间复杂度为：$O(kn^2 + n^3 + n^2m + \lceil \frac{r}{m}\rceil(n^2+3n))$
:::

::: details OBQ 时间复杂度： $O(kn^2 + n^3 + n^2m + nm(n^2+3n))$

```Plain
1. 计算 Hessian H=X^TX，O(kn^2)
2. 计算 Hessian 逆，O(n^3)
3. 每一列维护一个 Hessian 逆副本，O(mn^2)

4. Loop 1 ... m:
     Loop 1 ... n:
        4.1 **本列**剩余未量化权重，计算重要性，O(n)
        4.2 **本列**选择最小的，O(n)
        4.3 量化，补偿**本列**其他元素，O(n)
        4.4 更新**本列**的 Hessian 逆，O(n^2)
```

:::

## 2.7.6 演进脉络

| 算法             | 核心机制                                        | 关键假设           |
| ---------------- | ----------------------------------------------- | ------------------ |
| OBD              | 用 Hessian 对角线给权重打分，重要性最低的置零   | 权重间不耦合       |
| OBS              | 置零后用 $H^{-1}$ 补偿其他权重                | 全局耦合、逐个剪枝 |
| OBC              | 每列独立维护 $H^{-1}$，列间不相关             | 列间独立           |
| OBQ              | 把 OBC 的列内补偿用于量化                       | 列间独立           |
| [GPTQ](./gptq.md) | 固定顺序 + Cholesky + 批处理，把 OBQ 加速到可用 | 固定顺序误差可接受 |

## 小结

从 OBD 到 OBQ，这条线一直在回答同一个问题：压掉一个权重之后，剩下的权重该怎么动，才能让损失最小。答案从「用对角 Hessian 排序」一路走到「用 $H^{-1}$ 做最优补偿」，代价是复杂度从 $O(n)$ 涨到 $O(n^3)$。OBQ 已经拿到了正确答案，但对 70B 级别的模型来说，它慢到不可用——[下一节](./gptq.md)就是怎么把它加速到能用。

## 参考文献

[^1]: *Optimal Brain Damage*. [Link](https://proceedings.neurips.cc/paper/1989/file/6c9882bbac1c7093bd25041881277658-Paper.pdf).
    
[^2]: *Optimal Brain Surgeon: Extensions and performance comparisons*. [Link](https://proceedings.neurips.cc/paper/1993/file/b056eb1587586b71e2da9acfe4fbd19e-Paper.pdf).
    
[^3]: *Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning*. [Link](https://openreview.net/forum?id=ksVGCOlOEba).
