---
title: AWQ
icon: magnifying-glass
order: 8
---

# AWQ（Activation-aware Weight Quantization）

[论文原文（arXiv 2306.00978）](https://arxiv.org/abs/2306.00978)

## 关键发现

- 并非所有权重对模型性能的重要性相同；
- 保护模型中**仅 1% 的关键权重（salient weights）**就可以显著降低量化误差；
- 关键权重的选择应基于**激活分布**，而不是权重本身的分布。

::: tip 核心洞见
量化误差真正影响输出的是 $X \cdot \Delta W$。即使某个权重本身不大，只要它乘上的激活值很大，误差就会被放大。所以要保护的是"权重 × 激活"意义上的显著权重。
:::

## AWQ 流程

假设：

$$
X = \begin{bmatrix} 0.1 & 10 \\ 0.2 & 8 \\ 0.3 & 12 \\ 0.1 & 9 \end{bmatrix}, \quad
W = \begin{bmatrix} 1 & 2 & 3 \\ 0.4 & 0.5 & 0.6 \end{bmatrix}, \quad
Y = XW = \begin{bmatrix} 4.1 & 5.2 & 6.3 \\ 3.4 & 4.4 & 5.4 \\ 5.1 & 6.6 & 8.1 \\ 3.7 & 4.7 & 5.7 \end{bmatrix}
$$

### 1. 计算 $X$ 的每一列的平均绝对幅度（act_mean）

- 输入通道 0：$\frac{0.1+0.2+0.3+0.1}{4} = 0.175$
- 输入通道 1：$\frac{10+8+12+9}{4} = 9.75$

通道 1 的幅度是通道 0 的 **55.7 倍**，所以输入通道 1 是显著通道。再看 $Y$ 是怎么得到的，发现所有和 $X_{:,1}$ 相乘的是 $W_{1,:}$。

$\Delta Y \approx X \cdot \Delta W$，虽然 $W_{1,:}$ 权重本身很小，但是乘的 $X_{:,1}$ 大，量化误差就会被放大。

### 2. 给关键通道找一个大于 1 的缩放因子

假设 $s_1 = 5$，非显著通道 0 则 $s_0 = 1$（怎么找 $s$，见后文）。

### 3. 等价变换（不影响 $Y$ 的结果）

1. $X' = [X_{:,0}/s_0,\ X_{:,1}/s_1] = \begin{bmatrix} 0.1 & 2 \\ 0.2 & 1.6 \\ 0.3 & 2.4 \\ 0.1 & 1.8 \end{bmatrix}$
2. $W' = \begin{bmatrix} W_{0,:} * s_0 \\ W_{1,:} * s_1 \end{bmatrix} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 2.5 & 3 \end{bmatrix}$

### 4. 对 $W'$ 进行量化

得到 $W'_q$。

### 5. 保存内容

① 缩放后的量化权重 $W'_q$；② 每个输入通道的缩放因子 $s_i$。

在实际使用时，输入的 $X$ 先基于 $s$ 进行缩放得到 $X'$，再和反量化后的 $W' = \text{dquant}(W'_q)$ 进行计算。

## 如何找缩放因子 $s$

AWQ 作者发现，缩放因子 $s$ 与输入 $X$ 的分布密切相关，$X$ 的 act_mean 可以作为初始的缩放因子：

$$s = \text{act\_mean}^{\alpha}$$

$\alpha$ 是一个**超参数**，通过网格搜索确定：在校准数据集上测试多个不同的 $\alpha$，对每个 $\alpha$ 计算量化后的性能指标（比如 PPL）。

## 为何缩放因子要大于 1？

$$
\begin{aligned}
Y &= XW \\
Y_q &= XQ(W) = X \cdot \Delta\text{Round}(W/\Delta) \\
\text{Err}(XQ(W)) &= \Delta \cdot \text{RoundErr}(W/\Delta) \cdot X \\
\text{Err}\big(\tfrac{X}{s}Q(W \cdot s)\big) &= \Delta' \cdot \text{RoundErr}\big(\tfrac{W \cdot s}{\Delta'}\big)\tfrac{X}{s} \\
\frac{\text{缩放后误差}}{\text{原始量化误差}} &= \frac{\Delta'}{\Delta} \cdot \frac{1}{s}
\end{aligned}
$$

其中，$\Delta, \Delta' = \frac{\max(|W|)}{2^{N-1}-1}$ 是量化比例因子。

当 $s > 1$ 且 $\Delta' \approx \Delta$ 时，**缩放后的误差会变小**。

::: tip 与 SmoothQuant 的区别
两者都做"数学等价的缩放变换"，但目标不同：
- [SmoothQuant](./smoothquant.md) 把**激活的离群值**迁移到权重，目标是让**激活**更容易量化（W8A8）；
- AWQ 只缩放**显著通道**，目标是保护**权重的有效分辨率**，让**权重**量化更准（W4A16）。

相关：[量化方法对比](./methods.md#方法对比) · [GPTQ](./gptq.md) · [SmoothQuant](./smoothquant.md)
