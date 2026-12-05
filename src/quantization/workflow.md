---
title: 量化流程
icon: arrows-split-up-and-left
order: 4
---

# 量化流程

量化的通用步骤：

1. **计算缩放因子**（scale）
2. **比例转换**（把浮点值映射到目标精度区间）
3. **转格式**（FP32 → INT8 / INT4 等）
4. **clamp 兜底**，确保转换后的数值不超过表示范围

::: warning 注意
量化时建议最后 clamp，确保转换为目标精度后不越界。
:::

## 3.1 对称量化（线性量化的特例：零点为 0）

![对称量化示意：原区间 [-10.8, 10.8] → INT8 [-127, 127]，0 落在区间中心](/assets/quantization/symmetric-quant-diagram.png)

![对称量化的 PyTorch 实现](/assets/quantization/symmetric-quant-code.png)

上图例子，原数据的区间是 $[-10.8, 10.8]$。

> **注意左端点不是 -7.59，中心对称要求 0 必须在区间中心。** 缩放到 INT8 $[-127, 127]$——**还是因为 0 必须要在区间中心，所以左端点不是 -128**。

- **计算缩放因子**：
  $$\text{scale} = \frac{\text{目标区间长度}}{\text{原区间长度}} = \frac{127 \times 2}{10.8 \times 2} = 11.759$$
- **比例转换**：
  $$y = x \times \text{scale} = [\text{round}(5.47 \times 11.759) = 64,\ 36,\ -89,\ 0,\ -23,\ -54,\ 127]$$
- **转换格式**：上述比例调整是在 fp32 格式下做的，转为 int8
- **反量化**：$\hat{x} = y / \text{scale}$

::: tip 个人习惯
计算缩放因子有个人习惯：有些人习惯是"原区间长度 / 目标区间长度"，那么在比例转换这步就是 $y = x / \text{scale}$，反量化时就是 $\hat{x} = y \times \text{scale}$。两种写法等价，只要正反一致即可。
:::

## 3.2 非对称量化（仿射量化：仍是线性的，只是零点不为 0）

![非对称量化示意：原区间 [-7.59, 10.8] → INT8 [-128, 127]，需要 zero_point 偏移](/assets/quantization/asymmetric-quant-diagram.png)

![非对称量化的 PyTorch 实现](/assets/quantization/asymmetric-quant-code.png)

对于非对称量化使用**完整的区间长度**。

- **计算缩放因子**：
  $$\text{scale} = \frac{\text{目标实际能够表示的区间长度}}{\text{原数据区间长度}} = \frac{127 - (-128)}{10.8 - (-7.59)} = 13.8662$$
- **比例转换**：
  $$y = \text{round}(x \times \text{scale}) = [76,\ 43,\ -105,\ 0,\ -27,\ -63,\ 150]$$

  可以发现 $y$ 的结果有 150，超出了 int8 范围，这就是非对称量化带来的影响，所以需要下一步计算偏移量。

- **计算 zero_point（偏移量）**：深度学习中 0 很重要，必须要保证原精度的 0 能够准确无误地映射到目标精度的 0。
  $$z = \text{round}(\text{目标精度}_{min} - x_{min} \times \text{scale}) = \text{round}(-128 - (-7.59 \times 13.8662)) = -23$$

  > 特别注意偏移量必须是整数，要 round，目的是确保原值 0 能够精确映射到 zero_point。

- **将 $y$ 进行偏移**：$y = y + z = [53,\ 20,\ -128,\ -23,\ -50,\ -86,\ 127]$

## 对称 vs 非对称

| | 对称量化 | 非对称量化 |
| --- | --- | --- |
| 映射 | $y = \text{round}(x \cdot s)$ | $y = \text{round}(x \cdot s) + z$ |
| 反量化 | $\hat{x} = y / s$ | $\hat{x} = (y - z) / s$ |
| 零点 | 强制为 0 | 由 $z$ 表示 |
| 适用 | 权重等**零均值**分布 | 激活等**偏斜**分布 |
| 代价 | 浪费一半动态范围（数据不对称时） | 多存一个 zero_point |

::: tip 工程实践
权重通常近似零均值 → 用**对称量化**；激活常有明显偏斜且存在离群通道 → 用**非对称量化**或配合 [SmoothQuant](./smoothquant.md) 迁移离群值。
:::

相关：[精度格式](./precision.md) · [NF4 的分组归一化](./nf4.md) · [GGUF 的分组量化](./gguf.md)
