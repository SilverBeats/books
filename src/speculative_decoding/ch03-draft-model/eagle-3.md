---
title: "3.12 EAGLE-3"
author: silverbeats
icon: book
---

# 3.12 EAGLE-3

![图 3-11 EAGLE-3 架构图 =x400](/assets/speculative_decoding/ch03-eagle3-arch.png)

## 3.12.1 动机

EAGLE-1/2 在特征层做自回归草稿，训练时同时约束草稿输出的特征和 token。实验发现，训练数据增加后，特征回归反而成了限制：草稿模型花力气让输出“像目标模型的某一层特征”，而不是让 token 预测更准，因此数据越多，收益越有限[^6]。EAGLE-3 的做法是去掉特征回归，只按 token 预测训练，同时把目标模型的多层信息作为输入保留下来。

## 3.12.2 方法：草稿生成

EAGLE-3 不再只取目标模型的倒数第二层特征，而是从低、中、高三个层级各取一份特征，拼接后经过一个 FC 层压回 hidden size：

$$
g_t=\mathrm{FC}\left([f_t^{low};f_t^{mid};f_t^{high}]\right).
$$

$g_t$ 再与上一步已采样 token 的 embedding 拼接，送入草稿 decoder。草稿 decoder 的输出直接用于下一次 token 预测，不再要求它回归到某一层的目标特征。候选树沿用 EAGLE-2 的动态树：按草稿置信度的路径乘积选节点，再用 tree attention 一次验证。

## 3.12.3 训练

EAGLE-1/2 的训练目标可以写成 token 分类损失加特征回归损失：

$$
\mathcal{L}_{1/2}=\mathcal{L}_{tok}+\lambda\mathcal{L}_{feat}.
$$

EAGLE-3 把这项目标改成只用 token 分类：

$$
\mathcal{L}_{3}=\mathcal{L}_{tok}.
$$

具体改变有两点。第一，**输入换成多层特征**：$g_t=\mathrm{FC}([f_t^{low};f_t^{mid};f_t^{high}])$，让草稿模型直接使用目标模型不同层级的语义，而不是强迫它的输出对齐某一层。第二，**training-time test**：草稿走到第二步以后，草稿 token 还没有被目标模型验证，拿不到目标特征，只能用草稿模型自己上一步的输出特征代替。若训练时始终喂真实特征，模型就没见过这种自生成输入。EAGLE-3 在训练时先正常前向，再把草稿模型自己的输出特征放回输入序列继续训练下一轮，并用 attention mask 控制新输入能看到的上下文，使长草稿中看到自身输出时分布不突变。论文为 EAGLE-3 使用了约 8 倍于 EAGLE 的训练数据，才能充分发挥它的优势。

## 3.12.4 推理

推理时先由目标模型得到多层特征并形成 $g_t$，草稿 decoder 按特征级自回归生成候选树；第二步以后草稿模型使用自己上一步的输出特征（这正是 training-time test 对齐的情况）；最后目标模型用一次 tree attention 验证。论文报告最高 **6.5×**，但这是 HumanEval 单点；贪心解码下各模型在五个任务上的平均加速比约 **4.1–5.5×**，温度升高后整体下降[^6]。

## 3.12.5 代价与边界

- **训练成本更高**：需要更多数据（论文约 8 倍于 EAGLE）和 training-time test，草稿模型要读取目标模型的低、中、高多层特征；
- **目标模型更换或特征层改变**：通常要重新训练草稿模型；
- **验证仍需完整目标模型**：草稿再快，最终也要由目标模型验证；
- **动态树的构造开销**：和 EAGLE-2 一样，需要按上下文扩展和重排候选节点。

## 参考文献

[^6]: Li et al. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*. 2025. [arXiv:2503.01840](https://arxiv.org/abs/2503.01840).
