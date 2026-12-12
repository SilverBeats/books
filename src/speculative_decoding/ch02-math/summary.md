---
title: 2.8 小结
author: silverbeats
icon: circle-info
---
# 2.8 小结

## 2.8.1 公式清单

这一节要回答一个问题：这一章的公式，哪些必须记住，哪些查一下就行。

**表 2-10　全章公式清单**

| 公式                                                         | 含义                                           | 出处 |
| ------------------------------------------------------------ | ---------------------------------------------- | ---- |
| $p(x_{1:n})=\prod_t p(x_t\mid x_{<t})$                     | 整句概率是逐步条件概率的连乘                   | 2.2  |
| $p_T=\mathrm{softmax}(z/T)$                                | 温度改的是分布本身                             | 2.2  |
| $\mathrm{TV}(p,q)=\frac12\sum_x\lvert p(x)-q(x)\rvert$     | 两个分布放错的质量比例                         | 2.3  |
| $\mathrm{KL}(p\|q)=\sum_x p\log\frac{p}{q}$                | 编码代价，不对称，逐项可为负                   | 2.3  |
| $\mathrm{TV}\le\sqrt{\mathrm{KL}/2}$                       | Pinsker：$\sqrt{\mathrm{KL}/2}$ 是 TV 的上界 | 2.3  |
| $\alpha=\sum_x\min(p,q)=1-\mathrm{TV}$                     | 接受率就是一致程度                             | 2.3  |
| $\min\left(1,\frac{p}{q}\right)$、$p'\propto\max(0,p-q)$ | 拒绝采样的两条规则：削峰、填谷                 | 2.4  |
| $\min(p,q)+(p-q)^+=p$                                      | 无损的全部秘密                                 | 2.4  |
| $\mathbb{E}[L]=\frac{1-\alpha^{\gamma+1}}{1-\alpha}$       | 一轮期望收几个 token                           | 2.5  |
| $S=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(1+c\gamma)}$      | 加速比 = 赚的 ÷ 花的                          | 2.5  |
| $\mathbb{E}[L_{\text{tree}}]=\sum_d\beta_d$                | 树的期望长度按深度概率求和                     | 2.6  |
| $\beta_{d+1}>c$ 才继续                                     | 最优停止是阈值策略                             | 2.7  |

## 2.8.2 三条必须记住的结论

**一、$\alpha=1-\mathrm{TV}(p,q)$。** 接受率不是玄学，它就是两个分布的一致程度。这条式子把「草稿模型好不好」从训练指标（loss、perplexity）拉回到了可直接计算的操作量。想提高加速比，先想办法让草稿的 TV 小，而不是让 loss 小。顺带一提，$\alpha$ 也是唯一一个能在部署前、用一小批数据就估出来的量。

**二、$\mathbb{E}[L]=\frac{1-\alpha^{\gamma+1}}{1-\alpha}$，$S=\frac{\mathbb{E}[L]}{1+c\gamma}$。** 分子有上限 $\frac{1}{1-\alpha}$，所以 $\gamma$ 越长收益越饱和；分母随 $\gamma$ 线性涨，所以存在最优 $\gamma$。$\gamma^\ast$ 随 $\alpha$ 升而升、随 $c$ 升而降[^2]。拿到一篇论文报的加速比，代进这两个式子，能立刻看出它的 $\alpha$ 大概多少、$c$ 有没有藏。

**三、无损 = 输出分布严格等于目标分布。** 不是「看起来差不多」，也不是「评测分数没掉」。它要求同一个采样策略、同一套截断、残差支撑一致这三件事同时成立。任何一条破了，加速比再高也是有损，要在质量评测里交代。

## 2.8.3 下一章

第 3 章把这一章的三个量装进一个坐标系：草稿从哪来（独立小模型、自投机、特征级、检索、无草稿）、候选长成什么形状（链、树、多候选）、验证规则怎么定（严格拒绝采样、typical acceptance、序列级匹配）、草稿器怎么训、什么时候停。五个维度对应本章的五组公式——$\alpha$ 管草稿质量，$\gamma$ 与 $L$ 管形状，$c$ 管成本，$h$ 管停止。

换句话说，第 3 章不是新知识，是把第 2 章的公式当成尺子，去量近千篇论文各自把哪一项调到了什么位置。

如果只带走一句话：投机解码的加速比是一个除法，分子是「猜对了多长」，分母是「猜花了多少」；所有论文的差别，都是在这两个量上做手脚。

**记住这个**：$\alpha$ 由 TV 决定，加速比由 $\alpha$ 与 $c$ 决定，无损由分布是否严格相等决定——三句话，三个可检查的量。

## 参考文献

[^1]: Leviathan et al. *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
    
[^2]: Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318).
