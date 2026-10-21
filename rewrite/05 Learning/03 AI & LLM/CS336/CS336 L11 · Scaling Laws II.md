---
title: CS336 L11 · Scaling Laws II
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 11
source: B 站 BV1msTD6CE6j P11（cid 39690503922）+ 官方 lecture_11.pdf
description: 超参数跨规模迁移：muP、WSD、学习率与 batch 拟合、优化器比较
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - ScalingLaws
  - AI-Infra
  - 学习笔记
---

# CS336 L11 · Scaling Laws II

> **前置知识**：[[05 Learning/03 AI & LLM/CS336/CS336 L9 · Scaling Laws I|L9 · Scaling Laws I]]（Kaplan / Chinchilla scaling law、IsoFLOP）；了解学习率、batch size、Adam 优化器的基本含义。

> 视频：[B 站 P11](https://www.bilibili.com/video/BV1msTD6CE6j?p=11) · 官方课件：[lecture_11.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L10 · 推理]] · 下一讲：[[CS336 L12 · 评估]]

> [!abstract] 要点
> - 学习率 / batch 两种处理：MiniCPM 用 muP 让最优学习率不随宽度变；DeepSeek 直接对算力拟合 η_opt、B_opt
> - WSD 从 stable 阶段 checkpoint 分叉多个训练长度，数据扫描成本从 n² 降到 n
> - StepFun：loss 对学习率和 batch 是凸的，最优 batch 主要由数据量决定
> - 公平比较优化器要各自调好超参数，并在两个 scaling 轴上看；Muon 的优势随规模变小（1.4× → 1.1×）
> - muP 由「初始化激活 Θ(1)、一步更新后激活变化 Θ(1)」推出，Adam 学习率按 1/fan-in 缩放

## 1. 这节课要解决的问题

术语：**scaling law** 指 loss 随参数量、数据量、算力按幂律变化的经验规律；**超参数**是训练前人为设定、不由梯度学出来的量（学习率、batch size 等）；**FLOPs** 是浮点运算次数，衡量训练算力。

第 9 讲的 scaling law 停在 2022 年的 Chinchilla。这节课问三件事：Chinchilla 的方法在实际训练里好不好用？拟合 scaling law 本身很费算力，能不能省？要不要选特定的架构或参数化方式，让模型更容易 scale？

初始化、优化器、学习率、batch size 都对规模敏感。课件列了近几年公开 scaling 细节的论文：DeepSeek LLM、MiniCPM（清华）、Llama 3、Hunyuan-Large（腾讯）都是 2024，MiniMax-01 是 2025，Kimi K2 课件标 2026。大多来自中国的开源模型团队。讲师说近年论文里 scaling 细节越来越少，他猜是因为 Chinchilla 分析、学习率 scaling 已经是默认会做的事。所以要看细节，得读 2024 年这几篇。

---

## 2. MiniCPM：用 muP 固定学习率，用 WSD 省算力

MiniCPM（2024）是 1 到 2.5B 参数的小模型，发布时比大多数 2B 模型强，能和不少 7B 模型打平（MiniCPM-2.4B 的 MMLU 是 53.46，Llama2-7B 是 44.32）。它现在算不上最强，但论文里 scaling 的做法讲得很细。

### 2.1 muP 配方

问题：学习率随模型规模变化，每个规模都重新调很贵。

课件上的常数：`scale_emb = 12, scale_depth = 1.4, init_std = 0.1, lr = 0.01`

| 操作 | 具体做法 |
| --- | --- |
| Embedding 输出缩放 | embedding 输出乘 `scale_emb` |
| 残差连接缩放 | 每层残差的增量乘 `scale_depth / √num_layers` |
| 矩阵初始化 | 二维参数的初始化 std = `init_std / √(d_m/d_base)`，其他参数初始化为 0.1 |
| 矩阵学习率 | 二维参数的学习率 = 整体学习率 × `1/(d_m/d_base)` |
| LM head 缩放 | 输出 logits 乘 `1/(d_m/d_base)` |

这里每个参数有自己的学习率（参数级学习率），平时不常见，要留意。推导见第 7 节。

### 2.2 Scaling 策略

用 muP 初始化，固定长宽比，整体放大模型。小模型 7 个规模，从 9M（d_m = 320，8 层）到 0.5B（d_m = 1344，24 层），头维度都是 64，d_ff = 2.5 × d_m。实验里最大的模型和最终发布的模型差约 5 倍。最优 batch、学习率、token 与参数比都直接从这些小模型拟合出来。

### 2.3 最优学习率：muP 之后基本不动

0.04B 到 2.1B 五个规模，loss 对学习率的曲线最低点都在 1e-2 附近，最小的模型稍有偏移。这是 muP 起作用的例子：学习率调一次就够了。

### 2.4 最优 batch size：随目标 loss 幂律变化

muP 管得了学习率，管不了 batch size。做法：三个规模（9M、30M、170M）各用多种固定 batch size 训练，对每个 token 数找 loss 最低的 batch size，再仿照 Kaplan 2020 画最优 batch size 对最终 loss 的图：

```
log(BS) = -6.24 · log(L) + 20.91
```

loss 越低，batch 越大，关系是多项式。给定目标 loss 就能反推 batch size，和 Kaplan 的 critical batch size 是同一种分析。

### 2.5 WSD 学习率

问题：Chinchilla 要求每个数据量都从头训，不能拿长训练的中间 checkpoint 当短训练用。cosine 的形状由训练终点决定，训 8M 序列的 run 和训 4M 序列的 run 从一开始学习率就不同，不能接着训。成本从 n 变成 n²。

WSD（Warmup-Stable-Decay）把学习率分成三段，形状是梯形：warmup 用固定步数，和总训练长度无关；stable 阶段保持最大学习率，占训练的大部分；decay 阶段在最后快速降下来，课件图里从 0.02 降到 0.002（最大值的 10%）。

要训更长时，回到 stable 阶段的 checkpoint，继续 stable，再 decay 一次。每次只多付 decay 那一段的成本。

效果：WSD 在 stable 阶段 loss 比 cosine 高，一进 decay 就快速下降，最后和 cosine 持平，有时更低。很多人的经验是 cosine 略好一点，但 WSD 几乎一样好，而且灵活，是现在常用的默认选择。decay 段一般占总训练的 10%–20%，MiniCPM 用 10%。

**算一笔账**：同一个模型，要得到训练到 10N、20N、…、60N token 时的最终 loss，共 6 个点（decay 按 10% 算）。

MiniCPM 的做法：同一个模型，要得到训练到 10N、20N、…、60N token 时的最终 loss，共 6 个点。

```
cosine：学习率曲线依赖终点，每个终点都要从头训一次
  总 token = (10 + 20 + 30 + 40 + 50 + 60) N = 210N

WSD：跑一条 stable 阶段的长训练，每个终点从 checkpoint 分叉，只补一段 decay（约 10%）
  主训练要跑到最后一个分叉点：0.9 × 60N              = 54N
  6 次 decay：0.1 × (10 + 20 + ... + 60) N            = 21N
  总 token                                            = 75N

扫 n 个终点：cosine 成本 ∝ 1 + 2 + ... + n ∝ n²；WSD 成本 ∝ n
```

MiniCPM 论文把这写成 WSD 的扫描成本是 O(mC)（m 个终点、每个终点只多付一段 decay）。

```quiz
单选：用 cosine 调度训练到 60N token，能不能直接拿它在 30N 处的 checkpoint 当作「训练 30N token」的最终 loss？
- [ ] 能，cosine 是平滑曲线，中途 checkpoint 和单独训 30N 一样
- [x] 不能，cosine 的形状由终点决定，30N 处学习率还远没降下来，loss 偏高
- [ ] 不能，因为 cosine 在 30N 处学习率已经降到 0，后面白训了
- [ ] 能，只要把 30N 处的学习率手动乘 0.1 就行
> 单独训 30N 的 cosine run 会在 30N 时把学习率降到底；而 60N 的 run 在 30N 时才走到一半，学习率还很高，loss 没有经过退火，所以比真正的 30N run 高。两个 run 从第一步起学习率就不同，不能互相替代。
> 这正是 WSD 的出发点：stable 阶段学习率恒定，和终点无关，想要哪个长度就从那里分叉补一段 decay。只把学习率突然乘 0.1 不等于跑完一段 decay，也不是 cosine 的做法。
```

### 2.6 Chinchilla 分析

MiniCPM 用 6 个规模（0.04B 到 2B），每个规模从 10N 到 60N 的 checkpoint 各做一次 decay，然后用了 Chinchilla 的方法 1 和方法 3：

- 方法 1（每个算力下的最低 loss 包络线）：code、英文、中文三个数据集上都是比较平滑的直线，数据带来的收益递减不明显
- 方法 3（联合拟合）是他们的主要方法：

```
L(N, D) = 7.54e-2 / N^0.30 + 2.92e-1 / D^0.30 + 0.25        （Ultratext 数据集）
N_opt / D_opt = K² · (C/6)^η，拟合得 K² = 0.01，η = -0.00
C = 1e21 时 D_opt / N_opt = 95.60
```

每个参数约 96 个 token，远高于 Chinchilla 的 20。讲师认为方法 1 和方法 3 是 Chinchilla 三种方法里最不可靠的两种，不确定这个结论是真的，还是拟合有问题。

MiniCPM 要记两点：muP 能让学习率随规模稳定；WSD 是必须掌握的基础学习率调度。

---

## 3. DeepSeek LLM：不用 muP，直接拟合 batch 和学习率

DeepSeek LLM（2024），7B 和 67B 两个模型。策略和 MiniCPM 相反：不做 muP，承认学习率和 batch size 会随规模变，只要变化可预测，就用 scaling law 拟合出来。

### 3.1 网格搜索

先在 1e17 FLOPs（177M FLOPs/token 的模型）和 1e20 FLOPs（2.94B FLOPs/token）下对 batch size 和学习率做网格搜索，发现很宽的范围里 loss 都差不多。然后在多个算力下收集 loss 在最小值 0.25% 以内的点（near-optimal），对算力拟合直线：

```
DeepSeek LLM 拟合结果（C = 非 embedding 训练 FLOPs）：
  η_opt = 0.3118 · C^(-0.1250)
  B_opt = 0.2920 · C^(0.3271)          （B 以 token 计）

C = 1e24：
  η_opt = 0.3118 × 10^(-3)          = 3.1e-4
  B_opt = 0.2920 × 10^(24 × 0.3271) = 0.2920 × 10^7.85 ≈ 2.07e7 ≈ 20.7M token

对照课件图上的 67B 模型（2T token，C 略低于 1e24）：η = 3.2e-4，B = 19.7M
算力 ×10：η × 10^(-0.125) ≈ ×0.75，B × 10^(0.3271) ≈ ×2.12    → 算力越大，batch 越大，学习率越小
```

StepFun 论文的表格里把学习率系数引成 0.3188，DeepSeek 原文是 0.3118。

两个大模型（都是 2T token）按公式取值：7B（MHA）batch 9.2M、学习率 4.2e-4；67B（GQA）batch 19.7M、学习率 3.2e-4。

讲师的评价：batch size 的拟合像一条直线，学习率的拟合不太可信。网格如果没放对位置，量化误差很大，拟合出来的直线有点随意。但模型训出来是好的。

**课堂问答**

- 同一个训练 FLOPs 下，为什么最优学习率的点分布这么宽？讲师认为是因为同一算力下模型大小不同。

### 3.2 学习率调度：多阶段版的 WSD

warmup 2000 步到最大学习率，处理完 80% token 降到最大值的 31.6%，90% 时再降到 10%。也就是 80% + 10% + 10% 三段，两次下降，表现和 cosine 差不多（也试过 70/15/15、60/20/20）。讲师说不清楚为什么用两段 decay，这个做法后来也没流行。

### 3.3 Chinchilla 方法 2（IsoFLOP）

1e17 到 3e20 共 8 个算力预算，每个预算下画 loss 对模型大小的曲线，找最低点，再对算力拟合。外推到 67B 模型：C = 4.5e23 FLOPs 时，M = 4.3e11 FLOPs/token（非 embedding），D = 1.04e12 token。

最后一步：用小模型的 loss 对算力拟合幂律，外推到 7B 和 67B，预测的验证集 bits-per-byte 和实际结果很接近。讲师说这张图是整个 scaling law 研究要达到的目标：在小算力上训一批模型，画出幂律，外推到大模型也基本准。

小结：处理敏感超参数有两条路，一是让它们不随规模变（MiniCPM），二是拟合它们的 scaling law 然后照着用（DeepSeek）。

```quiz
单选：按 DeepSeek 的公式，训练算力从 C 放大到 100C，最优学习率和最优 batch size 大约怎么变？
- [ ] 学习率 ×0.75，batch ×2.12
- [x] 学习率 ×0.56，batch ×4.5
- [ ] 学习率 ×0.01，batch ×100
- [ ] 学习率不变，batch ×4.5
> 学习率 ∝ `C^(-0.125)`，算力 ×100 就是 `100^(-0.125) = 10^(-0.25) ≈ 0.56`；batch ∝ `C^0.3271`，`100^0.3271 = 10^0.654 ≈ 4.5`。也可以用 ×10 的结果平方：`0.75^2 ≈ 0.56`，`2.12^2 ≈ 4.5`。
> ×0.75 和 ×2.12 是算力 ×10 的结果；×0.01 和 ×100 是把指数当成 1；学习率不变是 muP 想达到的效果，DeepSeek 没用 muP，学习率会随算力下降。
```

---

## 4. 其他近期模型的 scaling 做法

| 模型 | 做了什么 | 关键数字 |
| --- | --- | --- |
| Qwen 2.5 | 对学习率和 batch size 做 scaling law，dense 和 MoE 都做 | dense 44M 到 14B，MoE 44M 到 1B 激活参数，数据 0.8B 到 600B token |
| Qwen 3 | 沿用 Qwen 2.5 的方法 | 课件没给数字 |
| Kimi K2 | 稀疏度（总专家数 / 激活专家数）的 scaling law | 同样验证 loss 1.5 时，稀疏度 48 比 8、16、32 分别省 1.69×、1.39×、1.15× FLOPs；最后选稀疏度 48（384 个专家激活 8 个） |
| Hunyuan-Large | MoE 的 IsoFLOP，找最优激活参数数 | 数据 : 激活参数 ≈ 96 : 1 |
| Llama 3 | IsoFLOP（6e18 到 1e22 FLOPs）；再用 S 型曲线把 loss 映射到下游准确率，405B 的预测和实际接近 | token : 参数 ≈ 39 : 1 |
| MiniMax-01 | 架构的 scaling law + Chinchilla 方法 1；三种注意力 loss 和所需模型大小都差不多，所以选了混合架构 | 比较 softmax attention、lightning attention（线性注意力）、混合版，70M 到 7B |

**两种配方的对比**

| | DeepSeek | MiniCPM |
| --- | --- | --- |
| Transformer 超参数 | 假设大多数不随规模变 | 用 muP 让它们和学习率不随规模变 |
| batch / 学习率 | 做 scaling 分析，拟合最优值 | 学习率固定；batch 对 loss 拟合 |
| 模型大小 | IsoFLOP（方法 2） | 方法 1 + 方法 3（曲线拟合） |
| 学习率调度 | 分段线性，让 Chinchilla 分析变便宜 | WSD，同样目的 |

```quiz
多选：关于 MiniCPM 和 DeepSeek 两种 scaling 配方，下面哪些说法正确？
- [x] DeepSeek 不用 muP，承认学习率和 batch 会随规模变，直接对算力拟合最优值
- [x] MiniCPM 用 muP 固定学习率，但 batch size 仍要单独对 loss 拟合
- [x] 两家都选了一种能复用中途 checkpoint 的学习率调度，让 Chinchilla 扫描变便宜
- [ ] MiniCPM 用了 muP，所以 batch size 也不用调，小模型的值直接搬到大模型
> DeepSeek 的路线是「让变化可预测」，用 near-optimal 点对算力拟合 η_opt 和 B_opt；MiniCPM 的路线是「让它不变」，用 muP 让最优学习率随宽度稳定。两家分别用多阶段 WSD 和 WSD，都是为了从 checkpoint 分叉省算力。
> muP 只管宽度和学习率，不管 batch size，所以 MiniCPM 另外拟合了 `log(BS) = -6.24 · log(L) + 20.91`。
```

**课堂问答**

- 这些都是预训练的做法，考虑后训练会有什么变化？讲师说这是开放问题，还没有好方法把后训练纳入 scaling。有些工作研究预训练数据的覆盖度和多样性能不能预测后训练效果，但还很早期。

---

## 5. StepFun：学习率和 batch size 怎么随规模变

问题：沿着 DeepSeek / Qwen 的路线，学习率和 batch size 应该写成哪些变量的函数？各家的说法不一样。

StepFun 的论文 *Predictable Scale: Part I, Step Law*（StepFun、复旦、西安交大）整理了各家的公式：

| 名称 | 学习率 | batch size |
| --- | --- | --- |
| OpenAI（Kaplan） | 3.239e-3 − 1.395e-4 · log(N) | 2e18 · L^(-4.76190) |
| DeepSeek | 0.3188 · C^(-0.1250) | 0.2920 · C^(0.3271) |
| MiniCPM | — | 2e18 / L^6.24 |
| Step Law（本文） | 1.79 · N^(-0.713) · D^(0.307) | 0.58 · D^(0.571) |

输入变量都不一样：OpenAI 用最终 loss，DeepSeek 用算力，StepFun 用参数数和数据量。讲师提醒这些公式都比较脆弱，最后一行也别当成定论，值得学的是实验现象。

**做法**：和 DeepSeek 一样纯靠实验，在学习率和 batch size 上做高分辨率网格，覆盖一批模型大小和数据量，把小模型的超参数空间扫满。

**观察 1：loss 对学习率和 batch size 都是凸的。** 固定其中一个，另一个方向上的曲线平滑、只有一个最低点。所以最优值能干净地找出来，搜索也不怕跑偏。

**观察 2：scaling 趋势**

- 最优 batch size 基本只取决于数据量 D，不同大小的模型落在同一条线上
- 最优学习率：模型越大越小；数据越多反而越大。讲师说后一点有点反直觉，可能不稳，InternLM 的 scaling law 论文（Zhou 等，2026）指出换成 WSD 后这个趋势可能不成立

代入 N = 1B、D = 100B token：η = 1.79 × (1e9)^(-0.713) × (1e11)^(0.307) ≈ 1.6e-3，B = 0.58 × (1e11)^(0.571) ≈ 1.1e6 token。

结论：batch size 随数据量按 `D^0.571` 增长（口头常说「大约是平方根」）；学习率随 D 增大、随 N 减小。在 Chinchilla 式的配比下 N 和 D 都随算力增长，两者一合并，学习率随算力下降，batch 随算力上升，和 DeepSeek 的结论方向一致，只是指数不同。

**观察 3：鲁棒性**

- 换成 MoE（不同稀疏度），Step Law 预测的点仍然接近全局最低点，只要控制好激活参数数
- 换训练数据（双语、加代码、以代码为主），最优点会移一些。说明公式里的具体数值和数据有关

讲师补充：学习率本身相当鲁棒，1e-3 到 1e-4 一般是不错的起点。

**课堂问答**

- 应该直接用现成的 scaling law，还是自己做网格搜索？讲师说看算力和精度要求。如果自己的算力范围接近他们做实验的范围，这些公式是很好的默认值。如果架构有差别（比如很大的 weight decay），就要重新调。scaling law 看起来是科学，本质上还依赖判断：是否相信别人的实验设置和自己的足够像，结论能迁移过来。

```quiz
多选：根据 StepFun 的实验，下面哪些说法正确？
- [x] 固定 batch size 时，loss 对学习率的曲线只有一个最低点（凸的）
- [x] 最优 batch size 基本只由数据量 D 决定，不同大小的模型落在同一条线上
- [x] 按 Step Law 的公式，模型越大最优学习率越小
- [ ] 最优 batch size 主要由模型参数量 N 决定
- [ ] Step Law 的系数和数据无关，换成以代码为主的数据也能直接用
> StepFun 发现 loss 在学习率和 batch 两个方向上都是凸的，所以最优值好找；batch 公式 `0.58 · D^0.571` 里只有 D；学习率公式里 N 的指数是 -0.713，N 越大学习率越小。
> batch 和 N 基本无关，这是这篇论文的主要发现之一；换训练数据（双语、加代码）时最优点会移动，说明具体数值和数据有关，不能当成通用常数。
```

---

## 6. 优化器与规模

问题：小规模上效果很好的优化器，到大规模还有效吗？

NanoGPT speedrun（8×H100，小模型，比谁最快达到目标验证 loss）上，Muon 明显比 Adam 快，每步时间差不多：Adam 139 ms/step，Muon 142 ms/step。问题是这个优势能不能保持到大规模。

下面几页来自 Kaiyue Wen、David Hall、Tengyu Ma、Percy Liang（Stanford）的 *Fantastic Pretraining Optimizers and Where to Find Them*。

### 问题 1：基线没调好

130M 模型上，AdamW 学习率 6e-4 和 8e-3 的差别相当于 2 倍速度，基线学习率没调好，新方法就会显得很强。weight decay 也一样：Lion 的最优值约 0.6，AdamW 约 0.1，用同一个值比，结论会偏。不同优化器需要不同的超参数，最优超参数的 scaling 方式也可能不同。

### 问题 2：优势随规模变小

两个轴都要检查。算力轴（固定 8 倍 Chinchilla 比例，放大模型）：Muon、Soap 相对 AdamW 的加速比在 130M 约 1.4×，到 1.2B 降到约 1.1×。Chinchilla 比例轴（token / 参数）：520M 模型上比例从 1 到 8，矩阵优化器一直比标量优化器好，差距基本稳定。

讲师强调第二个轴经常被忽略：有些算法在过参数化（数据相对少）时好用，比如带隐式正则化；有些在每个参数分到很多数据时好用。做算法研究时，算力和 Chinchilla 比例都要检查，它们经常是影响结论的混杂因素。

### 问题 2.5：看起来好的 scaling 也会崩

来自 Will Held 在 Marin 项目的实验（Cautious AdamC + 学习率按 batch size 的平方根缩放）：IsoFLOP 拟合在 3e18 到 3e20 很漂亮，外推到 1e21 差 0.8%，1e22 差 2.5%，1e23 直接发散。后来改了参数化方式和优化器才在多个数量级上稳定。因为是博客不是论文，失败的结果也发了出来。讲师的意思：做 scaling 实验不容易，经常遇到这种不知道哪里出错的情况。

### Muon

```
输入：学习率 η，动量 μ
B_0 ← 0
for t = 1, 2, ...:
    G_t ← ∇θ L_t(θ_{t-1})          # 算梯度
    B_t ← μ · B_{t-1} + G_t          # 动量
    O_t ← NewtonSchulz5(B_t)         # 近似正交化（和普通动量 SGD 的唯一区别）
    θ_t ← θ_{t-1} − η · O_t
```

- 出发点：普通优化器把所有参数当成一样的标量，但 RMSNorm 的参数是向量，attention 和 MLP 的参数是矩阵，矩阵有奇异值可以处理
- 正交化：`B_t = U S Vᵀ → U Vᵀ`，所有奇异值（矩阵在各个方向上的放大倍数）设成 1。动量矩阵通常是「少数方向奇异值很大、其余很小」，正交化后小方向也得到同样大小的更新。Adam 让每个坐标的更新大小差不多，Muon 让每个方向（谱范数意义下）的更新大小差不多
- 只对矩阵参数用，向量参数仍用 AdamW 之类。Newton-Schulz 只用矩阵乘法迭代 5 次，不做真正的 SVD，所以在 GPU 上快

Newton-Schulz 的思路：对奇异值做一个奇多项式 `f(s) = a·s + b·s³ + c·s⁵`，反复迭代会把 (0, 1] 里的奇异值都推向 1，而奇异向量 U、V 不变。只要先把矩阵除以 Frobenius 范数（保证奇异值 ≤ 1），每一步都只有矩阵乘法：

```python
def newton_schulz5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315   # 系数选来让小奇异值也快速升到 1 附近
    X = G / (G.norm() + eps)            # 奇异值缩到 ≤ 1，迭代才收敛
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X   # 等价于对每个奇异值做 f(s)
    return X                            # ≈ U Vᵀ，奇异值约在 0.7–1.2 之间，不追求精确等于 1
```

讲师讲的经过：Muon 在 NanoGPT speedrun 上很强，上面的研究又发现优势随规模变小，他当时以为不会有人花大算力用它做完整预训练。后来 Kimi K2 整个用 Muon 训练，加了一些防止发散的处理，模型很好。它比 Adam 好多少在那个规模上不清楚（没有对照实验），但至少可行。大规模上的效果很难测，但从小规模实验出发、再迁移到大模型，一直是这个领域的研究方式。

**课堂问答**

- Muon 在 GPU 上快吗？SVD 在 GPU 上不快，但 Muon 用的是 Newton-Schulz，只做有限次矩阵乘法。把矩阵参数单独看、正交化、用 Newton-Schulz 高效实现，三点都重要。
- 所有参数共享超参数合理吗？讲师提到 Jeremy Bernstein 的观点：每一层应该有自己的学习率，甚至自己的优化器。推到头就是每个参数用不同的优化器，但那样每个参数又多两个超参数要调。
- 只调学习率和 batch size，不担心它们和其他超参数有交互吗？交互确实存在，但组合数是指数级的，不可能全扫。通常网格扫最敏感的（学习率最重要），其他的如 weight decay 事后单独调到局部最优。

```quiz
单选：Adam 和 Muon 各自让什么东西的更新大小「差不多」？
- [ ] 两者都让每个坐标的更新大小差不多，Muon 只是多了动量
- [x] Adam 让每个坐标的更新大小差不多；Muon 把动量矩阵的奇异值都设成 1，让每个方向的更新大小差不多
- [ ] Adam 让每个方向的更新大小差不多；Muon 让每个坐标的更新大小差不多
- [ ] Muon 对所有参数（包括 RMSNorm 的向量参数）做 SVD，让每个参数的更新完全一样
> Adam 按每个坐标的二阶矩归一化，是逐坐标的；Muon 把 `B = USVᵀ` 换成 `UVᵀ`，所有奇异值变成 1，是在谱的意义下让每个方向的步长一样。
> Muon 和动量 SGD 的区别就在正交化这一步，不只是「加了动量」；它只用于矩阵参数，向量参数没有奇异值，仍用 AdamW；而且它用 Newton-Schulz 迭代近似，不做真正的 SVD。
```

---

## 7. muP 深入

问题：muP 声称宽度变化时最优学习率不变。它是怎么推出来的，实际管不管用？允许按模型大小改的东西：逐层的初始化、逐参数的学习率，有时还有残差连接的缩放。

### 7.1 证据：CerebrasGPT

Cerebras 按 Chinchilla 配方训了 0.1B 到 13B 的模型。μP 版本先在 40M 模型上调超参数，再迁移到 2.7B。结果：μP 版本的 loss 和 scaling law 的偏差很小且稳定，标准参数化版本的偏差上下波动大。

### 7.2 两个条件

推荐阅读：Greg Yang、James Simon、Jeremy Bernstein 的 *A Spectral Condition for Feature Learning*（课件说这篇最好懂）。网络宽度 n_l 变大时：

- **A1**：初始化时，每个激活值保持 Θ(1)
- **A2**：一步梯度更新后，激活值的变化保持 Θ(1)。这就是 feature learning：参数更新后特征有实际变化。对比 NTK 极限，宽度趋于无穷时激活变化会消失，muP 不要这种情况

注意：单个激活是 Θ(1)，则整个激活向量的范数是 Θ(√n_l)。

### 7.3 推导 A1（初始化）

```
设定：深度线性网络 h_l = W_l h_{l-1}，W_l ~ N(0, σ² I)，形状 n_l × n_{l-1}
随机矩阵集中性：‖W_l‖_* → σ(√n_{l-1} + √n_l)         （‖·‖_* = 算子范数）
近似：‖h_l‖_2 ≈ ‖W_l‖_* · ‖h_{l-1}‖_2                 （其实是上界，最坏情况推导）

选 σ = (√n_l / √n_{l-1}) · (√n_l + √n_{l-1})^(-1) = Θ( (1/√n_{l-1}) · min(1, √(n_l/n_{l-1})) )

归纳假设：‖h_{l-1}‖_2 = Θ(√n_{l-1})
代入 σ：  ‖W_l‖_* → σ(√n_{l-1} + √n_l) = √n_l / √n_{l-1}
所以：    ‖h_l‖_2 ≈ (√n_l / √n_{l-1}) · √n_{l-1} = √n_l + o(√n_l)   ✓ 每层激活都是 √(本层宽度)
```

### 7.4 推导 A2（学习率）

第一步：求权重更新需要多大。

```
SGD、单个样本：ΔW_l = −η_l · ∇_{h_l}ℓ · h_{l-1}ᵀ      （反向传播给出秩 1 外积）
秩 1，所以：   ‖ΔW_l h_{l-1}‖_2 = ‖ΔW_l‖_* · ‖h_{l-1}‖_2

激活的变化：Δh_l = W_l Δh_{l-1} + ΔW_l (h_{l-1} + Δh_{l-1})
要求：每一项都是 Θ(√n_l)（假设主项之间不抵消）
  W_l Δh_{l-1}  = Θ(√n_l)                  归纳假设 + A1 的论证，自动满足
  ΔW_l h_{l-1}  = ‖ΔW_l‖_* · √n_{l-1}      令它 = √n_l  ⇒  ‖ΔW_l‖_* = Θ(√n_l / √n_{l-1})
  ΔW_l Δh_{l-1} = O(‖ΔW_l‖_* · √n_{l-1})   量级同上
```

第二步：再加一个假设，一步更新后 loss 的变化也是 Θ(1)（讲师说这是他最不情愿接受的假设），求学习率。

```
Δℓ ≈ ⟨ΔW_l, ∇_{W_l}ℓ⟩ = Θ(‖ΔW_l‖_F · ‖∇_{W_l}ℓ‖_F) = Θ(‖ΔW_l‖_* · ‖∇_{W_l}ℓ‖_*)   （秩 1，F 范数 = 算子范数）
代入 Δℓ = Θ(1)，‖ΔW_l‖_* = Θ(√n_l / √n_{l-1})
  ⇒ ‖∇_{W_l}ℓ‖_* = Θ(√n_{l-1} / √n_l)
SGD：ΔW_l = −η_l ∇_{W_l}ℓ
  ⇒ η_l = ‖ΔW_l‖_* / ‖∇_{W_l}ℓ‖_* = (√n_l/√n_{l-1}) / (√n_{l-1}/√n_l) = n_l / n_{l-1}
Adam：结果是 η_l = Θ(1/n_{l-1})（Adam 的更新被逐坐标归一化，量级不再随梯度大小变，推导略）
```

### 7.5 小结：muP 和标准参数化的区别

宽度放大 4 倍时的对照（隐藏层 fan-in = fan-out = n，即 n_l = n_{l-1}）：

```
                    初始化标准差                            学习率
标准参数化 SP       1/√n_{l-1}                              Θ(1)，不随宽度变
muP                (1/√n_{l-1}) · min(1, √(n_l/n_{l-1}))    SGD：n_l / n_{l-1}；Adam：1 / n_{l-1}

宽度 n → 4n：
  初始化：两种都是 1/√n → 1/√(4n)，标准差 ×1/2
  学习率（Adam）：SP 不变；muP 1/n → 1/(4n)，×1/4
```

换成 MiniCPM 的写法（d_m/d_base = 宽度相对基准模型的倍数 = 4）：矩阵初始化 std = 0.1/√4 = 0.05，矩阵学习率 = 0.01/4 = 0.0025，输出 logits 乘 1/4。目标是小宽度上调好的学习率，换到大宽度后仍然最优。

区别只有两处：Adam 的学习率要按 fan-in 缩小；fan-out < fan-in 时初始化不同。fan-in 大的层学习率小，得到的是逐层自适应的学习率。

讲师说推导本身也值得学：先对网络取宽度趋于无穷的极限，假设某些量不变，再加额外假设，由此推出超参数必须满足的缩放关系。这和常见的 CS / ML 思路很不一样，是物理学家的做法。

### 7.6 muP 实测：哪些东西会破坏它

来源：Lucas Dax Lingle 的 *A Large-Scale Exploration of μ-Transfer*。它给出 Transformer 各类参数的 muP 规则（M = 宽度）：embedding 的初始化方差和 Adam 学习率都是 1，不随宽度变；attention 和 MLP 矩阵的 Adam 学习率按 1/M 缩放；输出层（softmax 前的线性层）初始化方差是 1/M²；attention 的缩放用 1/D 代替常见的 1/√D。

**基线能迁移**：宽度 128、512、2048（每次宽 4 倍、参数多 16 倍），最优 base LR 都是 2^-6。

| 改动 | 能否迁移 | 说明 |
| --- | --- | --- |
| SwiGLU、squared ReLU、batch size 大小、零初始化等初始化变体、projection bias | 基本能 | 理论上不严格符合 muP，实际不影响 |
| RMSNorm 可学习 gain | 不能 | 最优学习率随宽度变；但去掉 gain 几乎不损失效果 |
| Lion（只用梯度符号） | 不能 | 宽度 2048 时大学习率直接发散，loss 10.377 |
| 强 weight decay（0.1，解耦） | 不能 | 课件说这可能是唯一显著的失败 |

**muP 有用吗？** 标准参数化下最优学习率随宽度明显移动（128 → 2^-6，512 → 2^-8，2048 → 2^-10），大学习率还会发散。muP 下扩到 10B（宽度 8192），最优 base LR 仍是 2^-6。目前的证据是 muP 更容易调。讲师说它是控制超参数随规模漂移的工具之一，拟合 scaling law 也是一种，问题还没有彻底解决。

```quiz
单选：用 muP + Adam，把隐藏层宽度从 512 放大到 2048。下面哪个说法正确？
- [ ] base LR 不变，所以每个矩阵参数实际用的学习率也完全不变
- [x] base LR 仍是同一个值，但 attention / MLP 矩阵的实际学习率 ×1/4，初始化标准差 ×1/2
- [ ] base LR 要从 2^-6 改成 2^-8，和标准参数化一样重新调
- [ ] 矩阵学习率 ×4，因为宽度变成了 4 倍
> muP 改的是参数化：Adam 下矩阵学习率按 `1/fan-in` 缩放，fan-in 变 4 倍，学习率变 1/4；初始化 std 是 `1/√fan-in`，变 1/2。在这套缩放下，最优的 base LR 不随宽度变，所以只需在小模型上调一次。
> 「学习率不变」指的是 base LR，不是每个参数的实际学习率；最优学习率随宽度从 2^-6 移到 2^-8、2^-10 是标准参数化的现象；学习率随宽度变大而变小，不是变大。
```

---

## 8. 总结：实际 scaling 的难点和办法

三个难点对应三个办法：架构超参数（宽度等）假设稳定或用 muP；学习率和 batch 在小规模搜最优值，然后固定或拟合 scaling 再预测；完整 Chinchilla 扫描太贵，用 WSD 这类学习率调度。

讲师的收尾：人们确实用 scaling law 选架构、选优化器、选超参数，但未知因素比画一条线多得多，外推能不能一直成立并不确定，需要判断。

---

## 易错点

- WSD 在 stable 阶段 loss 比 cosine 高，不代表它差，要看 decay 之后的结果
- muP 不是所有学习率都不变：每类参数有自己的缩放规则，不变的是 base LR；它也只管宽度，不管深度和 batch size
- 不同论文的 scaling 公式输入变量不同（loss、算力、N 和 D），不能混着代入
- token / 参数比各家差别很大：Chinchilla 20 : 1，Llama 3 的 IsoFLOP 39 : 1，MiniCPM 方法 3 拟合出 96 : 1（方法 3 本身可靠性存疑）

## 自测题

> [!question]- 做 10N 到 60N 共 6 个终点的数据量扫描，cosine 和 WSD 各要多少 token？为什么是 n² 对 n？
> cosine 的学习率曲线依赖终点，每个终点都要从头训：(10 + 20 + … + 60)N = 210N。WSD 跑一条 stable 长训练，从 checkpoint 分叉，每个终点只补约 10% 的 decay：主训练 0.9 × 60N = 54N，加 6 次 decay 0.1 × 210N = 21N，共约 75N。扫 n 个终点时 cosine 成本 ∝ 1 + 2 + … + n ∝ n²，WSD ∝ n。

> [!question]- 用 DeepSeek 公式算 C = 1e24 FLOPs 时的最优学习率和 batch size。
> η_opt = 0.3118 · C^(-0.125) = 0.3118 × 10^(-3) ≈ 3.1e-4；B_opt = 0.2920 · C^0.3271 = 0.2920 × 10^7.85 ≈ 2.07e7 ≈ 20.7M token。算力 ×10 时学习率 ×0.75、batch ×2.12。

> [!question]- muP 的 A1、A2 两个条件是什么？由 A1 推出的初始化标准差是什么形式？
> A1：初始化时每个激活值保持 Θ(1)；A2：一步梯度更新后激活值的变化保持 Θ(1)（feature learning）。由随机矩阵集中性 ‖W_l‖_* → σ(√n_{l-1} + √n_l)，要让 ‖h_l‖_2 = Θ(√n_l)，取 σ = Θ((1/√n_{l-1}) · min(1, √(n_l/n_{l-1})))。

> [!question]- 从 ΔW 是秩 1 外积出发，怎样推出 SGD 下 η_l = n_l / n_{l-1}？
> 单样本 SGD 的 ΔW_l = −η_l · ∇_{h_l}ℓ · h_{l-1}ᵀ 是秩 1，所以 ‖ΔW_l h_{l-1}‖_2 = ‖ΔW_l‖_* · ‖h_{l-1}‖_2。要求它是 Θ(√n_l)，得 ‖ΔW_l‖_* = Θ(√n_l/√n_{l-1})。再假设一步更新后 Δℓ = Θ(1)，由 Δℓ ≈ ‖ΔW_l‖_* · ‖∇_{W_l}ℓ‖_* 得 ‖∇_{W_l}ℓ‖_* = Θ(√n_{l-1}/√n_l)。于是 η_l = ‖ΔW_l‖_* / ‖∇_{W_l}ℓ‖_* = n_l / n_{l-1}。

> [!question]- Muon 的算法和动量 SGD 唯一不同的是哪一行？为什么只用在矩阵参数上？
> 不同的一行是 O_t ← NewtonSchulz5(B_t)：对动量矩阵做近似正交化，B = USVᵀ → UVᵀ，所有奇异值设成 1。奇异值只有矩阵才有，所以只用于 attention、MLP 的矩阵参数；RMSNorm 这类向量参数仍用 AdamW。Newton-Schulz 只用 5 次矩阵乘法迭代，不做真正的 SVD，所以在 GPU 上快。

> [!question]- 公平比较优化器要控制哪两件事？
> 一是给每个优化器各自调好超参数（学习率、weight decay），否则基线没调好会让新方法显得很强，例如 130M 模型上 AdamW 学习率调错就差 2 倍速度；二是在算力和 Chinchilla 比例（token / 参数）两个 scaling 轴上都检查，例如 Muon、Soap 相对 AdamW 的加速比从 130M 的约 1.4× 降到 1.2B 的约 1.1×。

> [!question]- 哪三种改动会破坏 muP 的学习率迁移？
> RMSNorm 的可学习 gain（最优学习率随宽度变）、Lion 优化器（宽度 2048 时大学习率直接发散）、强 weight decay（0.1，解耦）。
