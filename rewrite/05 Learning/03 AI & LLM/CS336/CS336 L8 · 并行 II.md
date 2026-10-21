---
title: CS336 L8 · 并行 II
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 8
description: ZeRO/FSDP、流水线调度、张量与序列并行、专家并行及其组合
source: B 站 BV1msTD6CE6j P8（cid 39690440202）+ 官方 lecture_08.pdf
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - Distributed
  - AI-Infra
  - 学习笔记
---

# CS336 L8 · 并行 II

> **前置知识**：集体通信（all-reduce、reduce-scatter、all-gather）和 DDP / TP / PP 的基本实现，见 [[05 Learning/03 AI & LLM/CS336/CS336 L7 · 并行 I|L7]]；训练内存的组成（参数、梯度、优化器状态、激活），见 [[05 Learning/03 AI & LLM/CS336/CS336 L2 · PyTorch 与资源核算|L2]]。

> 视频：[B 站 P8](https://www.bilibili.com/video/BV1msTD6CE6j?p=8) · 官方课件：[lecture_08.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L7 · 并行 I]] · 下一讲：[[CS336 L9 · Scaling Laws I]]

> [!abstract] 要点
> - ZeRO-1 / 2 / 3 依次切优化器状态、梯度、参数；ZeRO-1/2 通信仍是 2 × 参数量，FSDP 是 3 × 且靠重叠几乎不降速
> - 流水线 bubble 比例 = (n_stages − 1) / n_micro；张量并行的 f / g 前向反向互换
> - 每层激活内存 sbh(34 + 5as/h)，TP + SP + 选择性重算降到 sbh · 34/t
> - 组合规则：TP / EP 到 8，跨机器用 PP 或 ZeRO-3，放得下后剩下全给 DP；Llama 3 405B 为例

本讲讲训练大模型实际用的几种并行、各自的代价，以及真实训练怎样把它们组合起来（3D / 4D 并行）。

## 0. 三道题

### 题 1：8 张 A100 80G，用 ZeRO 各个 stage，最大能放下多大的模型？

课件设定：除 master weights 以外全部用 bf16，每个参数 12 字节。

```
每个参数 12 字节 = 2（bf16 参数）+ 2（bf16 梯度）+ 4（fp32 master weights）+ 2 + 2（bf16 Adam 一阶、二阶矩）
优化器状态 = 4 + 2 + 2 = 8 字节；单卡显存 80e9 字节；GPU 数 N = 8

Baseline（每张卡全存）：  12 字节/参数           → 80e9 / 12   ≈ 6.66B
ZeRO-1（切优化器状态）：  2 + 2 + 8/8 = 5        → 80e9 / 5    = 16B
ZeRO-2（再切梯度）：      2 + (2 + 8)/8 = 3.25   → 80e9 / 3.25 ≈ 24.62B
ZeRO-3（参数也切）：      12/8 = 1.5             → 80e9 / 1.5  ≈ 53.33B
```

没算激活值。ZeRO-3 的 53.33B = 8 × 80e9 / 12，即 8 张卡的显存总和除以 12，只有这一档随卡数线性增长。

### 题 2：流水线并行 4 个 stage，micro-batch 要切多少份，bubble 才能压到 10% 以下？

```
bubble 时间 / 有用计算时间 = (n_stages − 1) / n_micro

课件的图：4 个 stage，4 个 micro-batch → (4 − 1) / 4 = 0.75
要 ≤ 10%：(4 − 1) / n_micro ≤ 0.1      → n_micro ≥ 30
```

流水线要靠大 batch 才能盖住空闲时间。batch size 是一种会被用掉的资源，数据并行和流水线并行都要用它。

### 题 3：一层 Transformer 的激活内存，用 TP + SP + 选择性重算后是多少？

符号：s = 序列长度，b = micro-batch 大小，h = 隐藏维度，a = 注意力头数，t = 张量并行大小（Korthikanti et al. 2022）。

```
不并行：                          sbh(34 + 5as/h)
张量并行（t 路）：                 sbh(10 + 24/t + 5as/(ht))   ← 10 这部分不随 t 变小
    10 = LayerNorm 4 + Dropout 2 + attention 和 MLP 的输入 4
张量并行 + 序列并行：              sbh(34/t + 5as/(ht))        ← 序列并行沿序列轴切掉了 10
张量并行 + 选择性重算：            sbh(10 + 24/t)              ← 5as/h 是 attention 的平方项，重算掉
张量并行 + 序列并行 + 选择性重算：  sbh · 34/t                  ← 完全随 t 线性下降
```

sbh · 34/t 是正常训练时激活内存的下限。估算模型能不能放进 GPU：激活至少留这么多，再加参数、梯度、优化器状态。

---

## 1. 为什么要多卡多机

新的计算单元是整个数据中心，目标是内存和计算都随 GPU 数线性扩展。单卡有两个瓶颈：**计算**（最快的超算有 exaFLOPS 级算力，单 GPU 远达不到）和**内存**（模型太大，单 GPU 放不下，要切开）。两者都靠多机多卡解决。

这一讲最重要的区分是**节点内**和**节点间**：节点内是 NVLink 这类高速互联，可以做通信量大的操作；节点间走网络，慢，必须选通信量小的方法。这一讲不讨论怎么发包，所有通信都在集合通信原语的层面计算：这一步做一次 all-reduce，那一步做一次 all-gather，各传多少数据。

---

## 2. 集合通信回顾：all-reduce = reduce-scatter + all-gather

六种原语上一讲讲过：broadcast、reduce、all-reduce、all-gather、reduce-scatter、all-to-all。这一讲反复用一个等价关系：

```
all-reduce  =  reduce-scatter  +  all-gather
```

带宽受限时两边成本一样，而且已经是能做到的最好。后面 ZeRO 能省内存又不加通信，靠的就是它。

**课堂问答**：为什么专门强调这种分解？all-reduce 还有别的分解方式，这一种在后面的算法里有用。

---

## 3. 硬件：TPU 和 GPU 的网络设计

问题：不同厂商的网络拓扑不同，决定了他们偏好哪种并行。

| | TPU | GPU |
| --- | --- | --- |
| 拓扑 | 环形网格（toroidal mesh），实际是 3D，两端相连；每个芯片只连邻居，邻居数和网络规模无关 | 树形（fat tree）：GPU → pod → spine switch，最多 256 个全互联 |
| 优点 | 便宜，同样功耗下每条连接更快，拓扑简单可一直扩 | 灵活，节点多了树变大、通信变复杂 |
| 擅长 | 规则、可预测的通信：dense 模型 + tensor parallel | 不规则通信：MoE 的 expert parallel（token 去哪个 expert 事先不知道） |

课上提到 Bill Dally 和 Jeff Dean 讨论过这个区别：GPU 适合 MoE，TPU 适合分区可预测的 dense 模型。

**TPU 8i / 8t**：课上说当天早上 Google 发布了这两款。TPU 8i 的网络更接近树形，课件推测是为了 MoE（部署 MoE 时 token 要在 expert 之间路由，需要更多全互联带宽）；TPU 8t（训练芯片）的跨机架网络 Virgo 是交换式网络，更像 GPU。讲师的看法是 TPU 和 GPU 在往一起靠，工作负载在决定网络架构。

**为什么不把所有芯片都连起来**：课件对比了华为 CloudMatrix 384（Ascend 910C）和 NVIDIA GB200 NVL72（数据来自 SemiAnalysis）。单芯片 bf16 dense 780 vs 2500 TFLOPS（0.3x），但 scale-up 域 384 vs 72 张，系统算力 300 vs 180 PFLOPS（1.7x），代价是总功耗 599,821 W vs 145,000 W（4.1x）。讲师拿它和纯 SRAM 的 Groq 芯片对比：要能效高、好制造是一条路，愿意花功耗堆规模是另一条路。

---

## 4. 数据并行（Data Parallelism）

三类方法：数据并行（naive DP、ZeRO 1-3）、模型并行（流水线、张量，还有专家并行）、激活并行（序列并行）。

**naive DP**：SGD 一步：`θ_{t+1} = θ_t − η Σ_{i=1}^{B} ∇f(x_i)`。把大小为 B 的 batch 分到 M 台机器，每台算 B/M 个样本的梯度，再同步求和。计算扩展好；通信每个 batch 传 2 × 参数量（all-reduce 梯度），batch 大就能接受；内存完全不扩展，每张 GPU 都存全部参数。

**内存有多糟**：每个参数 16 字节，相当于 5 份权重：

```
2（bf16 参数）+ 2（bf16 梯度）+ 4（fp32 master weights，SGD 累加用）+ 4（Adam 一阶矩）+ 4（Adam 二阶矩）= 16
```

后三项合称优化器状态（两个矩也可以用 bf16，各 2 字节），是内存里最大的一块。naive DP 在每张卡上复制一份，总内存随卡数线性增长。

---

## 5. ZeRO：把状态切到各张卡上

核心思想：把占内存大的状态切开，用 reduce-scatter + all-gather 的等价关系省掉额外通信。

ZeRO 论文的例子（K = 12 为优化器状态每参数字节数，Ψ = 7.5B 参数，N_d = 64 张卡）：

| 方案 | 每卡内存 | 7.5B / 64 卡 |
| --- | --- | --- |
| Baseline | (2 + 2 + K)Ψ | 120 GB |
| P_os（ZeRO-1） | 2Ψ + 2Ψ + KΨ/N_d | 31.4 GB |
| P_os+g（ZeRO-2） | 2Ψ + (2 + K)Ψ/N_d | 16.6 GB |
| P_os+g+p（ZeRO-3） | (2 + 2 + K)Ψ/N_d | 1.9 GB |

### ZeRO-1：切优化器状态

每张卡有完整参数和梯度，但只负责更新参数的一个切片（GPU 0 只更新第一片）。带宽受限时它省内存不需要额外代价，应该总是开。

1. 每张卡在自己那份数据上算出完整梯度
2. reduce-scatter 梯度：每张卡只收到自己那片的梯度总和。通信 = 参数量
3. 每张卡用那片梯度和优化器状态更新自己那片参数
4. all-gather 参数：把更新后的参数发给所有人。通信 = 参数量

| | naive DDP | ZeRO-1 |
| --- | --- | --- |
| 通信原语 | 一次 all-reduce（梯度） | reduce-scatter（梯度）+ all-gather（参数） |
| 通信成本 | 2 × 参数量 | 2 × 参数量 |
| 内存 | (4 + K) × 参数量 | (4 + K/N_gpu) × 参数量 |

### ZeRO-2：再切梯度

难点：数据并行要每张卡算完整梯度，但现在不允许一次放下完整梯度向量。做法是反向时逐层进行：一层梯度算完就 reduce 发给负责的卡，反向图不再需要的梯度立即释放；最后每张卡更新自己那片，再 all-gather 参数。通信还是 2 × 参数量，除实现开销外几乎不增加成本。

### ZeRO-3 = FSDP：参数也切

每张 GPU 只存参数、梯度、优化器状态的一片，在计算图里前进时按需请求参数：

```
前向，每层：all-gather 这层参数 → 前向计算 → 释放参数
反向，每层：all-gather 这层参数 → 反向计算 → reduce-scatter 梯度 → 释放参数
最后：每张卡更新自己那片
通信 = 2 次 all-gather + 1 次 reduce-scatter = 3 × 参数量（DDP 的 1.5 倍）
```

每层都通信看起来开销很大，FSDP 用两个办法压下去：

- **增量通信**：参数和梯度用时请求或发送，用完立即释放
- **通信和计算重叠**：前向算第 k 层时，同时 all-gather 第 k+1 层的参数。计算时间比通信长，通信就被盖住（课件图来自 PyTorch FSDP 论文，arXiv 2304.11277）

网络够快、计算量够大时，FSDP 的 GPU 利用率接近单卡。实现上就是写一个 wrapper 把任意模块包成 FSDP 版本，作业里要做。

**课堂问答**

- FSDP 是不是把梯度从一张 GPU 传到下一张，像流水线？不是。每张 GPU 都从头到尾跑整个模型，计算和单卡数据并行一样，只是没有哪张卡同时持有全部参数，每层算之前先把这层参数请求过来。
- 每张 GPU 存的是每一层的一部分参数？是，参数、梯度、优化器状态都按层切片分布。
- 每层都通信，通信量为什么不乘以层数？次数确实乘以层数，但每次只传一层的参数，加起来还是整个网络的参数量。

```quiz
单选：改用每参数 16 字节的设定（`2 + 2 + 4 + 4 + 4`，Adam 两个矩用 fp32），8 × A100 80G 开 ZeRO-1，不算激活，最大大约能放下多大的模型？
- [ ] 约 5B
- [x] 约 14.5B
- [ ] 约 16B
- [ ] 约 40B
> 优化器状态是 `4 + 4 + 4 = 12` 字节，ZeRO-1 把它切成 8 份，每卡每参数 `2 + 2 + 12/8 = 5.5` 字节，`80e9 / 5.5 ≈ 14.5B`。
> 5B 是不开 ZeRO 的 Baseline（`80e9 / 16`）；16B 是 12 字节设定下 ZeRO-1 的答案；40B 是 ZeRO-3（`16 / 8 = 2` 字节）的答案。
```

```quiz
多选：关于 ZeRO 各 stage 的通信和内存，哪些说法正确？
- [x] ZeRO-1 的通信和 DDP 一样，都是 `2 × 参数量`
- [x] ZeRO-2 的通信仍是 `2 × 参数量`，除实现开销外几乎不增加成本
- [x] ZeRO-3 是 `3 × 参数量`，多出来的是反向时再做一次参数 all-gather
- [ ] ZeRO-3 把参数切开后，激活内存也随卡数线性下降
- [ ] ZeRO-1 会增加通信，所以只在显存不够时才开
> DDP 的一次 all-reduce 本身就等于 reduce-scatter + all-gather，ZeRO-1 / 2 只是把这两步拆开、中间插入分片更新，总量不变，所以 ZeRO-1 应该总是开。ZeRO-3 前向、反向各要 all-gather 一次参数，再加一次梯度 reduce-scatter，共 3 份。
> ZeRO 系列切的是参数、梯度、优化器状态，激活内存不受影响，要靠序列并行和重算。
```

---

## 6. ZeRO 能放下多大，以及数据并行剩下的问题

纯 bf16 训练（用 Kahan summation）可行，优化器状态可以更小。按每参数 12 字节，8 × A100 80G 的结果见题 1：6.66B / 16B / 24.62B / 53.33B。
每参数字节数要看设定：第 4 节的 16 字节是 Adam 两个矩用 fp32；题 1 的 12 字节是两个矩也用 bf16。读别人的数字前先确认用的是哪种。

数据并行还有两个问题：

- **计算扩展受 batch size 限制**：机器数必须 < batch size（batch 为 8 最多用 8 张卡），接近上限时通信开销高。batch 也不能一直加：超过 critical batch size 后，多加 batch 元素的收益比多走一步 SGD 小。只能在小 batch（GPU 空闲）和大 batch（优化变差）之间权衡
- **内存还是不够**：ZeRO-1 / 2 不能让内存随卡数扩展；ZeRO-3 原则上可以，但减少不了激活内存

```quiz
单选：FSDP（ZeRO-3）和流水线并行都把参数分到了多张卡上。两者最本质的区别是什么？
- [ ] FSDP 每张卡只跑一部分层，流水线每张卡跑完整模型
- [x] FSDP 每张卡都跑完整模型、在卡间传参数；流水线每张卡只跑自己那几层、在卡间传激活值
- [ ] 两者都传激活值，只是 FSDP 用 all-gather，流水线用 send / recv
- [ ] FSDP 没有通信，流水线有 bubble
> FSDP 是数据并行的一种：每张卡处理自己的数据、从头到尾跑整个模型，只是每层算之前把这层参数 all-gather 过来。流水线是模型并行：第 1 层在 GPU 0、第 2 层在 GPU 1，传的是中间激活。
> 第一项把两者说反了；FSDP 传的是参数和梯度，不是激活；FSDP 的通信是 `3 × 参数量`，只是能和计算重叠盖住。
```

---

## 7. 流水线并行（Pipeline Parallelism）

模型并行和 ZeRO-3 一样把参数分到多张卡，区别在通信内容：ZeRO-3 传**参数**，计算照常；模型并行传**激活值**，第 1 层在 GPU 0、第 2 层在 GPU 1，就把中间激活从 GPU 0 发给 GPU 1。三种模型并行对应三种切法：流水线（切层）、张量（切矩阵，加序列并行）、专家（切 expert）。

**按层切的问题**：前向传激活、反向传部分梯度，任何时刻只有一张 GPU 在算，n 张 GPU 每张只有 1/n 时间在工作。空闲的部分叫 **bubble**。

**解决：切 micro-batch**。第一个 micro-batch 算完立即发给下一层，同时开始算第二个。bubble 比例 = (n_stages − 1) / n_micro（见题 2），所以要大 batch。
这里的比例是「bubble 时间 / 有用计算时间」。[[05 Learning/03 AI & LLM/CS336/CS336 L7 · 并行 I|L7]] 里用的「bubble 占总时间的比例」是 `(p − 1) / (m + p − 1)`，分母不同，m 远大于 p 时两者接近。

```quiz
单选：流水线并行有 8 个 stage。要让 bubble 时间 / 有用计算时间 ≤ 10%，至少需要多少个 micro-batch？
- [ ] 8
- [ ] 30
- [x] 70
- [ ] 80
> `(8 − 1) / n_micro ≤ 0.1`，得 `n_micro ≥ 70`。stage 越多，需要的 micro-batch 越多，所以流水线要靠大 batch 才能盖住空闲时间。
> 80 是忘了分子要减 1；30 是 4 个 stage 时的答案；8 个 micro-batch 时 bubble 比例是 `7/8 ≈ 0.875`，远不够。
```

**这么麻烦为什么还用**：一是比 DDP 省内存，每张卡只存一部分层；二是通信性质比 FSDP 好，只传激活值（b × s × h），而且是点对点，一层只和下一层通信。所以流水线一般放在最慢的链路上（节点间、pod 之间、甚至数据中心之间）。Megatron 论文的实验：batch size = 128 时流水线从 1 加到 8，每卡吞吐基本不掉；batch size = 8 时明显下降。

**更好的调度**

- 每张卡分多个 stage：利用率更高，代价是更多带宽
- **Zero bubble 流水线**：反向传播在每个节点做两件事。B 是把偏导数继续往前传，下一个 stage 在等它，要尽快做；W 是算这一层权重的梯度，是计算图的叶节点，没人等它。先做 B，把 W 推迟到空闲时间做，几乎能填满流水线

**1F1B 调度**（one forward one backward）：GPipe 让所有 micro batch 先做完前向再做反向，每个 stage 要同时存 m 个 micro batch 的激活。1F1B 在热身阶段先做 p 个前向，之后每做一个前向就紧跟一个反向，反向一做完就释放那份激活。bubble 和 GPipe 一样，但每个 stage 最多同时存约 p 份激活，不再随 m 增长，所以 m 可以开得很大来压 bubble。

| 调度 | bubble（相对有用计算） | 每 stage 同时存的激活 |
| --- | --- | --- |
| GPipe | `(p − 1) / m` | m 份 |
| 1F1B | `(p − 1) / m` | 约 p 份 |
| interleaved 1F1B（每卡 v 个虚拟 stage） | `(p − 1) / (v·m)` | 约 p 份，通信多 v 倍 |
| zero bubble | 接近 0 | 略多于 1F1B（W 推迟后要多存一些中间量） |

```quiz
单选：p = 4 个 stage、m = 32 个 micro batch。从 GPipe 换成 1F1B，主要改变了什么？
- [ ] bubble 从 `3/32` 降到接近 0
- [x] bubble 不变，但每个 stage 同时要存的激活从 32 份降到约 4 份
- [ ] 通信量减半，因为前向和反向交替进行
- [ ] 不再需要切 micro batch
> 1F1B 只改变前向、反向的先后顺序：热身后每做一个前向就做一个反向，反向完成就释放激活，所以同时在内存里的激活只有约 p 份。空等的时间片数没变，bubble 仍是 `(p − 1) / m`。
> 把 bubble 压到接近 0 的是 zero bubble 调度（拆分 B 和 W）；每个 micro batch 的前向激活、反向梯度各传一次，通信量不变；1F1B 本身就建立在 micro batch 之上。
```

**课堂问答**：为什么流水线的通信比 FSDP 好？传的量更少：b × s × h 的激活值，通常比整个参数矩阵小。

```quiz
单选：Zero bubble 流水线把反向拆成 B 和 W 两部分。它推迟到空闲时间做的是哪一部分，为什么可以推迟？
- [ ] B，因为传给上一个 stage 的梯度可以等下一个 batch 再发
- [x] W，因为本层权重的梯度是计算图的叶节点，没有别的 stage 在等它
- [ ] 前向计算，因为反向更重要
- [ ] 都不推迟，Zero bubble 靠增加 stage 数消除 bubble
> B 是把偏导数继续往前传，上一个 stage 正等着它才能开始反向，必须尽快做；W 只用来更新本层参数，只要在 optimizer step 之前算完就行，所以可以塞进原本的 bubble 里。
> 推迟 B 会让上游 stage 一直空等，反而加大 bubble；增加 stage 数会让 `(n_stages − 1) / n_micro` 变大，bubble 更多。
```

---

## 8. 张量并行（Tensor Parallelism）

流水线沿深度切，张量并行沿宽度切。依据：矩阵乘法可以拆成子矩阵乘法，再把部分和加起来。

```
MLP：Y = GeLU(XA)，Z = Dropout(YB)

A 按列切：A = [A1, A2]   → GPU 1 算 Y1 = GeLU(X A1)，GPU 2 算 Y2 = GeLU(X A2)
B 按行切：B = [B1; B2]   → GPU 1 算 Y1 B1，GPU 2 算 Y2 B2
Z = Y1 B1 + Y2 B2        → 求和要一次 all-reduce
```

图里入口叫 f、出口叫 g，前向和反向角色互换：前向 f 是 identity（把 X 复制给每张卡）、g 是 all-reduce；反向 f 是 all-reduce（汇总各卡传回的偏导）、g 是 identity。写张量并行时这一点很重要。

Transformer block 里：QKV 投影、MLP up-projection 按列切；attention 输出投影、MLP down-projection 按行切；norm、router 等小层在每张卡上复制。

**什么时候用**：每层前向、反向都有激活大小的 all-reduce，通信量很大。GPU 上只在节点内用，最多 8 张卡，超过就跨节点，性能大幅下降。TPU 整个网格带宽都高，没有 8 卡这条分界，所以 TPU 能做比 GPU 更大的张量并行。

| | 张量并行 | 流水线并行 |
| --- | --- | --- |
| bubble | 没有，网络够快就不用等 | 有 |
| 复杂度 | 低，包一下模型就行 | 高 |
| batch size | 不需要大 batch | 需要大 batch |
| 通信量 | 每层 `8bsh · (n_devices − 1) / n_devices`，all-reduce | 每个 micro-batch `bsh`，点对点 |

---

## 9. 激活内存与序列并行（Sequence Parallelism）

问题：前面只讨论了参数内存，但内存是动态的。PyTorch profiler 的图里，前向时激活不断增加，反向刚开始时达到峰值。模型越大，激活内存越远超参数内存，只处理参数内存不够。

每层激活内存 sbh(34 + 5as/h)，各种配置下的结果见题 3。

sbh 是基本的：序列里每个位置、batch 里每个样本、每个隐藏维度都要存。5as/h 来自 attention 的平方项（含 dropout），像 FlashAttention 那样重算就能去掉。张量并行把 24 和 5as/h 除以 t，剩下 10sbh 不变：LayerNorm 4sbh、Dropout 2sbh、attention 和 MLP 的输入 4sbh（要作为残差留给反向）。

**序列并行**：10sbh 这些都是沿序列逐点的操作，计算量小，所以沿**序列轴**把它们切开。前向 g 是 all-gather、ḡ 是 reduce-scatter，反向互换。思路和 FSDP 一样：平时分片存，要用时 all-gather 出来。名字容易混：序列并行是配合张量并行、沿序列轴切 LayerNorm / Dropout 激活的做法；按 token 切长序列的 attention 是**上下文并行**（第 11 节）。

**课堂问答**：24 那一项能不能也重算掉？可以重算 MLP，但反向时要再跑一遍 MLP，很贵。attention 重算便宜：它本来就分块算，还能避免存平方大小的矩阵。

```quiz
单选：只用张量并行 + 选择性重算（不开序列并行），把 t 一直加大，每层激活内存最终会趋近多少？
- [ ] 趋近 0
- [x] 趋近 `10sbh`
- [ ] 趋近 `24sbh`
- [ ] 不变，仍是 `34sbh`
> 这时每层是 `sbh(10 + 24/t)`。`24/t` 随 t 变小，但 LayerNorm、Dropout、attention 和 MLP 输入这 `10sbh` 在每张卡上都完整保留，不随 t 变小。要切掉它必须加序列并行，变成 `sbh · 34/t`。
> 趋近 0 是 TP + SP + 选择性重算的情况；24 是随 t 下降的那部分，不是剩下的部分；张量并行确实能切掉 `24sbh` 那部分，不会一点不变。
```

---

## 10. 专家并行（Expert Parallelism）

现在大多数大模型是 MoE。专家并行不切矩阵，把整个 expert（MLP）分到不同设备，按 router 结果把 token 发过去（all-to-all）。

**为什么用**：行为和 MLP 的张量并行差不多（高带宽、减少激活），但张量并行把矩阵切太细，矩阵变小，GPU 利用率下降；EP 保留完整的大矩阵，只路由稀疏的 token。Megatron 的建议：MoE 层优先 EP，少用 TP。

**为什么难**：每个 MoE 层都要把 token 路由到不同位置，计算在等 token 到达，必须低延迟。DeepSeek 为此写了 DeepEP 库，课上说他们找到并用了未公开文档的 PTX 指令来加速网络通信；NVIDIA 有类似的 Hybrid EP。

**和其他并行组合**：常见做法是 DP 的副本和 EP 的切分共用同一批 GPU（所以 EP < DP）。DP 和 TP 组合不好时利用率会下降。

**attention 和 MLP 要的并行不一样**：MoE 只改 MLP，EP 只并行化 MLP。attention 用不了 EP，要切 attention 就得高 TP；MLP 更想用 EP、希望低 TP。同时高 TP 和高 EP，矩阵会切得很碎。Megatron 的做法是解耦：attention 用 TP / CP / DP，MLP 用 ETP / EP / EDP。

```quiz
多选：关于 MoE 模型的并行，哪些说法正确？
- [x] 专家并行保留每个 expert 的完整大矩阵，只把 token 路由过去
- [x] attention 层用不了专家并行，要切 attention 只能靠 TP 等方法
- [ ] MoE 层应该优先用高 TP，因为张量并行没有 bubble
- [x] Megatron 让 attention 和 MLP 使用不同的并行配置（解耦）
> 张量并行把矩阵切得很细，每张卡上的矩阵变小，GPU 利用率下降；EP 保留大矩阵，代价是每个 MoE 层都要 all-to-all。所以 Megatron 建议 MoE 层优先 EP、少用 TP。
> 有没有 bubble 不是这里的关键，关键是矩阵切太碎；attention 想要高 TP、MLP 想要高 EP，同时都高会切得太碎，所以要解耦。
```

---

## 11. 上下文并行与总表

**上下文并行（Context Parallel）/ Ring Attention**：把很长序列的激活按 token 切到不同 GPU，K/V 块沿环在设备间传递，每个设备用自己的 query 块和传来的 K/V 块算 blockwise attention。用在长上下文扩展阶段和推理服务。

**并行方法总表**（课件用红色标出每种方法的缺点：没有一种方法全面胜出）

| 方法 | 通信 / 同步 | 每卡参数内存 | 每卡激活 / KV 内存 | 主要带宽开销 | 能扩大全局 batch 吗 | 好用吗 |
| --- | --- | --- | --- | --- | --- | --- |
| DDP / ZeRO-1 | 每步 all-reduce 梯度 | 不变（ZeRO-1 只切优化器状态） | 不变 | 梯度，约 O(参数量) | 能，随 DP 线性 | 很好用 |
| FSDP / ZeRO-3 | all-reduce 梯度，可重叠 | 参数、梯度、状态约 1/DP | 不变 | 参数，约 O(参数量)，比 DDP 多，可重叠 | 能，随 DP 线性 | 一般 |
| 流水线 | stage 之间传激活，有 bubble | 约 1/PP | 取决于流水线缓冲 | stage 之间的激活 | 不能，但需要 micro-batch | 难 |
| 张量 | 阻塞式激活通信 | TP 切的权重约 1/TP | 配合 SP，相关激活约 1/TP | 每个 block 都有激活大小的集合通信 | 不能 | 难 |
| 序列 / 上下文 | 每层交换序列分片 | 不变 | 序列侧激活 / KV 约 1/SP 或 1/CP | 激活 / KV | 不能 | 难 |
| 专家（MoE） | 每个 MoE 层 all-to-all | 只有 expert 权重约 1/EP | 不变 | token 路由的 all-to-all | 不能，但每个 expert 要有足够 token | 难 |

**课堂问答**：流水线和 FSDP 在 MoE 上还能用吗？能。以前的建议是 EP 和 TP 一样控制在 8 以内、放在快速连接上，现在大家不一定遵守。FSDP / 数据并行、流水线、张量并行在所有前沿模型里都在用。

---

## 12. 把并行方法组合起来

**用 batch size 判断**（TPU book 的图，4×4×4 TPU mesh）：关键量是每张卡分到的全局 batch B/N。每层的计算时间和通信时间都能算，计算 ≥ 通信时通信就能被盖住。图里 B/N < 400 时没有方案能 compute-bound；400 到 850 之间只有 FSDP + 模型并行（MP）可以；> 850 时纯 FSDP 也可以。

batch 大时纯 FSDP 就够；batch 变小后纯 FSDP 先变成 communication-bound，这时加张量并行，能在更小的 batch 下保持 compute-bound。

**经验规则**

1. 在模型放进内存之前：张量 / 专家并行最多到每台机器的 GPU 数（通常 8）；跨机器用流水线并行（或 ZeRO-3，看带宽）
2. 放得下之后，剩下的 GPU 全部用数据并行
3. batch 太小就梯度累积，用更大的 batch 换通信效率

并行度相乘可以扩到更多卡，但每多一维就多一类集体通信、多一次同步、多一个出故障的地方，卡数翻倍不等于吞吐翻倍，所以维度能少开就少开。

Megatron 文档的建议是同一套规则：模型并行尽量小、数据并行尽量大（用 distributed optimizer 切优化器状态）；EP 和 TP 放在 NVLink 域内（单节点，通常 8 张）；多节点用流水线扩展；expert 层优先 EP（例：Mixtral 8x7B 上 EP8 × TP1 比 EP4 × TP2 快）；序列 ≥ 8K token 时开上下文并行。

**Narayanan 2021（Megatron-LM）的实验**

```
1.7B     TP 1  PP 1   32 卡    DP 32   137 TFLOP/s/卡  44% 峰值
18.4B    TP 8  PP 1   256 卡   DP 32   135             43%
145.6B   TP 8  PP 8   1536 卡  DP 24   148             47%
1008.0B  TP 8  PP 64  3072 卡  DP 6    163             52%
```

TP 先加到 8 就停住；PP 往上加直到模型放得下；DP 随规模减小。GPU 数增加时每卡吞吐基本不掉。另外两个实验：

- **TP = 8 通常最好**：162.2B 的 GPT、64 张 A100，(PP, TP) 从 (2, 32) 到 (32, 2) 里 (8, 8) 吞吐最高
- **激活重算能赚回来**：t = 8、p = 16 时，不重算 batch 最多到 8，重算后能到 256，吞吐更高。多花计算省下内存，内存换成更大的 batch

**课堂问答**

- 序列并行这个名字：通常指配合张量并行减少激活的附加手段，不单独使用。
- 以后如果是循环（looped）Transformer，系统会怎么变？讲师说会影响 FSDP：FSDP 靠反复获取、丢弃权重，循环结构重复用同一组权重，不用反复获取，参数效率更高，模型并行可能没那么重要。

```quiz
多选：用 1024 张 GPU（每节点 8 张）训练一个 dense 模型，模型要 TP 8 × PP 4 才放得下。按本节的经验规则，哪些做法合理？
- [x] TP 设为 8，放在一个节点的 NVLink 域内
- [x] 剩下的维度全部给数据并行：DP = `1024 / (8 × 4) = 32`
- [ ] 为了少用流水线，把 TP 加到 32，跨 4 个节点做张量并行
- [x] 如果每张卡分到的 batch 太小，用梯度累积换更大的 batch
> 规则是：TP / EP 最多到每台机器的 GPU 数，跨机器用流水线（或 ZeRO-3），放得下之后剩下的卡全给 DP，batch 不够就梯度累积。Megatron 的实验里 TP 先加到 8 就停住、再加 PP，正是这个模式。
> TP 每层前向、反向都有激活大小的 all-reduce，超过 8 张卡就跨节点，性能大幅下降；162.2B 的实验里 (PP, TP) = (8, 8) 比 TP 更大的配置都快。
```

---

## 13. 真实训练用了哪些并行

| 模型 | 并行方式 |
| --- | --- |
| Dolma（AI2）7B | 只用 FSDP；小模型只用 FSDP 就能扩到很多卡 |
| DeepSeek（V1） | ZeRO-1 + 张量 + 序列 + 流水线 |
| DeepSeek V3 | PP 16，EP 64 路（跨 8 个节点），ZeRO-1；EP 用 1F1B 把 all-to-all 和计算重叠 |
| Yi | ZeRO-1 + 张量 + 流水线；Yi-Lightning（2025）用专家并行替换了张量并行 |
| Gemma 2（2B / 9B / 27B） | ZeRO-3 + MP（= TP + SP）+ DP；概览表：DP 768、TP 8。不用流水线，在大的 TPU 环形网格上做张量并行，基本实现了 Google 对 TPU 的说法 |
| Mixtral 8x22B | Megatron 文档：TP / PP / CP / EP = 4 / 4 / 1 / 8，256 张 GPU，DP 推测为 2 |
| Nemotron 3 Super 120B-A12B | 长上下文扩展阶段：TP / PP / CP / EP = 2 / 0 / 64 / 64 |
| Qwen 3 235B-A22B | TP 2、PP 8、EP 32，512 张 GPU（64 个节点）；30B-A3B 单节点 EP 8 |

**Llama 3 405B**（dense 模型，所以用 TP 不用 EP）

| 阶段 | GPU 数 | TP | CP | PP | DP | 序列长度 | 每卡 TFLOPs | MFU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1：小 batch 训练 | 8,192 | 8 | 1 | 16 | 64 | 8,192 | 430 | 43% |
| 2：主要预训练 | 16,384 | 8 | 1 | 16 | 128 | 8,192 | 400 | 41% |
| 3：长上下文 | 16,384 | 8 | 16 | 16 | 8 | 131,072 | 380 | 38% |

- GPU 数 = TP × CP × PP × DP，例如 8 × 1 × 16 × 128 = 16,384。长上下文阶段 CP 加到 16，DP 降到 8
- 维度顺序 [TP, CP, PP, DP]：最里层要最高带宽、最低延迟，放在同一台服务器内；DP（即 FSDP）在最外层，因为它能异步预取权重、异步归约梯度，能容忍较长延迟
- 54 天预训练里，意外中断约 78% 来自确认或疑似的硬件问题，其中 GPU 故障 148 次（30.1%）。这个规模还要有冗余来应对故障

课件概览表的规律：数据并行尽量用满；TP 基本 ≤ 8；EP 可以很大但难做，这部分要归功于 DeepSeek V3 公开的大规模 EP 经验；长上下文阶段用大的 CP。

---

## 自测题

> [!question]- 8 × A100 80G、每参数 12 字节时，Baseline 和 ZeRO-1 / 2 / 3 各能放下多大的模型？每档字节数怎么来？
> 12 字节 = 2（bf16 参数）+ 2（bf16 梯度）+ 4（fp32 master weights）+ 2 + 2（bf16 Adam 两个矩），其中优化器状态 8 字节，N = 8。
> - Baseline：12 字节 / 参数 → 80e9 / 12 ≈ 6.66B
> - ZeRO-1：2 + 2 + 8/8 = 5 → 16B
> - ZeRO-2：2 + (2 + 8)/8 = 3.25 → ≈ 24.62B
> - ZeRO-3：12/8 = 1.5 → ≈ 53.33B（没算激活值）

> [!question]- ZeRO-1 的 4 步是什么？为什么通信还是 2 × 参数量？
> 1. 每张卡在自己的数据上算出完整梯度；2. reduce-scatter 梯度，每张卡只拿自己那片的梯度总和（通信 = 参数量）；3. 每张卡用那片梯度和优化器状态更新自己那片参数；4. all-gather 参数，把更新后的参数发给所有人（通信 = 参数量）。因为 all-reduce = reduce-scatter + all-gather，总通信和 DDP 的一次 all-reduce 一样，都是 2 × 参数量。

> [!question]- FSDP 前向、反向每层各做什么通信？总量为什么是 3 × 参数量？
> 前向每层：all-gather 这层参数 → 计算 → 释放。反向每层：all-gather 这层参数 → 计算 → reduce-scatter 梯度 → 释放。2 次 all-gather + 1 次 reduce-scatter，每次合计传整个模型的参数量，所以是 3 × 参数量，是 DDP 的 1.5 倍；通信和计算重叠后几乎不降速。

> [!question]- 4 个 stage 时，要让 bubble ≤ 10%，至少需要多少个 micro-batch？
> bubble 比例 = (n_stages − 1) / n_micro。(4 − 1) / n_micro ≤ 0.1，得 n_micro ≥ 30。

> [!question]- MLP 张量并行怎么做列切和行切？前向、反向时 f 和 g 各是什么操作？
> A 按列切成 [A1, A2]，每张卡算 Y_i = GeLU(X A_i)；B 按行切成 [B1; B2]，每张卡算 Y_i B_i；Z = Y1 B1 + Y2 B2 需要一次 all-reduce。入口 f：前向是 identity（把 X 复制给每张卡），反向是 all-reduce；出口 g：前向是 all-reduce，反向是 identity。

> [!question]- 从 sbh(34 + 5as/h) 出发，写出 TP、TP + SP、TP + SP + 选择性重算的每层激活内存。
> - TP（t 路）：sbh(10 + 24/t + 5as/(ht))，其中 10 = LayerNorm 4 + Dropout 2 + attention 和 MLP 输入 4，不随 t 变小。
> - TP + SP：sbh(34/t + 5as/(ht))，序列并行沿序列轴切掉了那 10。
> - TP + SP + 选择性重算：sbh · 34/t，attention 的平方项 5as/h 被重算掉。

> [!question]- 验证 Llama 3 405B 主要预训练阶段的卡数，并说明 [TP, CP, PP, DP] 为什么按这个顺序排。
> 8 × 1 × 16 × 128 = 16,384。最里层（TP）通信最频繁，需要最高带宽、最低延迟，放在同一台服务器内；DP（即 FSDP）在最外层，因为它能异步预取权重、异步归约梯度，能容忍较长延迟。
