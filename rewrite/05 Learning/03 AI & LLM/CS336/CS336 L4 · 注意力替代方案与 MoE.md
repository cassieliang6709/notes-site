---
title: CS336 L4 · 注意力替代方案与 MoE
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 4
description: 线性注意力、门控 RNN、稀疏注意力，以及 MoE 的路由、负载均衡与 MLA
source: B 站 BV1msTD6CE6j P4（cid 39690438004）+ 官方 lecture_04.pdf
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - Attention
  - MoE
  - AI-Infra
  - 学习笔记
---

# CS336 L4 · 注意力替代方案与 MoE

> **前置知识**：标准 Transformer 的组件与 KV cache，见 [[05 Learning/03 AI & LLM/CS336/CS336 L3 · 架构与超参数|L3]]；矩阵乘法结合律。专家并行的通信细节见 [[05 Learning/03 AI & LLM/CS336/CS336 L8 · 并行 II|L8]]。

> 视频：[B 站 P4](https://www.bilibili.com/video/BV1msTD6CE6j?p=4) · 官方课件：[lecture_04.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L3 · 架构与超参数]] · 下一讲：[[CS336 L5 · GPU 与 TPU]]

> [!abstract] 要点
> - 去掉 softmax 后用结合律写成 Q(KᵀV)，平方项从 n² 变 d²，并行形式（训练）和循环形式（推理）精确等价
> - Mamba-2 加遗忘门，Gated DeltaNet 再加输入门和擦除；实际模型是线性层与全 attention 3:1 到 7:1 混合
> - DSA 用 indexer 挑 top-k 位置再做完整 attention，靠常数省成本，不是线性复杂度
> - MoE：router 给每个 token 选 top-k 专家，参数多 FLOPs 不变，但不省存储和通信
> - 负载均衡：Switch 平衡损失、DeepSeek V3 的每专家 bias；路由器用 fp32 + z-loss；DeepSeek V1 → V3、MLA、MTP

本讲在标准 Transformer 上改两处：attention 改成对序列长度接近线性的形式；MLP 换成 MoE（Mixture of Experts），不增加 FLOPs 而增加参数。

## 0. 三道计算题

### 题 1：上下文 128K、d_k = d_v = 128，去掉 softmax 后把 attention 改成线性形式，计算量降多少？

按课件的计法（只数乘法次数）：

```
标准  (QKᵀ)V = n²·d_k + n²·d_v = 2 × 131072² × 128        ≈ 4.40e12
线性  Q(KᵀV) = 2·n·d_v·d_k   = 2 × 131072 × 128 × 128    ≈ 4.29e9
比值         = n / d = 131072 / 128                      = 1024 倍
```

平方项从 n² 换成了 d²。n 可以到百万级，d 一般几百到几千，所以上下文越长省得越多。代价是去掉 softmax 这一步有信息损失，所以实际模型都是混合架构。

### 题 2：DeepSeek V3 总参数 671B、激活参数 37B。每个 token 前向多少 FLOPs？权重占多少显存？

```
前向 FLOPs / token = 2 × 37e9            = 7.4e10
同样 671B 的 dense = 2 × 671e9           ≈ 1.34e12      → 计算量差 671/37 ≈ 18 倍
权重显存（bf16）   = 2 字节 × 671e9      ≈ 1.34 TB      → 一点没省
```

MoE 省的是计算，不省存储。671B 参数全要放进显存，单卡放不下，只能拆到多卡，于是多了设备间通信。训练 FLOPs 按 L2 的 6ND 算，N 用激活参数。

### 题 3：4 个专家，一个 batch 里 f = [0.7, 0.1, 0.1, 0.1]，P = [0.6, 0.2, 0.1, 0.1]。Switch Transformer 的平衡损失是多少？梯度往哪推？

```
loss = α · N · Σ fᵢ·Pᵢ
     = α · 4 · (0.42 + 0.02 + 0.01 + 0.01) = α · 4 · 0.46   = 1.84α
完全均匀 f = P = 0.25：α · 4 · (4 × 0.0625)                = 1.00α   ← 最小

∂loss/∂Pᵢ = α · N · fᵢ
     专家 0：4 × 0.7 = 2.8α
     专家 1-3：4 × 0.1 = 0.4α
```

f 是 argmax 计数，不可导；P 是路由器输出的概率，可导。梯度按 fᵢ 的比例压低 Pᵢ，用得越多的专家被压得越狠。

---

## 1. 长上下文的问题和已有工具

问题：上下文窗口越来越长，attention 是所有位置两两交互，成本随长度平方增长。序列短时 FFN 是主要成本，序列一长 attention 很快超过 FFN。

已有两个工具：局部 + 全局 attention（大部分层只看附近 token，少数层做全局），直接减少计算；系统工程，比如 FlashAttention 重排计算顺序，不生成完整的 n×n 矩阵，减少 HBM（GPU 上的高带宽显存）读写，属于常数因子改进，复杂度仍是平方。

课件测速（A100，NVIDIA 上一代数据中心 GPU；前向 + 反向）：PyTorch 在 512 到 8k 长度上是 36 到 46 TFLOP/s，16k 时 OOM；FlashAttention 是 91 到 110，快 2 倍多，16k 还能跑；FlashAttention-2 是 132 到 176。老师的观点：常数因子很重要，不要只看大 O。但上下文到几千万 token 时常数因子不够，要改算法。

```quiz
单选：FlashAttention 比 PyTorch 原生 attention 快 2 倍多、16k 还能跑，它改变的是什么？
- [ ] 把 attention 的复杂度从 `O(n^2)` 降到了 `O(n)`
- [x] 重排计算顺序、不生成完整的 n×n 矩阵，减少 HBM 读写；复杂度仍是平方
- [ ] 去掉了 softmax，用结合律先算 `KᵀV`
- [ ] 只看局部窗口内的 token，减少了参与计算的位置数
> FlashAttention 是系统层面的常数因子改进：结果和标准 attention 完全一样，只是少搬数据，所以快、省显存，但计算量对序列长度仍是平方。
> 去掉 softmax、先算 `KᵀV` 是线性注意力，结果会变；只看局部窗口是滑动窗口 attention，改变了模型能看到什么。这两种都是改算法，不是 FlashAttention 做的事。
```

---

## 2. 线性注意力

问题：能不能让成本和序列长度成线性关系？近两三年才有在大规模上真正能用的方案，理解它们只需要矩阵乘法的结合律。

```
Q, K ∈ R^(n×d_k)，V ∈ R^(n×d_v)
标准：Attn(Q, K, V) = ρ(QKᵀ) V            ρ 是 softmax
令 ρ = 恒等函数：(QKᵀ) V = Q (KᵀV)
  左边先算 QKᵀ（n×n）：     n²·d_k + n²·d_v
  右边先算 KᵀV（d_k×d_v）： 2·n·d_v·d_k
```

课件原话：这一步看起来很傻，但很重要。出处：Shen et al. 2018；kernel 版本是 Katharopoulos 2020。

### 循环形式

把 Q(KᵀV) 按位置从左到右展开，就是一个 RNN：

```
S_t = S_{t-1} + k_t v_tᵀ       ← 状态 S 是 d_k×d_v 矩阵，大小固定
y_t = q_tᵀ S_t
```

训练用并行形式，一个大 matmul 能并行；推理用循环形式，每步只更新固定大小的状态。这叫对偶性（duality）。

**坑：语言模型是因果的**。位置 t 只能看 1…t，不能直接算整段的 `KᵀV`（那会把未来 token 也加进去）。因果版的并行形式是 `((QKᵀ) ⊙ M) V`，M 是下三角 mask，这又回到了 n²；实际实现（如 flash-linear-attention）用 **chunkwise** 算法：序列切成长度 C 的块，块内用带 mask 的 n² 形式（C 很小），块之间传递 `d_k × d_v` 的状态，总代价 `O(n·C·d + n·d²)`。下面验证因果并行形式和循环形式结果相同：

```python
import torch

torch.manual_seed(0)
n, dk, dv = 6, 4, 3
Q, K, V = torch.randn(n, dk), torch.randn(n, dk), torch.randn(n, dv)

# 并行形式（因果）：n×n 的 QKᵀ 乘下三角 mask，挡住未来位置
mask = torch.tril(torch.ones(n, n))
y_parallel = ((Q @ K.T) * mask) @ V

# 循环形式：状态 S 固定是 dk×dv，每步加一个外积
S = torch.zeros(dk, dv)
ys = []
for t in range(n):
    S = S + torch.outer(K[t], V[t])
    ys.append(Q[t] @ S)
y_recurrent = torch.stack(ys)

print(torch.allclose(y_parallel, y_recurrent, atol=1e-5))   # True
print(S.shape)                                              # torch.Size([4, 3])，和 n 无关
```

推理时 KV cache 随长度 n 线性增长，而线性注意力只存一个 `d_k × d_v` 的 S，这是它在长上下文 decode 上的核心优势。普通 RNN 推理快但训练不能并行，线性注意力两边都占到了。给 S_{t-1} 乘一个固定系数 γ 就是 RetNet。纯线性注意力效果不够好，这是后面几种方法的起点。

**例子：MiniMax M1**（和 MiniMax-Text-01）用 7:1 混合，7 层线性注意力 + 1 层完整 softmax attention。和 OpenAI o3、Gemini 2.5 Pro、Claude 4 Opus、DeepSeek-R1 等对比表现不差，生成长度增加时 FLOPs 接近线性增长。目前没有纯线性 attention 在大规模上成功的例子，后面也全是混合方案。

---

## 3. 加门控：Mamba-2 和 Gated DeltaNet

问题：线性注意力的状态只会累加，不会遗忘。LSTM 的经验是要能决定什么时候传信息、什么时候清掉。

```
Linear attention：S_t = S_{t-1} + k_t v_tᵀ                             y_t = q_tᵀ S_t
Mamba-2：         S_t = γ_t S_{t-1} + k_t v_tᵀ                         y_t = q_tᵀ S_t + v_tᵀ D
Gated DeltaNet：  S_t = γ_t (I − β_t k_t k_tᵀ) S_{t-1} + β_t k_t v_tᵀ   y_t = q_tᵀ S_t
                  其中 γ_t = f(x_t)，β_t = f(x_t)
```

| 新增项 | 作用 |
| --- | --- |
| γ_t | 遗忘门：旧状态保留多少 |
| v_tᵀ D | 当前 token 的 value 直接加到输出，类似残差，D 可学习；不是状态更新的核心 |
| β_t | 输入门：β = 0 表示这一步不写入 |
| (I − β_t k_t k_tᵀ) | 写入前擦掉状态里沿当前 key 方向的旧内容。k 没有单位归一化，所以只是近似投影 |

**关键条件**：γ_t、β_t 只依赖当前输入 x_t，不依赖状态，所以能提前并行算出，对偶性还在，训练仍能并行。Mamba 系列（Albert Gu、Tri Dao 等）最初从状态空间模型推导，计算上可以看成线性注意力加门控。

**用在哪**：Nemotron 3 是 Mamba-2 : attention 约 3:1（FFN 是 MoE），和同类模型相当或更好，吞吐量更高。Qwen 3.5 / Qwen Next 是 Gated DeltaNet : attention = 3:1，性能合理，上下文越长解码吞吐量比 Qwen3 高得越多。

**混合比例**：受控实验不多。ByteDance Seed 和 UC Santa Cruz 的 *A Systematic Analysis of Hybrid Linear Attention* 显示：线性层比例低时，Gated DeltaNet 等较好的架构几乎不掉点；超过某个比例后明显下降；纯 RNN 在长上下文任务上全部明显变差。

**课堂问答**

- 并行形式和循环形式等价吗：去掉 softmax 那一步是有损的；之后线性形式和循环形式的等价是精确的。
- 线性注意力相比 Transformer 的主要缺点：表达能力。状态大小固定，要把全部上下文压进去，一定丢信息。状态大小等于上下文长度就没问题，但成本也回来了。

```quiz
多选：关于线性注意力及其门控变体，哪些说法正确？
- [x] 去掉 softmax 这一步是有损的
- [x] 去掉 softmax 之后，并行形式 `Q(KᵀV)` 和循环形式 `S_t = S_{t-1} + k_t v_tᵀ` 精确等价
- [ ] 循环形式的状态 S 随上下文变长而变大，所以不会丢信息
- [ ] 加了门控 γ_t、β_t 之后训练就只能逐步循环，不能再并行
> 有损的只有去掉 softmax 那一步，之后两种形式只是同一个计算的不同展开顺序。状态 S 是固定的 `d_k × d_v`，要把全部上下文压进去，一定丢信息，这正是实际模型都要混合全 attention 的原因。
> γ_t、β_t 只依赖当前输入 x_t、不依赖状态，可以提前对所有位置并行算出，对偶性还在，训练仍能并行。
```

---

## 4. 稀疏注意力：DSA

问题：另一条路是不看所有 token，只挑一部分做完整 attention。代表是 DSA（DeepSeek Sparse Attention），用在 DeepSeek V3.2 和 GLM5。

```
1. lightning indexer 给每个之前的位置 s 打分：
   I_{t,s} = Σ_{j=1}^{H^I} w_{t,j} · ReLU(q_{t,j} · k_s)
   indexer 头数 H^I 很少，用 ReLU 是为了吞吐量，可以用 FP8
2. 只对分数 top-k 的位置做正常 attention：
   u_t = Attn(h_t, {c_s | I_{t,s} ∈ Top-k(I_{t,:})})
```

- 可以后加：先正常训练短上下文 dense 模型，到长上下文扩展阶段再插入 indexer 训练
- DeepSeek V3.2 和当时的 GPT-5-High、Claude-4.5-Sonnet、Gemini-3.0-Pro 相当；prefill 和 decode 的每 token 成本随位置增长比 V3.1 慢得多
- GLM 论文的 RULER：GLM-4.7-Flash 在 128K 是 79.21；只训 indexer 的 warmup 版掉到 71.35；indexer 和模型一起训 150B token 的完整版是 78.86，基本不掉

**DSA 不是线性时间**：indexer 要和所有位置算 q·k，仍是平方，只是常数小。这里的 top-k 和后面 MoE 路由是同一个操作。

**课堂问答**

- indexer 是平方复杂度吗：是，要决定选谁就得看全部位置。降成本靠常数：低精度、把 q 和 k 投影到低维。第二步也是平方，但只在 k 个位置上。
- 什么时候训 DSA：长上下文扩展阶段（持续预训练）。常规流程是短上下文预训练 → 长上下文扩展 → 微调。
- FP4 attention 可行吗：可行，但 softmax 在低精度下会上溢或下溢。indexer 的思路就是低精度做选择、全精度做计算。
- 未来的 attention：会把这些方法组合起来，再通过后训练让模型自己管理上下文（压缩、检索）。线性时间部分已经收敛到类似 LSTM 的结构，短期不会大变。

```quiz
多选：关于 DSA（DeepSeek Sparse Attention），哪些说法正确？
- [x] lightning indexer 要和所有之前的位置算 `q·k`，所以仍是平方复杂度
- [x] 省成本靠常数：indexer 头数少、用 ReLU、可以用 FP8
- [ ] 因为只对 top-k 个位置做 attention，DSA 属于线性注意力
- [x] 可以在长上下文扩展阶段再插入 indexer 训练，不必从头训
> 要决定选谁就得看全部位置，所以 indexer 是平方的，只是每次打分很便宜；第二步完整 attention 也是平方的形式，只是限制在 k 个位置上。GLM 的实验里，indexer 和模型一起训 150B token 后，RULER 128K 基本不掉。
> 「只算 k 个位置」不等于线性：挑选这一步本身就要扫全部位置，DSA 不改变复杂度的阶，只改变常数。
```

---

## 5. MoE 是什么，为什么现在都在用

问题：想要更多参数，又不想增加计算。

**结构**：把 block 里的大 FFN 换成多个 FFN（专家）+ 一个路由器，每个 token 只送到少数几个专家。例如 4 个和原 FFN 一样大的专家、每个 token 选 1 个：FFN 参数变成 4 倍，每个 token 的 FLOPs 不变。老师的说法：MoE 就是一个更高效的 MLP。

| 为什么流行 | 课件证据 |
| --- | --- |
| 同样 FLOPs，参数越多越好 | Switch Transformer（Fedus et al. 2022）：专家数从 1 到 256，测试 loss 一直下降 |
| 训练更快 | Switch-Base 128 专家比 T5-Base 快 7 倍；OLMoE（1.3B 激活 / 6.9B 总 vs 1.3B dense）：达到同样 HellaSwag 约少 3 倍 FLOPs，按训练时间约快 2 倍 |
| 和 dense 比有竞争力 | Qwen1.5-MoE-A2.7B（总 14.3B）MMLU 62.5，Qwen1.5-7B 是 61.0 |
| 能拆到多设备 | 每个专家是独立模块，可以放在不同设备上（专家并行） |

西方开源的 MoE 有 Llama 4、gpt-oss；大部分 MoE 研究在中国（Qwen、DeepSeek、MiniCPM）。老师推荐读 DeepSeek 早期 MoE 论文，里面对 dense、哈希路由、Switch 路由等都有消融。

**为什么以前不流行**：Google 2022 年前后就在推，2024 年后才普及。一是基础设施复杂，参数多单卡放不下，好处主要在多机上（Fedus et al. 2022）；二是训练目标偏启发式，loss 会突然飙升（Zoph et al. 2022）。

**放在哪**：通常替换 MLP；把 attention head 做成专家（ModuleFormer、JetMoE）的很少，老师认为不容易训好。设计维度有三个：路由函数、专家大小、训练目标，下面三节依次讲。

**课堂问答**

- 专家并行有通信瓶颈吗：有，要传激活值。换来 FLOPs 效率和更少的单卡内存，付出通信成本，值不值看网络拓扑。分到越多设备通信涨得越快，作业会要求根据拓扑决定怎么切。
- 路由粒度：按 token。路由器就是一个矩阵和输入做内积，不会判断这是不是医学问题。
- MoE 难在哪：训练时只激活 k 个专家，不知道其他专家会给什么结果，却还要学会路由。这像多臂老虎机，但实际用启发式方法解决。

```quiz
单选：把一个 dense 模型每层的 FFN 换成 8 个和原 FFN 一样大的专家，每个 token 选 2 个（类似 Mixtral）。FFN 部分的参数量和每个 token 的 FFN FLOPs 分别变成原来的几倍？
- [ ] 参数 8 倍，FLOPs 8 倍
- [x] 参数 8 倍，FLOPs 2 倍
- [ ] 参数 2 倍，FLOPs 2 倍
- [ ] 参数 8 倍，FLOPs 不变
> 参数按专家总数算：8 个同样大的 FFN 就是 8 倍；FLOPs 按每个 token 实际经过的专家算：选 2 个就是 2 倍（路由器本身很轻，可以忽略）。
> 「FLOPs 不变」只在每个 token 选 1 个同样大的专家时成立，选 2 个就是 2 倍；如果想 top-2 又保持 FLOPs 不变，要把每个专家缩小一半，这就是细粒度专家的思路。FLOPs 8 倍是把 MoE 当成每个 token 走所有专家。
```

```quiz
多选：DeepSeek V3 总参数 671B、激活参数 37B。关于 MoE 的成本，哪些说法正确？
- [x] 每个 token 的前向 FLOPs 按激活参数算，约 `2 × 37e9`
- [ ] 显存也只需要放下 37B 激活参数，所以单卡能放下
- [x] 用 6ND 估训练 FLOPs 时，N 应该取激活参数
- [x] 专家放在不同设备上，激活值要按路由发过去，多了设备间通信
> MoE 省的是计算：FLOPs 只和每个 token 用到的参数有关，训练时 6ND 里的 N 也取激活参数。
> 存储一点没省：哪个 token 会用哪个专家事先不知道，671B 参数都要放在显存里，bf16 约 1.34 TB，只能拆到多卡，于是有了专家并行的通信成本。
```

---

## 6. 路由函数

问题：每个 token 送到哪几个专家？几乎所有方法最后都是某种 top-k。

| 方式 | 做法 | 现状 |
| --- | --- | --- |
| Token choice | 每个 token 选分数最高的 k 个专家 | 几乎所有 MoE 都用。k：Switch 1；GShard、Grok、Mixtral 2；Qwen、DBRX 4；DeepSeek 7 |
| Expert choice | 每个专家选分数最高的若干 token | OLMoE 消融：loss 更高、HellaSwag 更低 |
| 全局分配 | 当优化问题解，如线性分配（Clark 2022） | 成本高，很少用 |
| 哈希 | 按 token 哈希，不学习 | 常见基线，不如 top-k |
| RL | 把路由器当策略训练（Bengio 2013） | 早期用过，现在不常用 |

```
s_{i,t} = Softmax_i(u_tᵀ e_i)                    ← 输入和每个专家的向量 e_i 做内积
g_{i,t} = s_{i,t}（在前 K 名）或 0（其余）          ← 门控值
h_t     = Σ_{i=1}^{N} g_{i,t} · FFN_i(u_t) + u_t
```

路由器就是一个 logistic regressor（Dai et al. 2024），很轻。打分 → top-k → 门控加权这个模式在 DSA、H-Net 里也会出现。

### 走一遍：4 个专家，K = 2

```
softmax 后：s = [0.50, 0.30, 0.15, 0.05]  → 选专家 0、1

DeepSeek V1-2 / Grok / Qwen（先 softmax 后 top-k）：
  g = [0.50, 0.30, 0, 0]                                权重和 0.8
Mixtral / DBRX / DeepSeek V3（top-k 之后再归一化）：
  g = [0.50/0.80, 0.30/0.80, 0, 0] = [0.625, 0.375, 0, 0]   权重和 1

h_t = g_0 · FFN_0(u_t) + g_1 · FFN_1(u_t) + u_t         ← 只算 2 个专家
```

---

## 7. 专家大小：细粒度专家和共享专家

问题：同样的参数和 FLOPs，用少量大专家还是大量小专家？

- **细粒度专家**：把每个专家切成更小的几份，同时多激活几份，FLOPs 不变，组合更多
- **共享专家**：少数专家不经过路由器，所有 token 都过。通用处理交给它，其他专家可以更专门化。最早来自 DeepSpeed-MoE，DeepSeek 和 Qwen 在用

**消融**：DeepSeek 论文从「0 共享 + 16 选 2」（就是 GShard）→「1 共享 + 15 选 1」→「1 共享 + 31 选 3」→「1 共享 + 63 选 7」，参数和激活参数不变，越往后越好，TriviaQA 和 NaturalQuestions 差距最大。OLMoE 的结论是细粒度有收益、共享专家没收益。两篇在共享专家上结论不一致。

| 模型 | 路由专家 | 激活 | 共享 | 细粒度比例 |
| --- | --- | --- | --- | --- |
| GShard | 2048 | 2 | 0 | |
| Switch Transformer | 64 | 1 | 0 | |
| ST-MoE | 64 | 2 | 0 | |
| Mixtral | 8 | 2 | 0 | |
| DBRX | 16 | 4 | 0 | |
| Grok | 8 | 2 | 0 | |
| DeepSeek V1 | 64 | 6 | 2 | 1/4 |
| Qwen 1.5 | 60 | 4 | 4 | 1/8 |
| DeepSeek V3 | 256 | 8 | 1 | 1/14 |
| OLMoE | 64 | 8 | 0 | 1/8 |
| MiniMax | 32 | 2 | 0 | ~1/4 |
| Llama 4 (Maverick) | 128 | 1 | 1 | 1/2 |

前三个来自 Google，Mixtral、DBRX、Grok 是西方早期尝试。DeepSeek V1 起用细粒度 + 共享，之后被广泛照搬，地位类似 dense 模型里的 Llama 结构，Qwen 3.5、GLM 等仍在用。

**课堂问答**：有共享专家时怎么并行？所有激活都要过共享专家，拿不到专家并行的好处，可以在每个设备上复制一份来省通信。

```quiz
单选：原来有 16 个专家、每个 token 选 2 个。现在把每个专家切成 4 个小专家（共 64 个），要保持参数和每 token FLOPs 都不变，每个 token 应该激活几个小专家？
- [ ] 2 个
- [ ] 4 个
- [x] 8 个
- [ ] 64 个
> 每个小专家只有原来的 1/4 大，原来激活 2 个大专家的计算量等于 `2 × 4 = 8` 个小专家；总参数仍是 16 个大专家的量，没变。这就是细粒度专家：FLOPs 不变，可选的组合多得多。
> 只激活 2 个，FLOPs 会降到 1/4；激活 64 个就等于每个 token 走所有专家，变回 dense 的计算量。DeepSeek 消融里「63 选 7」加 1 个共享专家，也是凑成激活 8 份。
```

---

## 8. 训练 MoE

问题：训练时必须稀疏才高效，但 top-k 不可导，也看不到没选中的专家会给什么结果。三类解法：RL、随机扰动、启发式平衡损失，实际用的是第三种。RL 方面，Clark et al. 2020 用 REINFORCE 训路由器，能用但没有明显更好，梯度方差大、实现复杂。

**随机扰动**（Shazeer et al. 2017）：

```
H(x)_i = (x · W_g)_i + StandardNormal() · Softplus((x · W_noise)_i)    ← 打分加高斯噪声
G(x)   = Softmax(KeepTopK(H(x), k))           KeepTopK 把前 k 名以外设成 −∞
```

分数接近的专家会被随机轮流选到，专家更稳健；softmax 让模型学会给 k 个专家排序。Fedus et al. 2022 改用均匀乘性扰动（jitter），Zoph et al. 2022 又去掉了。后来的结论是随机探索对稳定性和最终质量没什么帮助。

### 为什么需要平衡损失

只做普通梯度下降：被选中的专家得到梯度 → 变好 → 更常被选 → 最后少数专家包揽一切，其余专家拿不到训练信号（expert collapse）。系统效率也要求专家被均匀使用。

### Switch Transformer（Fedus et al. 2022）

```
loss = α · N · Σ_{i=1}^{N} f_i · P_i
f_i  = (1/T) Σ_{x∈B} 1{argmax p(x) = i}       ← 分给专家 i 的 token 比例（离散）
P_i  = (1/T) Σ_{x∈B} p_i(x)                   ← 路由器给专家 i 的平均概率（可导）
∂loss/∂p_i(x) = (α·N / T²) · Σ 1{argmax p(x) = i}
```

这个式子很难从第一性原理推出来，看导数最好懂：用得越多，压得越狠。数值例子见题 3。

- **为什么均匀时最小**：在 `Σf_i = 1`、`ΣP_i = 1` 的约束下，如果 f 和 P 一致（`f_i = P_i`），`Σ f_i·P_i = Σ P_i²`，P 均匀时取最小值 `1/N`。乘上 N 之后，完全均匀时 loss 恰好是 `α`，和专家数无关，所以 α 不用随 N 重调
- **α 取多大**：Switch 用 `α = 0.01`。太大会让路由器只顾均匀、不顾把 token 送到合适的专家，loss 变差
- **为什么要 f 和 P 两个量**：f 反映真实负载但不可导；P 可导但单独压 P 只会让概率变平而不改变 argmax。乘积让「真实负载大的专家」对应的 P 收到更大的梯度

### DeepSeek V1-2：专家级 + 设备级

```
专家级：L_ExpBal = α₁ Σ_{i=1}^{N'} f_i P_i
        f_i = N'/(K'T) · Σ_t 1(token t 选了专家 i)，P_i = (1/T) Σ_t s_{i,t}
设备级：L_DevBal = α₂ Σ_{i=1}^{D} f'_i P'_i
        f'_i = (1/|E_i|) Σ_{j∈E_i} f_j，P'_i = Σ_{j∈E_i} P_j     ← E_i 是设备 i 上的专家
```

设备级是同一个目标按设备汇总，让每台机器的负载都满。

### DeepSeek V3：每个专家一个 bias

```
g'_{i,t} = s_{i,t}（如果 s_{i,t} + b_i 在 Topk({s_{j,t} + b_j}, K_r) 里），否则 0
```

b_i 只影响选谁，不改门控权重；用在线学习调整，让拿 token 少的专家更容易被选到。DeepSeek 叫它 auxiliary-loss-free balancing，但还加了序列级辅助损失防止单个序列内极端不平衡，所以课件说它并不完全 aux-loss-free。

### 去掉平衡损失会怎样（OLMoE）

训练 loss 和验证 loss（C4、Pile）都更高。第一层 MoE 里，没有平衡损失时几乎所有 token 集中到 2 个专家，其他专家整个训练期间几乎没用，参数浪费；有平衡损失时 8 个专家用得很均匀。

结论：top-k 不可导，但加上平衡损失后，其余部分当作可导系统直接反向传播就训得很好。好专家被强化的正反馈和平衡损失的压制互相抵消。

**课堂问答**

- 专家会按领域分工吗：可视化能看到标点、非英文字符等被路由到特定专家，但没有「医疗专家」这种语义分工，路由器太简单。
- 专家级平衡了，设备级不就自动平衡了吗：原理上是。但专家级损失不能调太强，否则破坏训练；设备级对利用率重要，愿意多付一点额外损失。

```quiz
单选：DeepSeek V3 给每个专家加的 bias `b_i` 起什么作用？
- [ ] 加到门控权重上，让被选中专家的输出权重更均匀
- [x] 只在选 top-K 时加到分数上，影响选哪些专家，不改门控权重
- [ ] 完全取代了辅助损失，所以 V3 是彻底 aux-loss-free 的
- [ ] 让分数最高的专家更容易被选中，加快收敛
> `s_{i,t} + b_i` 只用来决定是否进入 top-K，真正乘到专家输出上的仍是原来的 `s_{i,t}`。b_i 用在线方式调整，让拿到 token 少的专家更容易被选到。
> V3 还加了序列级辅助损失，防止单个序列内极端不平衡，所以课件说它并不完全 aux-loss-free；bias 的目标是负载均衡，方向是扶持冷门专家，不是强化热门专家。
```

---

## 9. 系统侧

- **专家并行**：数据并行受最大 batch size 限制，模型并行受能切的位置限制，专家并行是另一个维度：每个 FFN 放一个设备，激活值按路由发过去
- **稀疏 matmul**：一张卡上多个专家逐个做小 matmul 效率低。课件列了 batched matmul、块对角 matmul、块稀疏 matmul（允许每个专家的 token 数不同）。MegaBlocks（很多开源 MoE 在用）用的是块稀疏这类方法
- **Nemotron 3 的 LatentMoE**：all-to-all 发送前先把激活值降维（latent down-proj），专家在低维上算，汇总后再升维，减少通信
- **一层 MoE 的数据流（专家并行）**：路由器打分 → 按目标专家所在的卡把 token 分组 → **all-to-all**（dispatch，把 token 激活发到专家所在的卡）→ 各卡算自己的专家 → **all-to-all**（combine，把结果发回原卡）→ 按门控权重加权求和。一层前向两次 all-to-all，反向再两次。每次每个 token 发送约 `k × D × 2 字节`（top-k 个副本，bf16），所以 k 越大、D 越大，通信越多，这就是 LatentMoE 先降维再发送的原因
- **容量上限（capacity factor）**：每个专家最多接收 `capacity = capacity_factor × (batch 内 token 数 × k) / 专家数` 个 token，超出的被丢掉（直接走残差，相当于这层输出 0）。例：4096 token、64 个专家、top-2、capacity factor 1.25 → 每个专家最多 `1.25 × 8192 / 64 = 160` 个。capacity 是为了让每个专家的张量形状固定，便于编译和批处理
- **straggler**：all-to-all 要等最慢的那张卡。某个专家拿到的 token 远多于平均值，它所在的卡最晚算完，所有卡都要等它，这是负载均衡在系统上的意义
- **额外随机性**：丢弃在 batch 级别发生，所以同一 batch 里别人的请求可能挤掉某个用户的 token

```quiz
多选：一层 MoE 有 32 个专家、top-2，一个 batch 有 2048 个 token，capacity factor = 1.0。哪些说法正确？
- [x] 每个专家最多接收 `1.0 × 2048 × 2 / 32 = 128` 个 token
- [x] 如果某个专家被分到 200 个 token，多出的 72 个在这一层被丢弃，只走残差
- [ ] 被丢弃的 token 会自动改派给分数第三高的专家，所以不影响结果
- [x] 专家并行时，负载最重的那张卡决定这一层 all-to-all 之后要等多久
> 容量 = capacity factor × token 数 × k / 专家数 = 128。超出容量的 token 在这一层不经过任何专家，输出只剩残差；all-to-all 是同步的，最慢的卡拖住所有卡。
> 标准实现不会把超出的 token 改派给别的专家，直接丢弃；dropless 实现（如 MegaBlocks）才完全不丢。
```
- **dropless**：MegaBlocks 这类框架用块稀疏 matmul，允许每个专家处理不同数量的 token，不再需要容量上限，也就不丢 token

---

## 10. 稳定性和微调

**路由器的稳定性**：softmax 容易出数值问题，MoE 又在路由器里加了一个。Zoph et al. 2022 的 bf16 例子：

```
10 个 logit = 128，1 个 logit = 128.5；softmax 先减最大值
正确：         1 / (1 + 10·exp(−0.5)) = 1 / 7.07 ≈ 0.142
bf16 舍入成 128：1 / (1 + 10·exp(0))   = 1 / 11   ≈ 0.091     ← 0.5 的误差让输出变了 36%
```

解决：路由器单独用 fp32；加 router z-loss `L_z(x) = (1/B) Σ_{i=1}^{B} (log Σ_{j=1}^{N} e^{x_j^(i)})²`，压低 logit。OLMoE 消融：z-loss 权重 0.001 时曲线平滑，去掉后 loss 频繁出现尖峰。

**微调过拟合**：参数多，小数据上容易过拟合。SuperGLUE CB 上，从图上读，稀疏模型训练集到 100、验证集在 91 左右，dense 验证集在 94 左右。

两种解决办法：Zoph et al. 只微调非 MoE 部分（只调 MoE 参数最差，只调 attention 或非 MoE 部分和全调差不多）；DeepSeek 用大量数据，140 万条 SFT，主要是中英文。

```quiz
单选：路由器有 10 个 logit 是 128、1 个是 128.5。用 bf16 存时 128.5 被舍入成 128，那个最大专家的 softmax 概率会从约 0.142 变成多少？为什么？
- [ ] 仍约 0.142，因为 softmax 先减最大值，舍入不影响结果
- [x] 约 0.091，因为 bf16 在 128 附近间隔为 1，0.5 的差距被舍掉，11 个 logit 变成一样大
- [ ] 约 0.5，因为舍入后它和其他专家一样大
- [ ] 约 1.0，因为 bf16 下溢导致其他专家概率变成 0
> bf16 只有 7 位 fraction，在 128 到 256 之间相邻两个数差 1，128.5 存不下，变成 128。于是 11 个 logit 完全相同，每个概率都是 `1/11 ≈ 0.091`，输出变了约 36%。这就是路由器要单独用 fp32、再加 router z-loss 压低 logit 的原因。
> 减最大值只能防溢出，挡不住输入本身已经被舍入；11 个相等时每个是 1/11 而不是 0.5；这里的问题是精度（舍入），不是范围（下溢）。
```

---

## 11. Upcycling

问题：能不能用训练好的 dense 模型初始化 MoE？做法：把 MLP 复制成多个专家，路由器随机初始化，继续训练，随机路由让各副本逐渐分化。

| 例子 | 设置 | 结果 |
| --- | --- | --- |
| MiniCPM | MiniCPM-2.4B → MiniCPM-MoE（13.6B），8 专家、top-2、约 4B 激活，约 520B token | MMLU 53.46 → 58.90，GSM8K 53.83 → 61.56 |
| Qwen MoE | Qwen 1.8B → Qwen1.5-MoE-A2.7B，60 专家、4 共享、top-4 | 结构类似 DeepSeekMoE，最早被确认成功的 upcycling 之一 |

老师说今年没见过新的 upcycling 模型，现在都直接从头训 MoE。

---

## 12. DeepSeek MoE V1 → V2 → V3

| 版本 | 总 / 激活 | 专家 | 新东西 |
| --- | --- | --- | --- |
| V1 | 16B / 2.8B | 2 共享 + 64 细粒度（1/4 大小），激活 6 | 标准 top-k + 专家级和设备级辅助损失，现代 MoE 的原型 |
| V2 | 236B / 21B | 2 共享 + 160 细粒度，激活 6 | top-M 设备路由（每个 token 的专家最多在 M 个设备上）；通信平衡损失（收和发都平衡） |
| V3 | 671B / 37B | 1 共享 + 256 细粒度，激活 8 | sigmoid 打分 + 选中后归一化 + top-M；每专家 bias + 序列级辅助损失 |

V2 的两个新东西都是为系统服务的。老师的观点：训练成功的语言模型要同时照顾深度学习和系统。V3 的门控是 s_{i,t} = Sigmoid(u_tᵀ e_i)，按第 8 节加 bias 选出 top-K_r 后，在选中的专家里归一化。

### MLA（Multi-head Latent Attention）

问题：KV cache 太大。做法：先把输入压到低维 latent，再从 latent 算 K 和 V。

```
c_t^KV = W^DKV h_t       ← 只缓存这个
k_t^C  = W^UK c_t^KV
v_t^C  = W^UV c_t^KV
```

- W^UK 可以合并进 Q 的投影：⟨h W^Q, W^UK c⟩ = ⟨h W^Q W^UK, c⟩，推理时不用还原 K
- **省多少**（DeepSeek V2 / V3 的配置）：128 个头，每头 K、V 各 128 维，latent 维度 `d_c = 512`，另加 64 维共享的 RoPE key。每个 token 每层缓存 `512 + 64 = 576` 个数；同配置的 MHA 要 `2 × 128 × 128 = 32768` 个，约 **57 倍**。V3 有 61 层，bf16 下每个 token 的 KV cache 约 `576 × 61 × 2 B ≈ 70 KB`
- Q 也压缩（c_t^Q = W^DQ h_t），为了训练时省内存
- 和 RoPE 冲突：变成 ⟨h W^Q R_q R_k W^UK, c⟩，和位置有关的旋转矩阵夹在中间，W^UK 没法提前合并。解决：另外留几个不走 latent 的 key 维度，只在这几维上做 RoPE

### MTP（Multi-Token Prediction）

用小的额外模块（每个是一个 Transformer block）预测后面的 token，DeepSeek V3 只多预测 1 个。好处：统计上可能帮助预测；系统上相当于自带 speculative decoding（推理部分由 Percy 讲）。

---

## 自测题

> [!question]- (QKᵀ)V 和 Q(KᵀV) 的代价分别是多少？n = 128K、d = 128 时相差多少倍？
> 按只数乘法的计法：$(QK^\top)V$ 是 $n^2 d_k + n^2 d_v = 2 \times 131072^2 \times 128 \approx 4.40\text{e}12$；$Q(K^\top V)$ 是 $2 n d_v d_k = 2 \times 131072 \times 128 \times 128 \approx 4.29\text{e}9$。比值 = n / d = 131072 / 128 = 1024 倍。

> [!question]- 写出线性注意力、Mamba-2、Gated DeltaNet 的状态更新式，γ_t、β_t、(I − β_t k_t k_tᵀ) 各起什么作用？
> - 线性注意力：$S_t = S_{t-1} + k_t v_t^\top$
> - Mamba-2：$S_t = \gamma_t S_{t-1} + k_t v_t^\top$
> - Gated DeltaNet：$S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$
>
> γ_t 是遗忘门，决定旧状态保留多少；β_t 是输入门，β = 0 表示这一步不写入；$(I - \beta_t k_t k_t^\top)$ 在写入前擦掉状态里沿当前 key 方向的旧内容（k 没有单位归一化，所以只是近似投影）。

> [!question]- 为什么门只依赖 x_t 时，训练还能并行？
> γ_t、β_t 只由当前输入 x_t 算出，不依赖前一步的状态，所以能对所有位置提前并行算好。这样并行形式和循环形式的对偶性还在，训练时仍可写成大矩阵运算。

> [!question]- s = [0.5, 0.3, 0.15, 0.05]、K = 2 时，DeepSeek V1-2 和 Mixtral 的门控权重分别是多少？
> 都选专家 0 和 1。DeepSeek V1-2 先 softmax 后 top-k，g = [0.50, 0.30, 0, 0]，权重和 0.8；Mixtral 在 top-k 之后再归一化，g = [0.625, 0.375, 0, 0]，权重和 1。

> [!question]- f = [0.7, 0.1, 0.1, 0.1]、P = [0.6, 0.2, 0.1, 0.1] 时，Switch 平衡损失和对 P_i 的梯度是多少？
> $\text{loss} = \alpha \cdot 4 \cdot (0.42 + 0.02 + 0.01 + 0.01) = 1.84\alpha$（完全均匀时最小，为 1.00α）。$\partial \text{loss} / \partial P_i = \alpha N f_i$：专家 0 是 2.8α，专家 1–3 是 0.4α。用得越多的专家被压得越狠。

> [!question]- DeepSeek V1、V2、V3 在专家数、路由、负载平衡上有什么区别？
> - V1（16B / 2.8B 激活）：2 共享 + 64 细粒度专家，激活 6 个；标准 top-k，加专家级和设备级辅助损失。
> - V2（236B / 21B）：2 共享 + 160 细粒度，激活 6 个；新增 top-M 设备路由（每个 token 的专家最多分布在 M 个设备上）和通信平衡损失。
> - V3（671B / 37B）：1 共享 + 256 细粒度，激活 8 个；sigmoid 打分、选中后归一化、top-M；用每专家 bias 做平衡，另加序列级辅助损失。

> [!question]- MLA 为什么能缩小 KV cache？为什么和 RoPE 冲突？
> MLA 先把输入压成低维向量 $c_t^{KV} = W^{DKV} h_t$，KV cache 只存 c，K、V 由 c 算出；$W^{UK}$ 还能合并进 Q 的投影，推理时不用还原 K。加上 RoPE 后内积变成 $\langle h W^Q R_q R_k W^{UK}, c \rangle$，和位置有关的旋转矩阵夹在中间，$W^{UK}$ 没法提前合并。解决办法是另外留几维不走压缩的 key，只在这几维上做 RoPE。
