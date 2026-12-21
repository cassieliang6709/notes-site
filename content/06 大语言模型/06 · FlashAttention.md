---
title: 长文本注意力为什么这么慢，FlashAttention 怎么绕开显存搬运？
aliases: [FlashAttention]
description: 从显存带宽墙、Online Softmax 分块到 FA1–FA4 演进
tags: [FlashAttention, attention, online softmax, GPU, AI-Infra]
source: Dao et al. FlashAttention (arXiv 2205.14135), FlashAttention-2 (2307.08691), FlashAttention-3 (2407.08608), Milakov & Gimelshein 2018, Stanford CS336 Lecture 5
updated: 2026-12-21
---

TL;DR：长文本注意力算得慢，症结在于把句长平方大小的中间矩阵在大显存里来回搬了三趟；FlashAttention 把数据切成小块搬进紧贴计算核心的片上缓存一次算完，让中间矩阵永远不落回大显存。

1. 显卡里有两种内存：容量大但路程远的大显存（HBM），和紧贴计算核心、速度极快但容量很小的片上缓存（SRAM）。标准注意力要把全句两两配对的打分表和概率表在大显存里反复读写，句子一拉长，计算核心大多在空等搬运，显存容量也会迅速耗尽。
2. 矩阵乘法早就支持分块算，卡住注意力分块的拦路虎是归一化（Softmax）——为了防止指数算爆，必须先扫完整行找到最大值再算概率。研究者发现只要边读边记当前最大值，遇到更大的数就乘一个不超过一的修正因子换算旧累加和，这叫在线归一化（Online Softmax），不用回头重读，结果与两遍算法完全精确一致。
3. 反向求梯度需要用到概率表，传统写法不得不在大显存里存下整张句长平方的矩阵。FlashAttention 前向只给每行存一个汇总数，反向时把输入小块重新搬进片上缓存现算概率表，宁可多做一成出头的计算，换来大显存读写砍掉近九成，实测反而快了好几倍。
4. 从第一代到第四代，数学公式从未改变，每一代都在追着新显卡冒出的瓶颈跑：先消除大显存搬运，再拆并行填满闲置计算核心，接着用异步指令把指数和搬运藏进矩阵乘，到了新架构又用普通乘法单元绕开指数硬件上限。

> 前置：[[05 · GPU 与 Kernel|GPU 与 Kernel]]、[[02 · Transformer 架构|Transformer 架构]]

## 显存搬运为什么拖垮注意力

2017 年 Transformer 架构发表后，模型效果一路上涨，工程师很快撞上一堵看不见的墙：只要把输入句子拉长，显卡的计算核心大多在发呆，耗时暴涨，显存也动不动爆掉。

原因藏在 GPU 的两级存储结构里。容量几十 GB 的大显存（HBM）离计算单元远、带宽低；紧贴计算核心的片上高速缓存（SRAM）速度快一个量级，但单个计算核心只能分到一两百 KB。

单个注意力头拿到查询 `Q`、键 `K`、值 `V`（形状都是 `[N, d]`，`N` 是序列长度，`d` 是单头维度），标准实现会拆成三个独立核函数依次执行：

1. 算分数矩阵：执行 `S = Q @ K.T / sqrt(d)`，把 `N × N` 的分数矩阵写回 HBM。
2. 做行归一化：从 HBM 读出完整 `S`，算完掩码和 `P = softmax(S)`，再把 `N × N` 的概率矩阵写回 HBM。
3. 加权求输出：再次从 HBM 读出完整 `P`，算 `O = P @ V` 并写回输出。

→ 读入 `Q, K, V` 和写出 `O` 只搬 `Θ(Nd)` 个元素，读写 `S` 和 `P` 却要搬 `Θ(N²)`。

![标准注意力 3 趟 HBM 往返 vs FlashAttention 片上 SRAM 分块一次算完对比图](../assets/fa-hbm-vs-sram.svg)

一旦句子拉长，平方项迅速压倒一切。以 8K 序列、32 个头、FP16 精度为例，单层单条样本的 `S` 就要占 `8192² × 2 × 32 = 4 GiB`，要在 HBM 里往返多趟；训练时还得把完整 `P` 存下来给反向用，额外显存同样是 `O(N²)`。

对照 [[05 · GPU 与 Kernel|GPU 与 Kernel]] 里的 Roofline 模型，两端的矩阵乘算术强度很高，能吃满 Tensor Core；夹在中间的 Softmax、掩码和 Dropout 每个元素只做几次运算，完全卡在显存带宽上。

2022 年 Tri Dao 团队在 A100 上实测 GPT-2 medium（序列长 1024，前向加反向）：标准注意力做 66.6 GFLOPs、读写 HBM 40.3 GB、用时 41.7 ms；FlashAttention 做 75.2 GFLOPs，**多算了 13%**，HBM 读写却压缩到 4.4 GB，用时掉到 7.3 ms，反而快了 5.7 倍。出路很明确：把三步融成一个核函数，按小块搬进片上 SRAM 一次算完，让 `S` 和 `P` 永远不完整地出现在 HBM 里。

## 拦路虎：分块卡在 Softmax

矩阵乘法早就有一套成熟的分块算法（tiling），大矩阵切成小砖块搬进片上缓存，乘完累加即可。工程师当年想把这套做法直接搬到注意力上，偏偏卡在了中间的 Softmax。

直接按定义写 `exp(x) / sum(exp(x))` 在半精度下立刻会溢出：

```python
import torch
x = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float16)
print("naive fp16:", (x.exp() / x.exp().sum()).tolist())
print("safe  fp16:", torch.softmax(x, -1).tolist())
```

```text
naive fp16: [0.0, nan, nan]
safe  fp16: [0.0, 4.5418739318847656e-05, 1.0]
```

FP16 最大只能表示 65504，`e²⁰` 已经超过上限变成 `inf`，`inf / inf` 直接产出 `nan`（浮点范围见 [[01 · 信息的表示|信息的表示]]）。实际工程都改用数值稳定的 **Safe Softmax**，先把整行减去最大值 `m` 再算指数：

$$m = \max_j x_j,\qquad d = \sum_j e^{x_j - m},\qquad y_i = \frac{e^{x_i - m}}{d}$$

减完最大值后所有指数都不超过 0，彻底避开了上溢，代价是要扫三遍整行数据：

1. 求最大值：扫完整行确定全局最大值 `m`。
2. 算分母：拿到全局 `m` 后再扫一遍累加指数和 `d`。
3. 归一化：再扫一遍除以 `d` 得到概率。

→ 注意力里的一行对应一个查询对全部 `N` 个键的打分。算分母必须等全局最大值出炉，看起来非得先把整行 `S` 全部算完不可，分块的路像是被堵死了。

## Online Softmax：边读边换基准

2018 年，NVIDIA 研究员 Maxim Milakov 和 Natalia Gimelshein 找到了一条绕过限制的路：不必等扫完整行再定最大值，先拿目前见过的最大值算着，遇到更大的数就乘一个修正因子把旧累加和换到新基准。

算法只维护两个状态 `(m, d)`，初值设为 `m = -∞`、`d = 0`。每读入一个新元素 `x`，按两行公式更新：

$$m_{\text{new}} = \max(m, x),\qquad d \leftarrow d \cdot e^{m - m_{\text{new}}} + e^{x - m_{\text{new}}}$$

修正因子 `exp(m - m_new)` 的道理一步就通：旧的 `d` 里每一项原本是 `exp(x_j - m)`，整体乘上 `exp(m - m_new)` 后，指数相加正好变成 `exp(x_j - m_new)`。基准就这样无缝换到了新的最大值，不用回头重读任何数据；因为 `m_new >= m`，这个因子恒不超过 1，不会溢出。

![Online Softmax 遇到更大值时用 exp(m_old - m_new) 增量修正分母与输出图](../assets/fa-online-softmax.svg)

拿 `x = [1, 3, 2]` 走一遍，核对单遍结果与两遍算法是否一致：

```python
import math
x = [1.0, 3.0, 2.0]
m, d = float("-inf"), 0.0
for xi in x:
    m_new = max(m, xi)
    d = d * math.exp(m - m_new) + math.exp(xi - m_new)   # 先把旧和换到新基准，再加新项
    m = m_new
    print(f"read {xi:.0f}: m={m:.0f} d={d:.4f}")
print(f"two-pass d={sum(math.exp(v - max(x)) for v in x):.4f}")
print("softmax", [round(math.exp(v - m) / d, 3) for v in x])
```

```text
read 1: m=1 d=1.0000
read 3: m=3 d=1.1353
read 2: m=3 d=1.5032
two-pass d=1.5032
softmax [0.09, 0.665, 0.245]
```

读到 3 时最大值刷新，旧的 `d = 1` 乘上 `e^(1-3) = 0.1353` 再加 1，结果与两遍算法分毫不差。

这个状态还满足**结合律**，支持两两合并。两段数据各自算出 `(m_a, d_a)` 和 `(m_b, d_b)`，令 `m = max(m_a, m_b)`，合并分母就是 `d_a · exp(m_a - m) + d_b · exp(m_b - m)`；把 `[1, 3]` 和 `[2]` 分开算再合并，得到的还是 `1.5032`。

→ 只要合并满足结合律，数据就能任意切块、按任意顺序甚至由多个线程块并行算完再拼起来，这正是分块注意力需要的性质。

```quiz
单选：对 `x = [2, 1, 4]` 做 online softmax。读完前两个数后 `m = 2`、`d = 1 + e^(-1) ≈ 1.368`。读到 4 之后 d 是多少？
- [ ] `1.368 + 1 = 2.368`
- [x] `1.368 × e^(-2) + 1 ≈ 1.185`
- [ ] `1.368 × e^(2) + 1 ≈ 11.11`
- [ ] `e^(-2) + 1 ≈ 1.135`
> 新最大值是 4，旧的 d 以 2 为基准，要乘 `e^(2−4)` 换到新基准，再加新元素的 `e^(4−4) = 1`。对照两遍算法 `e^(-2) + e^(-3) + 1 ≈ 1.185`，一致。
> 直接相加是忘了换基准；乘 `e^2` 是把修正方向弄反了；只算 `e^(-2) + 1` 丢掉了第二个元素。
```

## 片上分块：输出与分母同步更新

2022 年 Tri Dao 团队沿着 Online Softmax 往前再跨一步：注意力要的输出是 `O = P V`，并非概率矩阵 `P` 本身。`O` 的每一行是 `V` 按权重加权的和，分子 `Σ_j exp(s_j - m) v_j` 与分母 `l` 共用同一个基准 `m`，因此能用同一个修正因子同步更新。

把 `K`、`V` 沿序列切成大小为 `B_c` 的块，固定一个 `Q` 块 `Q_i` 留在片上，逐个处理每个 KV 块：

1. 算片上分块分数：`S_j = Q_i K_j^T / sqrt(d)`，大小 `[B_r, B_c]`，全程留在片上不落 HBM。
2. 更新基准与权重：`m_new = max(m, rowmax(S_j))`，算修正因子 `α = exp(m - m_new)` 和未归一化权重 `P_j = exp(S_j - m_new)`。
3. 同步修正并累加：`l ← l · α + rowsum(P_j)`，`O_i ← O_i · α + P_j V_j`。
4. 扫完所有 KV 块收尾：统一执行一次 `O_i ← O_i / l`，同时存下每行的汇总数 `L = m + log(l)`。

用 `float64` 验证分块写法与标准实现是否一致（序列长 1024，每次只看 128 个键）：

```python
import torch
torch.manual_seed(0)
N, d, Bc = 1024, 64, 128
q, k, v = (torch.randn(N, d, dtype=torch.float64) for _ in range(3))

def standard(q, k, v):
    S = q @ k.T / d**0.5                     # 完整的 N×N
    return torch.softmax(S, -1) @ v

def blocked(q, k, v, Bc):
    m = torch.full((N, 1), float("-inf"), dtype=q.dtype)
    l = torch.zeros(N, 1, dtype=q.dtype)
    o = torch.zeros_like(q)
    for j in range(0, N, Bc):
        S = q @ k[j:j+Bc].T / d**0.5         # 任一时刻只有 N×Bc 的分数
        m_new = torch.maximum(m, S.amax(-1, keepdim=True))
        alpha = torch.exp(m - m_new)          # 旧状态换到新基准
        P = torch.exp(S - m_new)
        l = l * alpha + P.sum(-1, keepdim=True)
        o = o * alpha + P @ v[j:j+Bc]
        m = m_new
    return o / l, m + torch.log(l)            # 顺便返回每行的 logsumexp，反向要用

out, lse = blocked(q, k, v, Bc)
print("max |diff| =", (out - standard(q, k, v)).abs().max().item())
```

```text
max |diff| = 7.771561172376096e-16
```

差异落在 `1e-16` 量级，只来自浮点加法顺序不同。**FlashAttention 算的是精确注意力，没有任何近似**，改变的只是计算和访存顺序。

在 GPU 上，每个线程块守着一个 `Q_i`、`O_i`、`m`、`l` 待在共享内存和寄存器里，`K_j`、`V_j` 逐块搬进来用完就扔。单次内层循环要同时装下 `Q`、`O`、`K`、`V` 四个块，占用约 `4 · B · d <= M`（`M` 是单个 SM 的可用 SRAM 元素数），FA1 论文取 `B_c = ceil(M / 4d)`、`B_r = min(B_c, d)`。

以 `M = 49152` 个 FP32（192 KB）、`d = 64` 为例，块大小约 `B_c = 192`、`B_r = 64`；单头维度越大，单块能放的行数就越小。实际核函数还要预留寄存器和双缓冲空间，FA2 会在 `{64, 128} × {64, 128}` 里按 `d` 手调选定。

工程落地还要避开三个边界坑：

1. 全掩码行防 NaN：某一行全部被掩码遮住（如全占位符行）时 `m_new = -∞`，直接算 `exp(-∞ - (-∞))` 会出 `nan`，必须单独判断跳过修正。
2. 累加器保精度：即使输入是 BF16 或 FP16，累加器 `O` 和 `l` 也必须用 FP32 保存，防止长序列下舍入误差滚大。
3. 换底提速：GPU 算 `exp2` 比自然指数 `exp` 更快，提前把 `log2(e)` 乘进缩放系数 `1 / sqrt(d)` 就能直接走 `exp2`。

```quiz
单选：分块 attention 处理到新的 KV 块时，这一块的最大值比之前的 m 更大。对已经累加好的 l 和 O 应该怎么做？
- [ ] 丢弃之前的结果，从第一个块开始按新最大值重算
- [x] 两者都乘上 `exp(m_old − m_new)`，再加上新块的贡献
- [ ] 不用处理，减最大值只是为了数值稳定，用哪个最大值都一样
- [ ] 只修正 l，O 在收尾除以 l 时会自动修正
> 旧的 l 和 O 都是按 m_old 累加的，乘同一个因子就换到新基准，不用回头重算。
> 重算会失去分块的意义；最终比值确实和基准无关，但同一个累加量里新旧两部分必须用同一基准；O 里的旧项同样按旧基准累积，只修 l 会让分子分母基准不一致。
```

## 访存账本与反向现算

FA1 论文按序列长 `N`、单头维度 `d`、片上 SRAM 容量 `M`（`d <= M <= Nd`）给出了两套方案的 IO 账本：

1. 标准注意力：HBM 访问量 `Θ(Nd + N²)`，训练额外显存 `O(N²)`（存放完整 `S` 和 `P`）。
2. FlashAttention：HBM 访问量降为 `Θ(N²d² / M)`，训练额外显存缩到 `O(N)`（每行只存一个数）。

按 FA1 的循环顺序（外层遍历 KV 块、内层遍历 Q 块）很好推导：每个 KV 块只读一遍共 `Θ(Nd)`；共有 `N / B_c = Θ(Nd / M)` 个 KV 块，每轮扫一遍全部 Q 和 O 花 `Θ(Nd)`，乘起来就是 `Θ(N²d² / M)`。当 `d = 64–128`、SRAM 约 100 KB 时，`d² / M` 远小于 1，总访存比 `N²` 少一个量级，论文还证明这个量级对精确注意力已经最优。

前文 A100 实测正是这份账本的体现：它把 [[05 · GPU 与 Kernel|GPU 与 Kernel]] 里的三招——分块（tiling）、算子融合（fusion）和重算——组合到了一起，把 HBM 读写从 40.3 GB 砍到 4.4 GB（约 1/9）。

需要注意一个常见误解：FlashAttention 没有降低计算复杂度，总计算量仍是 `O(N²d)`，长序列下算力开销仍按平方增长。它降的是大显存访存与显存占用；想压低计算量本身，要换稀疏、线性或滑动窗口注意力（见 [[03 · 注意力变体与 MoE|注意力变体与 MoE]]）。

```quiz
多选：关于 FlashAttention，哪些说法正确？
- [x] 它的 FLOPs 比标准 attention 更多
- [x] 它算的是精确 attention，与标准实现只有浮点运算顺序带来的差异
- [ ] 它把 attention 的计算量降到了序列长度的线性
- [x] 额外显存从 O(N²) 降到 O(N)，这是长上下文能训练的关键之一
- [ ] 它的块越大越好，块大小只受序列长度 N 限制
> 多出的 FLOPs 来自反向重算；换来的是 HBM 读写降到约 1/9、显存只需每行一个数。结果在数学上与标准 attention 相同。
> 计算量仍是平方，省的是访存不是 FLOPs；块大小受 SRAM 容量 M 和 head dim d 限制，与 N 无关，N 只决定切成多少块。
```

### 反向传播：只存一个汇总数，片上现算 P

反向求 `dV`、`dP` 和 `dS` 都要用到概率矩阵 `P`，标准写法只能把整张 `N × N` 的 `P` 留在 HBM 里。FlashAttention 前向只存输出 `O` 和每行一个汇总数——**logsumexp** `L = m + log(l)`，反向时重读 `Q`、`K` 小块，在片上算出 `S` 后用 `P = exp(S - L)` 现还原出对应小块：

```python
S = q @ k.T / d**0.5
P_recomp = torch.exp(S - lse)                 # 只用前向存下的 lse，不需要 m、l 分开存
print("recomputed P matches softmax:", torch.allclose(P_recomp, torch.softmax(S, -1)))
print("lse shape", tuple(lse.shape))
```

```text
recomputed P matches softmax: True
lse shape (1024, 1)
```

上面承接前一小节的张量，为了核对一次性算了完整 `S`，真实核函数同样逐块在片上计算。一个 `[N, 1]` 的向量就概括了整行归一化信息。

多算一遍反而更快，因为多出来的 `Q K^T` 和指数跑在算力充裕的 Tensor Core 上，省掉的却是卡住瓶颈的 `Θ(N²)` 显存写出与读回。这和 [[07 · 并行训练|并行训练]] 里的激活重算（Activation Checkpointing）正相反：激活重算拿时间换显存、会变慢，FlashAttention 重算的是便宜的矩阵乘、省掉的是昂贵的显存搬运，省显存的同时速度还更快。

反向的并行方向与前向调转：每个线程块固定一个 KV 块 `K_j, V_j`，遍历全部 Q 块，在寄存器里攒好 `dK_j`、`dV_j` 一次性写回 HBM；每个 `Q_i` 都会收到全部 KV 块的梯度贡献，因此 `dQ_i` 需要用 FP32 原子加（atomic add）累加到 HBM 缓冲区。

```quiz
单选：FlashAttention 反向需要注意力概率 P，它是怎么得到的？
- [ ] 前向把完整的 P 存进 HBM，反向直接读
- [ ] 前向把 P 压成 FP8 存下来，反向解压
- [x] 前向只存每行的 logsumexp L，反向重新读 Q、K 块，用 `exp(S − L)` 在片上现算
- [ ] 反向不需要 P，梯度只用 O 和 dO 就能算出来
> 只存 O(N) 的 L，反向现算 P，多一点算力，省掉大量 HBM 读写，整体更快。
> 存完整 P 正是要避免的 O(N²) 显存；压缩存储不是它的做法；dV 和 dS 都要用到 P。
```

## FA1 到 FA4：跟着新硬件换战场

FA1 消灭了大显存往返后，在 A100 上只跑到了峰值算力的 25%–40%。从 FA2 到 FA4，数学公式从未改变，每一代都是在扫平旧瓶颈后，追击新显卡架构上冒出的下一个上限。

![FA1 到 FA4 随硬件架构（Ampere → Hopper → Blackwell）的演进路线图](../assets/fa-evolution-1to4.svg)

### FA2（2023，A100）：减非矩阵乘，拆并行填满 SM

A100 的 BF16 矩阵乘峰值是 312 TFLOP/s，非矩阵乘的普通 FP32 只有 19.5 TFLOP/s，算一次缩放或除法相当于烧掉 16 次矩阵乘的代价。同时，FA1 按 `(batch, head)` 分派线程块，遇到 `batch = 1`、16 个头的长序列时只起 16 个块，A100 的 108 个 SM 大多数都在空转。

FA2 做了四项改动，比 FA1 快约 2 倍，把 A100 前向算力利用率推到约 73%：

1. 延迟除法：循环内只乘修正因子，全部 KV 块扫完收尾才除一次 `l`；反向只存 `L` 一个数。
2. 沿序列并行：网格维度改成 `(Q 块数, B · H)`。Softmax 逐行独立，不同 `Q` 块之间无需通信，单条长序列也能铺满全部 SM。
3. 反转循环顺序：改成外层固定 `Q`、内层扫 `KV`，`O_i` 全程留在寄存器里，只写回一次 HBM。
4. 重分 Warp：线程块内的 4 个 Warp 按 `Q` 的行切分，各自算独立几行，省掉 FA1 按 `K` 切分再经共享内存归约的开销。

到了推理的逐词生成阶段（Decode），每步只有 1 个新查询词，`Q` 方向切不出多个块，FA2 的并行又会失效。Flash-Decoding 利用结合律改为沿 KV 切分，每块算出局部 `(m, l, O)` 再合并，详见 [[11 · 推理系统|推理系统]]。

```quiz
单选：FA2 论文强调减少 rescale、除法这类非矩阵乘运算，哪怕它们只占总 FLOPs 的很小比例。原因是什么？
- [ ] 非矩阵乘运算要写 HBM，矩阵乘不用
- [x] A100 上非矩阵乘 FP32 吞吐只有矩阵乘的约 1/16，少量这类运算也会占掉可观的时间
- [ ] 除法在 GPU 上结果不精确
- [ ] 非矩阵乘运算只能由单个线程执行
> 312 对 19.5 TFLOP/s，每个非矩阵乘 FLOP 贵约 16 倍，所以把除法推迟到收尾、只存 L 都能明显提速。
> 这些运算在寄存器里完成，不涉及 HBM；精度不是问题；它们同样由大量线程并行执行，只是走 CUDA Core 而不是 Tensor Core。
```

### FA3（2024，H100）：让搬运、矩阵乘和指数同时跑

换到 Hopper 架构的 H100 SXM5，BF16 矩阵乘飙到 989 TFLOP/s，算指数的特殊函数单元（SFU）却只有约 3.9 TFLOP/s（每 SM 每周期 16 次 × 132 个 SM × 1.83 GHz），相差约 250 倍。单头维度 `d = 128` 时，矩阵乘 FLOPs 约是 `exp` 次数的 512 倍，算下来单是求指数的耗时就能占到矩阵乘的一半。

FA2 按固定顺序串行跑完：`读数据 → GEMM → Softmax → GEMM`，算 Softmax 时 Tensor Core 闲着，算 GEMM 时 SFU 闲着。

FA3 用上 Hopper 的异步硬件，在 H100 上跑出约 740 TFLOP/s（约 75% 利用率），比 FA2 再快 1.5–2 倍：

1. 异步搬运与乘加：TMA 硬件单元负责后台把块从 HBM 搬进共享内存，WGMMA 异步发出矩阵乘。
2. Warp 角色特化：把 Warp 拆成只发 TMA 的「生产者」和只做计算的「消费者」。
3. 双组乒乓（Ping-Pong）：两组消费者错开节拍，一组算 Softmax 时另一组正好做 GEMM，把指数耗时藏进矩阵乘背后。
4. 低精度扩展：支持 FP8 计算，并用 Hadamard 变换提前打散离群值，压低量化误差。

### FA4（B200）：绕开 SFU 与片上带宽上限

到了 Blackwell 架构的 B200，Tensor Core 吞吐又翻了一倍，SFU 和共享内存带宽却没有同步翻倍，求指数本身成了头号瓶颈。

FA4 用三招继续把算力榨出来，论文报告 B200 上 BF16 最高约 1613 TFLOP/s（约 71% 利用率）：

1. 软件模拟 `exp2`：把一部分指数运算交给普通 FMA 乘法单元，整数部分直接写进浮点指数位，小数部分用低次多项式拟合。
2. 有条件修正：只在最大值增长超过设定阈值时才缩放累加器 `O`，在修正开销和指数数值范围之间折中（数学上 `O` 和 `l` 始终共用同一基准、相除时抵消，工程误差只来自近似 `exp` 与舍入）。
3. 累加器迁入 TMEM：把累加器放进 Blackwell 新增的 Tensor Core 专用片上内存 TMEM，减轻共享内存带宽压力。

## 工程调用与常见暗坑

日常训练和推理大多不需要手写核函数。PyTorch 的 `F.scaled_dot_product_attention(q, k, v, is_causal=True)` 会按输入条件自动挑选 Flash 后端；也可以直接用官方 `flash_attn` 包的 `flash_attn_func(q, k, v, causal=True)`。

实际调用最容易踩两个暗坑：

1. 维度排布相反：PyTorch SDPA 接收 `(B, H, N, d)`，`flash_attn_func` 接收 `(B, N, H, d)`。当头数 `H` 和序列长 `N` 碰巧相等时，传错维度不会报错，模型会把头维度错当成序列维度做注意力，训练损失会卡死不降。
2. 静默回退慢后端：SDPA 的 Flash 后端只接受 CUDA 上的 FP16 或 BF16。如果传入 FP32 张量，PyTorch 会悄悄切回普通数学后端，不抛异常，显存却立刻退回 `O(N²)`、也没有加速。

分组查询注意力（GQA，多个查询头共享同一组 KV 头，见 [[03 · 注意力变体与 MoE|注意力变体与 MoE]]）在 FlashAttention 里实现极轻：前向时第 `h` 个查询头用 `h // g` 算一次指针偏移，直接读取对应 KV 头，完全不用复制 K、V，同组线程块的重复读大多直接命中 L2 缓存。

只有需要定制非标准注意力结构——比如新掩码模式、新位置偏置或在注意力里融合其他算子——才需要自己写核函数。前文的 `blocked` 函数就是完整骨架，改写成 Triton 时只需把外层循环变成网格（grid）、把 `q @ k.T` 换成 `tl.dot`，其余几乎逐行对应。

## 延伸阅读

- [Tri Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv 2205.14135)](https://arxiv.org/abs/2205.14135)
- [Tri Dao, FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv 2307.08691)](https://arxiv.org/abs/2307.08691)
- [Jay Shah et al., FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv 2407.08608)](https://arxiv.org/abs/2407.08608)
- [Maxim Milakov & Natalia Gimelshein, Online normalizer calculation for softmax (arXiv 1805.02867)](https://arxiv.org/abs/1805.02867)
- [Stanford CS336 Lecture 5 课件与 Assignment 2](https://github.com/stanford-cs336)
- [Dao-AILab 官方实现 flash-attention](https://github.com/Dao-AILab/flash-attention)

<details class="course-glossary">
<summary>术语速查</summary>

- `HBM`：显卡上的高带宽大显存，容量几十 GB 但离计算核心远，读写慢。
- `SRAM`：紧贴 GPU 计算核心的片上高速缓存，带宽极高，但单个核心只有约一两百 KB。
- `Safe Softmax`：先减去整行最大值再算指数的归一化写法，避免半精度下指数上溢成 NaN。
- `Online Softmax`：单遍扫描边读边记当前最大值，遇到更大值时用 `exp(m_old - m_new)` 修正旧累加和的精确算法。
- `logsumexp`：每行保存的一个汇总数 `m + log(l)`，反向传播时靠它在片上现算注意力概率矩阵。
- `SFU`：GPU 里专门计算指数、对数、三角函数等超越函数的特殊函数单元，吞吐远低于 Tensor Core。
- `TMA`：Hopper 架构新增的张量内存加速器，可在后台异步完成 HBM 与共享内存之间的多维块搬运。
- `TMEM`：Blackwell 架构为 Tensor Core 新增的专用片上内存，用来存放矩阵累加器以减轻共享内存带宽压力。

</details>
