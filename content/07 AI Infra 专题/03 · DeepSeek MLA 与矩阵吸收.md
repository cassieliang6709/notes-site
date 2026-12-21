---
title: MLA 怎么把 KV 缓存压小几倍，还能在推理时跳过解压？
aliases: [DeepSeek MLA 与矩阵吸收]
description: 低秩联合压缩向量、矩阵吸收结合律推导、解耦 RoPE 与可运行数值验证
tags: [AI-Infra, DeepSeek, MLA, KV cache, 矩阵吸收, RoPE]
updated: 2026-12-21
---

TL;DR：DeepSeek 提出的 MLA 先把每个词原本分散在几十个注意力头里的键和值合并压进一根极窄的共用向量存进显存，到逐词生成时再靠矩阵乘法结合律把还原步骤提前并进提问向量，既大幅缩小缓存，又跳过现场解压整段历史的大矩阵搬运。

1. 模型逐词生成回答时，会把前面每个词算好的键向量和值向量存进显存反复读取，这叫 KV 缓存。早期为了省显存，工程师让多个提问头共用同一份历史资料（叫分组查询注意力，GQA），但共用得越狠，模型表达力掉得越明显。
2. 多头潜在注意力（MLA）不减少注意力头数，而是把所有头的键和值联合压进一根很瘦的压缩向量存起来，每个头继续保留一套独立的还原权重。保留 128 个独立注意力头时，每词缓存占用不到同规格传统多头注意力的百分之二，比 8 头分组查询还小七成以上。
3. 逐词生成时如果先把整段历史的压缩向量全部还原回大矩阵再打分，省下来的显存会立刻被中间结果占满。利用矩阵乘法可以改括号位置的性质，把还原权重提前乘到当前单个提问向量上，这叫矩阵吸收，整段历史只需直接拿瘦向量算点积。
4. 给向量按位置做角度旋转（叫旋转位置编码，RoPE）会卡在提问向量和还原权重之间，让提前合并失效。DeepSeek 把负责记位置的极窄维度单独拆出来走旁路，不带位置的主体照常压缩和吸收，两路打分直接相加，兼顾低显存与精确位置感知。

> 前置：[[02 · Transformer 架构|Transformer 架构]]、[[03 · 注意力变体与 MoE|注意力变体与 MoE]]、[[11 · 推理系统|推理系统]]、[[05 · GPU 与 Kernel|GPU 与 Kernel]]

## 从 MHA 到 GQA 的表达力天花板

2017 年标准 Transformer 采用多头注意力（MHA），把每个词拆进几十个独立的头同时看前文。单个头过一次 Softmax 只能把注意力集中在一个方向上，拆成多头以后，同一个词在同一层里就能分工盯着语法主谓、代词指代、局部语义和远距离括号配对。

对话和文档上下文从 2K 拉长到 128K 后，这套设计的显存账很快撑不住了。逐词生成（Decode）每吐一个新词，都要把前面所有词的键（K）和值（V）从高带宽显存（HBM）完整读进片上缓存一遍，显存容量与访存带宽同时撞墙。

工程师顺着同一条思路试过两代压缩方案：

1. 多查询注意力（MQA，2019）：所有提问头（Q）强行共用唯一一份 K 和 V。KV 缓存体积直接缩到原来的 1/32 甚至更小，代价是训练稳定性变差、复杂任务质量可见下滑。
2. 分组查询注意力（GQA，2023）：把提问头分成若干组，每组共享一份 K 和 V，Llama-3 与 Qwen 系列多采用 32 个 Q 头配 8 个 KV 头的 4:1 分组。4 个提问头保留各自独立的查询权重，共用同一份历史资料库，KV 显存占用和 Decode 访存量同步省去 75%。

定头数与单头维度时，工程团队还要同时过算法和硬件两道关：

1. 算法甜点与计算单元匹配：单头维度过窄装不下复杂语义点积，行业实验普遍收敛在 `head_dim = 64` 或 `128`。GPU 的 Tensor Core 按 `16 × 16` 固定尺寸执行矩阵乘，FlashAttention 按 `64 / 128` 这种 2 的幂整箱搬进片上 SRAM；`128` 刚好拍满 8 次零浪费，设成 `100` 会多出 4 列零头，硬件被迫补 12 列零凑满第 7 次计算。
2. 张量并行（TP）整除约束：Q 头数和 KV 头数必须尽量是卡数（2 / 4 / 8）的整数倍。8 卡张量并行切分 32 个 Q 头时，8 个 KV 头正好每卡存 1 份零重复；如果 KV 头只有 4 个，每份 KV 必须同时拷贝给两张卡，8 张卡实际存出 8 份，省掉的显存被白白抵消一半。

→ GQA 把多头之间的冗余削减了一大截，但它直接靠减少 K、V 子空间数量换显存，一旦模型扩大到上百个头和十万级上下文，继续砍头数就会碰到表达力天花板。

## 低秩联合压缩与存储账本

2024 年 DeepSeek-V2 换了一个方向：既然几十上百个头的 K 和 V 在高维空间里存在大量线性相关性，就不再从「头数」上硬砍，而是从「维度」上做低秩联合压缩。

给定当前词的隐藏状态 $h_t \in \mathbb{R}^{d_{\text{model}}}$，MLA 用一个下投影矩阵 $W_{DKV}$ 把原本要分别算给所有头的 K 和 V 信息统一压进一根极瘦的联合潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$，经过一层 RMSNorm 后存入 KV 缓存：

$$c_t^{KV} = \text{RMSNorm}\big(h_t W_{DKV}\big) \in \mathbb{R}^{1 \times d_c}$$

需要还原时，第 $h$ 个头再用自己专属的升维权重 $W_{UK}^{(h)}$ 和 $W_{UV}^{(h)}$，从同一根 $c_t^{KV}$ 里分别展开该头的内容键向量和值向量：

$$k_t^{C,(h)} = c_t^{KV} W_{UK}^{(h)}, \qquad v_t^{C,(h)} = c_t^{KV} W_{UV}^{(h)}$$

DeepSeek-V2 与 DeepSeek-V3 还对查询端做了同样的低秩压缩（$c_t^Q = \text{RMSNorm}(h_t W_{DQ})$，宽度 `q_lora_rank = 1536`）。查询向量只在当前步用完即丢，不会写进 KV 缓存，压缩它的目的在于大幅削减 128 头模型在训练阶段的激活显存占用。

![MHA / GQA / MLA 单 token KV 缓存存储占用与低秩联合压缩路径对比图](../assets/infra07-mla-compress.svg)

以 DeepSeek-V3 实际规格（61 层、`hidden_size = 7168`、128 个注意力头、`d_nope = 128`、`d_v = 128`、潜向量维度 `d_c = 512`、解耦位置键维度 `d_r = 64`、BF16 每数 2 字节）核对三套架构的缓存账本：

1. 同规格 MHA（128 个 KV 头）：每层每词存 K 和 V 共 `2 × 128 × 128 = 32,768` 维（64 KiB/层），61 层合计 3,904 KiB/词，一条 128K 上下文请求单靠缓存就要吃掉 488.00 GiB，超过 6 张 80 GB 显卡的总显存。
2. 典型 GQA（8 个 KV 头）：每层每词存 `2 × 8 × 128 = 2,048` 维（4 KiB/层），61 层合计 244 KiB/词，128K 上下文降到 30.50 GiB。
3. DeepSeek MLA：每层每词只存 512 维潜向量 $c_t^{KV}$ 加 64 维全头共享的位置键 $k_t^R$，共 576 维（1.125 KiB/层），61 层合计 68.62 KiB/词，128K 上下文只要 8.58 GiB。

→ MLA 把单词缓存压到同规格 MHA 的 1.76%（压缩 56.9 倍、省去 98.2%），比 8 头 GQA 还要再省 71.9%；体积只相当于 2.25 个 KV 头，却完整保留了 128 个独立注意力头的还原能力。

```quiz
单选：DeepSeek-V3 对查询（Q）也做了 1536 维的低秩压缩，而推理时 Q 并不存入 KV 缓存。这一步的主要目的是什么？
- [ ] 把 Q 顺带塞进 KV 缓存里，省去下一次生成时的计算
- [x] 降低 128 头模型在训练阶段保存前向激活值的显存占用
- [ ] 让 Q 的维度和 512 维潜向量完全相等，方便直接做点积
- [ ] 绕开 RoPE 对查询向量的旋转限制
> Q 在推理时只对当前新词现算现用，不占 KV 缓存；但在反向传播训练阶段，128 个头直接从 7168 维投影出的大激活张量占用极高显存，先压成 1536 维潜向量可以大幅削减训练激活显存。
> Q 潜向量维度是 1536 而非 512；解耦 RoPE 的问题靠拆分位置旁路解决，与 Q 的低秩压缩无关。
```

## 矩阵吸收与结合律推导

把缓存压小 57 倍后，新的瓶颈马上浮出来：逐词生成每来一个新词，都要和前面 $L$ 个历史词算注意力。如果每一步都把缓存里 $L$ 行潜向量 $C_{KV} \in \mathbb{R}^{L \times 512}$ 全部乘上 128 个头的 $W_{UK}$ 和 $W_{UV}$，现场还原出完整的 $K$ 和 $V$，就会在显存里重新撑出两张 $L \times 16384$ 的巨型矩阵，把刚省下来的带宽和显存瞬间吐回去。

拆开一道小整数例子，就能看清怎么跳过解压。设历史长度 $L = 2$、完整维度 $d = 4$、压缩维度 $r = 2$：

1. 当前新词查询向量 $Q = [1, 0, 2, 1]$（尺寸 `1 × 4`）。
2. 缓存里的压缩矩阵 $C_{KV} = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix}$（尺寸 `2 × 2`，每行记下该历史词由几份模板拼成）。
3. 升维还原矩阵 $W_{UK} = \begin{bmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 1 & 2 \end{bmatrix}$（尺寸 `2 × 4`，两行分别是模板 A 和模板 B）。

按常规顺序先还原 $K = C_{KV} W_{UK}$：历史词 0 还原成 1 份模板 A 加 2 份模板 B 等于 `[1, 4, 2, 5]`，历史词 1 还原成 `[3, 7, 1, 5]`，再与 $Q$ 点积得到分数 `[10, 10]`。历史长度涨到 100,000 时，每步都要还原 100,000 行大向量。

换个括号位置就能把计算量从历史长度 $L$ 上彻底摘掉：先拿当前唯一 1 行 $Q$ 分别跟模板 A 和模板 B 算单价，得到吸收后的瘦查询向量 $Q' = Q W_{UK}^T = [2, 4]$（尺寸 `1 × 2`），再拿单价直接乘以每个历史词的模板份数 $Q' C_{KV}^T = [1 \times 2 + 2 \times 4,\; 3 \times 2 + 1 \times 4] = [10, 10]$。无论历史多长，吸收这一步永远只处理当前 1 行查询向量。

### K 侧与 V 侧双向吸收

把上面的直觉写成完整的单头矩阵形式（单步生成输入 1 个新词，历史长 $L$）：

1. K 侧把 $W_{UK}^{(h)T}$ 吸收进查询端：利用转置性质 $(AB)^T = B^T A^T$ 和乘法结合律，把括号从右边移到左边。
   $$s^{(h)} = \underbrace{q^{(h)}}_{1 \times d} \Big(\underbrace{C_{KV}}_{L \times d_c} \underbrace{W_{UK}^{(h)}}_{d_c \times d}\Big)^T = \Big(\underbrace{q^{(h)}}_{1 \times d} \underbrace{W_{UK}^{(h)T}}_{d \times d_c}\Big) \underbrace{C_{KV}^T}_{d_c \times L} = \underbrace{q'^{(h)}}_{1 \times d_c} \underbrace{C_{KV}^T}_{d_c \times L}$$
   展开矩阵 $K$（$L \times d$）从计算图里彻底消失。单步只需对当前 1 行 $q^{(h)}$ 乘一次 $W_{UK}^{(h)T}$，就能直接拿 $q'^{(h)}$ 去点乘压缩缓存。
2. V 侧把 $W_{UV}^{(h)}$ 吸收进输出投影 $W_O^{(h)}$：拿到 Softmax 注意力权重 $a^{(h)} \in \mathbb{R}^{1 \times L}$ 后，原本要先展开 $V = C_{KV} W_{UV}^{(h)}$ 再加权。同样挪动括号，先在 512 维潜空间里对缓存直接加权求和得到单行向量 $u^{(h)} = a^{(h)} C_{KV} \in \mathbb{R}^{1 \times d_c}$，再一次性乘进合并好的输出权重：
   $$y = \sum_{h=1}^{H} \Big(\big(a^{(h)} C_{KV}\big) W_{UV}^{(h)}\Big) W_O^{(h)} = \sum_{h=1}^{H} u^{(h)} \Big(W_{UV}^{(h)} W_O^{(h)}\Big)$$

### 为什么 Prefill 不做吸收，Decode 才做吸收

矩阵吸收在 Decode 阶段威力巨大，原因在于 Decode 卡在显存带宽。开启吸收后，128 个查询头全部共享读取同一份 512 维的 $C_{KV}$，整层从多头注意力变形为等价于 128 组共享单一 KV 的多查询结构（MQA），每读 1 字节缓存被 128 个头反复算 128 次，算术强度从 1.0 FLOP/Byte 一口气跳到 241.8 FLOP/Byte，逼近 H100 的 295 算力拐点。

到了预填充（Prefill）阶段，情况正好反过来。Prefill 一次算整段长度为 $T$ 的输入，瓶颈在算力而不是缓存读取；吸收模式下点积宽度从 `128 + 64 = 192` 拉宽到 `512 + 64 = 576`，加权求和宽度也从 `128` 变成 `512`，核心注意力计算量直接暴涨到显式解压路径的 3.40 倍。

→ 生产推理引擎（如 FlashMLA、vLLM 与 SGLang）对 MLA 拆出双路径执行：Prefill 阶段先显式解压出 128 维 K 和 V 走标准 [[06 · FlashAttention|FlashAttention]] 省算力，Decode 阶段切进矩阵吸收路径直读 576 维瘦缓存省带宽。

```quiz
单选：推理引擎部署 DeepSeek MLA 时，为什么通常只在 Decode 阶段启用矩阵吸收，而在长序列 Prefill 阶段改回显式解压出 K、V？
- [ ] Prefill 阶段历史缓存为空，矩阵结合律不成立
- [x] Prefill 受算力限制，吸收后注意力点积和加权维度从 192/128 暴涨到 576/512，核心计算量增加到约 3.4 倍
- [ ] Prefill 阶段使用了因果掩码，掩码会破坏矩阵吸收的等价性
- [ ] 显式解压只在 batch 大于 1 时精度更高，吸收模式有数值误差
> 矩阵吸收在数学上对任意序列长度都精确等价，但会把注意力内部点积维从 192 扩到 576、值加权维从 128 扩到 512。Decode 卡在显存带宽，吸收能省下 57 倍缓存读写并让 128 个头共享一份潜向量；Prefill 卡在算力，强行吸收反而多出 3.4 倍浮点运算拖慢首字延迟。
> 结合律与因果掩码都不受长度或阶段影响；两种路径在浮点精度范围内完全等价。
```

## 旋转位置编码冲突与解耦方案

如果没有位置编码，上面的双向矩阵吸收已经闭环。但现代大模型普遍采用旋转位置编码（RoPE）：把每个头的特征两两配对成二维平面上的向量，按词在句子里的位置 $m$ 逆时针旋转 $m\theta_i$ 度。第 $m$ 个词的查询和第 $n$ 个词的键算点积时，夹角差正好等于 $(m - n)\theta_i$，绝对位置在点积里自动抵消，只剩相对距离。

把 RoPE 直接套在 MLA 还原出来的键向量上，矩阵吸收立刻撞墙。第 $n$ 个历史词的得分会变成：

$$s_{m, n} = \big(R^{(m)} q_m\big) \big(R^{(n)} (c_n W_{UK})\big)^T = q_m R^{(m)T} R^{(n)} W_{UK}^T c_n^T$$

旋转矩阵 $R^{(n)}$ 夹在 $q_m$ 和 $W_{UK}^T$ 中间，引发两个硬冲突：

1. 随历史位置变化：第 0 个词转 0°，第 1 个词转 $\theta$，第 2 个词转 $2\theta$，每个历史词对应的旋转矩阵都不一样，无法用一个固定变换提前并进单个当前查询向量。
2. 矩阵乘法不满足交换律：一般情形下 $R^{(n)} W_{UK}^T \neq W_{UK}^T R^{(n)}$，还原矩阵跨不过去旋转矩阵。拿前文整数例子试一下，把历史词 1 的前两维转 90° 后 `[3, 7, 1, 5]` 变成 `[-7, 3, 1, 5]`，真实得分变成 `[10, 0]`；如果跳过旋转强行吸收，会错算成 `[10, 10]`。

DeepSeek 给出的解法叫**解耦 RoPE（Decoupled RoPE）**：既然位置旋转和低秩压缩不能混在同一段维度里，就把查询和键拆成「纯内容主体段」和「极窄位置旁路段」拼接在一起。

1. 主体段（NoPE，每头 128 维）：完全不加 RoPE，由 $c_t^{KV}$ 和 $W_{UK}^{(h)}$ 还原，推理时无缝把 $W_{UK}^{(h)T}$ 吸收进 $q_t^{C,(h)}$。
2. 位置旁路段（RoPE，每头 64 维）：查询端每头各自从 $c_t^Q$ 投影出 64 维 $q_t^{R,(h)}$ 并按当前位置旋转；键端直接从隐藏状态 $h_t$ 投影出一根 64 维 $k_t^R$，按各自历史位置旋转后单独存进 KV 缓存，并且**全部 128 个头共享这同一根 64 维向量**。

按分块矩阵乘法展开拼接后的点积，总打分自然拆成两路之和：

$$\text{Score}^{(h)} = \frac{1}{\sqrt{d_{\text{nope}} + d_{\text{rope}}}} \Big(\underbrace{\big(q_t^{C,(h)} W_{UK}^{(h)T}\big)}_{1 \times d_c} \underbrace{C_{KV}^T}_{d_c \times L} \;+\; \underbrace{q_t^{R,(h)}}_{1 \times d_r} \underbrace{K_{\text{rope}}^T}_{d_r \times L}\Big)$$

![推理期矩阵吸收（把 W_UK 合并进 W_Q）与解耦 RoPE 双路拼接数据流图](../assets/infra07-mla-absorption.svg)

常规模型里也常见 NoPE 与 RoPE 混用，但出发点与 MLA 不同。GPT-NeoX、Phi-3 和 GLM-4 在同一个头内只对前 25%–50% 维度做部分旋转（Partial RoPE），主要为了省计算和稳定超长外推；Llama 4 的 `iRoPE` 则是跨层交错排布，每 4 层里 3 层用 RoPE 配滑动窗口看局部、1 层用纯 NoPE 看全局，避免超长距离旋转衰减。MLA 把维度拆成 NoPE + 共享 RoPE，核心工程目标是把挡路的 $R^{(n)}$ 移出压缩主路，只多花 64 维缓存就重新解锁了矩阵吸收。

```quiz
单选：为什么常规 RoPE 直接施加在 MLA 还原后的 Key 上会导致矩阵吸收失效？
- [ ] RoPE 会改变向量的总长度，破坏 Softmax 数值稳定
- [x] 旋转矩阵随每个历史位置变化且与升维矩阵不可交换，无法把静态升维矩阵跨过旋转提前并入当前 Query
- [ ] RoPE 只能用在 64 维向量上，128 维向量无法两两配对旋转
- [ ] 旋转后的 Key 无法存进 BF16 格式的显存
> 吸收的前提是把静态矩阵 W_UK^T 挪到 Query 一侧先算；加上 RoPE 后，与历史下标 n 绑定的旋转矩阵 R^(n) 卡在 Query 和 W_UK^T 之间，且 R^(n) W_UK^T != W_UK^T R^(n)，结合律无法跨过它完成合并。
> RoPE 是正交变换，不改变向量模长；任何偶数维度都能做 RoPE，与 BF16 存储格式也没有冲突。
```

## 可运行数值验证与存储核算

下面这段脚本用纯 `numpy` 完整跑通多头 MLA 前向，同时验证两件事：直接对还原后的 Key 加 RoPE 强行吸收为什么会在 `pos > 0` 时算错，以及带 RMSNorm、解耦 RoPE、K 侧与 V 侧全矩阵吸收的 Decode 路径如何与显式解压的 Prefill 路径精确等价。

```python
import numpy as np

np.random.seed(42)
H, d_model, d_c, d_nope, d_rope, d_v, L = 4, 16, 6, 8, 4, 8, 5
h_q    = np.random.randn(1, d_model)
h_hist = np.random.randn(L, d_model)

W_DKV    = np.random.randn(d_model, d_c) / np.sqrt(d_model)
W_Q_nope = np.random.randn(H, d_model, d_nope) / np.sqrt(d_model)
W_UK     = np.random.randn(H, d_c, d_nope) / np.sqrt(d_c)
W_UV     = np.random.randn(H, d_c, d_v) / np.sqrt(d_c)
W_O      = np.random.randn(H, d_v, d_model) / np.sqrt(H * d_v)
W_Q_rope = np.random.randn(H, d_model, d_rope) / np.sqrt(d_model)
W_KR     = np.random.randn(d_model, d_rope) / np.sqrt(d_model)

def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)

def apply_rope(x, positions):
    out = np.zeros_like(x)
    half = x.shape[-1] // 2
    freqs = 1.0 / (10000.0 ** (np.arange(0, half) * 2.0 / x.shape[-1]))
    angles = np.outer(positions, freqs)
    c, s = np.cos(angles), np.sin(angles)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out

def softmax(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)

# 缓存内容：归一化后的共享潜向量 c_kv [L, d_c] 与全头共享 k_rope [L, d_rope]
c_kv   = rms_norm(h_hist @ W_DKV)
pos_q, pos_k = np.array([L]), np.arange(L)
k_rope = apply_rope(h_hist @ W_KR, pos_k)

# 1) 验证 RoPE 与线性映射不可交换（取第 0 个头对比）
q0 = h_q @ W_Q_nope[0]
k0 = c_kv @ W_UK[0]
s_rot_true = apply_rope(q0, pos_q) @ apply_rope(k0, pos_k).T
s_rot_bad  = (apply_rope(q0, pos_q) @ W_UK[0].T) @ c_kv.T
print(f"强行吸收带 RoPE 的 Key 最大误差: {np.max(np.abs(s_rot_true - s_rot_bad)):.4f}")
print(f"  pos=0 误差: {abs(s_rot_true[0,0] - s_rot_bad[0,0]):.1e},  pos=1 误差: {abs(s_rot_true[0,1] - s_rot_bad[0,1]):.4f}")

# 2) 多头 MLA 完整对照：路线 A（Prefill 显式解压）vs 路线 B（Decode 全矩阵吸收）
scale = 1.0 / np.sqrt(d_nope + d_rope)
y_explicit = np.zeros((1, d_model))
y_absorbed = np.zeros((1, d_model))

for h in range(H):
    qn = h_q @ W_Q_nope[h]
    qr = apply_rope(h_q @ W_Q_rope[h], pos_q)

    # 路线 A：先还原完整 K [L, d_nope] 和 V [L, d_v]，拼接后算标准注意力
    kn = c_kv @ W_UK[h]
    v  = c_kv @ W_UV[h]
    q_cat = np.concatenate([qn, qr], axis=-1)
    k_cat = np.concatenate([kn, k_rope], axis=-1)
    attn_a = softmax((q_cat @ k_cat.T) * scale)
    y_explicit += (attn_a @ v) @ W_O[h]

    # 路线 B：W_UK 吸收进 Q_nope，W_UV 吸收进 W_O，全程不生成 K 和 V
    q_abs  = qn @ W_UK[h].T
    scores = (q_abs @ c_kv.T + qr @ k_rope.T) * scale
    attn_b = softmax(scores)
    u_lat  = attn_b @ c_kv                     # [1, d_c]，直接在潜空间加权求和
    W_VO   = W_UV[h] @ W_O[h]                  # [d_c, d_model]，可离线预先合并
    y_absorbed += u_lat @ W_VO

print(f"多头 MLA 显式解压 vs 全矩阵吸收最大误差: {np.max(np.abs(y_explicit - y_absorbed)):.2e}")
```

```text
强行吸收带 RoPE 的 Key 最大误差: 1.8351
  pos=0 误差: 2.2e-16,  pos=1 误差: 0.8809
多头 MLA 显式解压 vs 全矩阵吸收最大误差: 3.89e-16
```

注意第 1 组输出里一个容易迷惑人的细节：`pos = 0` 时旋转角为 0，旋转矩阵退化成单位阵，所以第 0 个位置碰巧对得上（误差 `2.2e-16`），从 `pos = 1` 开始误差立刻飙到 `0.8809`。写单元测试只测单 token 序列会彻底漏掉这个 bug，必须测长度大于 1 的序列才能验出 RoPE 错位。

第二段脚本按 DeepSeek-V3 完整参数核对存储占用、Decode 缓存读取算术强度，以及 Prefill 显式解压与强行吸收的计算量反差：

```python
L_layers = 61
H = 128
d_nope, d_v, d_c, d_r = 128, 128, 512, 64
bpe = 2                                # BF16 每元素 2 字节
ctx = 128 * 1024                       # 128K 上下文

schemes = [
    ("MHA (128 KV 头)", 2 * H * d_nope),
    ("GQA (8 KV 头)  ", 2 * 8 * d_nope),
    ("MLA (512+64)   ", d_c + d_r),
]
print("=== DeepSeek-V3 规格（61 层 · 128 头 · BF16）KV 缓存账本 ===")
for name, elems in schemes:
    per_tok_kib = L_layers * elems * bpe / 1024
    ctx_gib = L_layers * elems * bpe * ctx / (1024 ** 3)
    print(f"{name}  {elems:5d} 维/层  {per_tok_kib:7.2f} KiB/tok  128K={ctx_gib:6.2f} GiB")

# 单层 Decode 缓存读取与算术强度（S=8192）
S = 8192
mha_flops = 2 * H * S * (d_nope + d_v)
mha_bytes = H * S * (d_nope + d_v) * bpe
mla_dec_flops = 2 * H * S * (d_c + d_r + d_c)
mla_dec_bytes = S * (d_c + d_r) * bpe
print(f"\n=== 单层 Decode 算术强度（S={S}）===")
print(f"MHA-128: {mha_flops/mha_bytes:6.1f} FLOP/Byte   (读缓存 {mha_bytes/1e6:6.1f} MB)")
print(f"MLA 吸收: {mla_dec_flops/mla_dec_bytes:6.1f} FLOP/Byte   (读缓存 {mla_dec_bytes/1e6:6.2f} MB)")

# 单层 Prefill 因果注意力核心计算量（T=8192）
prefill_explicit = H * (S * S) * (d_nope + d_r + d_v)
prefill_absorbed = H * (S * S) * (d_c + d_r + d_c)
print(f"\n=== 单层 Prefill 核心注意力计算量（T={S}）===")
print(f"显式解压路径 (d_k=192, d_v=128): {prefill_explicit/1e12:.2f} TFLOP")
print(f"强行吸收路径 (d_k=576, d_v=512): {prefill_absorbed/1e12:.2f} TFLOP  ({prefill_absorbed/prefill_explicit:.2f}x)")
```

```text
=== DeepSeek-V3 规格（61 层 · 128 头 · BF16）KV 缓存账本 ===
MHA (128 KV 头)  32768 维/层  3904.00 KiB/tok  128K=488.00 GiB
GQA (8 KV 头)     2048 维/层   244.00 KiB/tok  128K= 30.50 GiB
MLA (512+64)       576 维/层    68.62 KiB/tok  128K=  8.58 GiB

=== 单层 Decode 算术强度（S=8192）===
MHA-128:    1.0 FLOP/Byte   (读缓存  536.9 MB)
MLA 吸收:  241.8 FLOP/Byte   (读缓存   9.44 MB)

=== 单层 Prefill 核心注意力计算量（T=8192）===
显式解压路径 (d_k=192, d_v=128): 2.75 TFLOP
强行吸收路径 (d_k=576, d_v=512): 9.35 TFLOP  (3.40x)
```

## 推理引擎落地与工程踩坑

把 MLA 放进真实 GPU 或 NPU 推理框架后，有四处实现细节最容易写翻车，每一处都会在形状不变的情况下悄悄拉偏数值或打爆显存：

1. RMSNorm 卡断权重合并：DeepSeek-V2 与 V3 在低秩压缩矩阵 $W_{DKV}$ 之后紧接一层 RMSNorm，再送入 $W_{UK}$ 和 $W_{UV}$。RMSNorm 是非线性归一化，缓存必须保存**归一化之后**的 $c_t^{KV}$，矩阵吸收也只能在 RMSNorm 之后把 $W_{UK}^T$ 并进查询端；如果试图越过 RMSNorm 把 $W_{DKV}$ 和 $W_{UK}$ 直接相乘，分母上的均方根项会被直接丢掉，输出彻底失真。
2. 缩放因子分母漏加 RoPE 维度：解耦后的点积是 128 维内容段加 64 维位置段之和，总点积维度是 `192`，缩放系数必须除以 $\sqrt{192}$ 而不是 $\sqrt{128}$。误用 $\sqrt{128}$ 会把全部打分同时放大 1.225 倍，相当于强行调低 Softmax 温度，长上下文里注意力权重过早尖锐化。
3. 解耦键向量被按头数重复缓存：$k_t^R$ 只有 64 维且全头共享，写入缓存时形状必须是 `[B, 1, T, 64]`。如果手误把它复制 128 份后再存进 KV 缓存，单层缓存会从 `576` 维暴涨到 `512 + 128 × 64 = 8,704` 维，体积直接膨胀 15 倍。
4. 位置偏移忘记累加历史长度：缓存里已有 `T_past` 个历史词时，当前新词的 $Q_{\text{rope}}$ 和 $K_{\text{rope}}$ 必须按绝对位置区间 `[T_past, T_past + T)` 切片取旋转角度。比如缓存里已有 4 个词，新词排在第 4 位；如果从 0 重新起算，新词在位置旁路里会把自己当成句首第 0 个词，相对距离全部错乱。

### 权重切分、在线吸收与 DP Attention

数学推导里常把 $W_{UQ}^{(h)} W_{UK}^{(h)T}$ 写成静态合并矩阵，但在 128 头模型里直接离线相乘会让权重显存暴涨。以 DeepSeek-V3 单层为例，`W_UQ` 尺寸是 `1536 × 128 × 128`（约 2517 万参数），`W_UK` 是 `512 × 128 × 128`（约 839 万参数），两者分开存共 3355 万参数；一旦离线乘成一个大矩阵，尺寸会膨胀成 `128 × 1536 × 512`（约 1.01 亿参数），单层参数直接翻 3 倍。

因此生产引擎（如 vLLM 与 SGLang）并不离线合并大权重，而是在 Decode 时保持原权重不变，对当前极小的查询张量做一次在线分组矩阵乘（`bmm`）：把 `[B, H, 128]` 乘上 `[H, 128, 512]` 得到吸收后的 `[B, H, 512]`；V 侧同样先在潜空间算出 `u = a · C_KV`（`[B, H, 512]`），再做一次在线分组矩阵乘还原到 `[B, H, 128]`，接着送入标准的输出投影 $W_O$。

多卡部署时，MLA 还改变了并行切分的重心：

1. 张量并行（TP）下的缓存冗余：在 MHA 或 8 头 GQA 里，8 张卡切分注意力头时每张卡只存属于自己的 KV 切片；而 MLA 的 576 维潜向量和位置键由全部 128 个头共享，8 卡做 TP 时每张卡都要复制保存同一份 576 维缓存，总缓存占用变成单卡的 8 倍。
2. 数据并行注意力（DP Attention）：DeepSeek-V3 在大规模集群部署中把注意力层改成数据并行，每张卡独立持有完整注意力权重、专门服务不同用户的请求，576 维 KV 缓存彻底零重复；到 MoE 前馈层再切回专家并行（EP），经 All-to-All 路由把 token 分发给对应专家。

### 静态图编译与超长上下文边界

MLA 把缓存「每一行的宽度」从 32,768 压到 576，却没有改变缓存「行数」随上下文长度 $L$ 线性增长的事实（依然是 $O(L)$）。面对静态图 NPU 编译器时，依然要预分配定长缓存表配合掩码，并把矩阵吸收与解耦 RoPE 拆成硬件原厂支持的融合算子，否则动态长度循环与复杂子图会直接触发编译失败或回退到慢速算子。

当上下文进一步冲向百万词级别时，即便每层只存 576 维，逐词扫描 $L$ 行潜向量依然会重新撞上带宽墙。工业界目前的演进路线主要有两条：一条在 MLA 之上叠加动态稀疏注意力（DSA），只挑关键历史块参与计算；另一条采用 3:1 混合架构，75% 的层换成固定 $d \times d$ 状态矩阵的门控线性注意力（如 Gated DeltaNet，显存恒定 $O(1)$），每 4 层保留 1 层全注意力或 MLA 负责精确回忆孤立细节。

```quiz
多选：在工程实现 DeepSeek MLA 时，下面哪些说法正确？
- [x] KV 缓存里存的是经过 RMSNorm 后的 512 维潜向量和 1 份全头共享的 64 维旋转键向量
- [x] 注意力打分的缩放分母是 sqrt(d_nope + d_rope)，在 DeepSeek-V3 中为 sqrt(192)
- [x] MLA 缩小了每个 token 的缓存宽度，但总缓存显存仍随序列长度 L 线性增长
- [ ] 因为做了低秩压缩，可以把 W_DKV 和 W_UK 越过 RMSNorm 提前乘成一个矩阵省去归一化
> 缓存保存归一化后的潜向量 c_KV 与单份共享 k_rope，这样才能在 RMSNorm 之后合法地做矩阵吸收；拼接后的有效点积维度是 128 + 64 = 192；每多 1 个历史 token 仍要追加 1 行 576 维记录，因此复杂度仍是 O(L)。
> RMSNorm 是依赖输入范数的非线性操作，权重矩阵无法跨过它做线性合并。
```

## 延伸阅读

- [DeepSeek-AI 2024, DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- [DeepSeek-AI 2024, DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [DeepSeek-AI, FlashMLA: Efficient MLA Decoding Kernels for Hopper GPUs](https://github.com/deepseek-ai/FlashMLA)
- [Ainslie et al. 2023, GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [Su et al. 2021, RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

<details class="course-glossary">
<summary>术语速查</summary>

- `MHA`：多头注意力，每个查询头各自拥有一套独立的键（K）和值（V）缓存。
- `GQA`：分组查询注意力，把多个查询头编成一组共用同一份 K 和 V 缓存，以缩减显存与带宽。
- `MLA`：多头潜在注意力，把所有头的 K 和 V 联合压缩成一根低维潜向量存入缓存，每个头保留独立还原权重。
- `低秩潜向量（c_t^KV）`：单个词经下投影和 RMSNorm 压缩后实际写进 KV 缓存的窄向量（DeepSeek-V2/V3 为 512 维）。
- `矩阵吸收`：利用矩阵乘法结合律，在推理时把 K 侧升维矩阵并入查询向量、把 V 侧升维矩阵并入输出投影，避免现场解压整段历史缓存。
- `解耦 RoPE`：把旋转位置编码拆到独立且全头共享的 64 维旁路中计算，避开旋转矩阵与升维矩阵不可交换的冲突。
- `算术强度`：总浮点运算次数除以总显存读写字节数，决定算子卡在显存带宽还是芯片算力。

</details>
