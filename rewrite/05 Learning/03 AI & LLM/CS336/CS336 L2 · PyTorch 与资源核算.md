---
title: CS336 L2 · PyTorch 与资源核算
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 2
description: 估算训练的 FLOPs、显存与时间：dtype、6ND、算术强度、内存账本
source: B 站 BV1msTD6CE6j P2（cid 39690437625）+ 官方 lecture_02.py + 飞天闪客 BV1SB2gBFEyu
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - PyTorch
  - AI-Infra
  - 学习笔记
---

# CS336 L2 · PyTorch 与资源核算

> **前置知识**：Python 与 PyTorch 基本用法、矩阵乘法；课程背景见 [[05 Learning/03 AI & LLM/CS336/CS336 L1 · 课程总览与分词|L1]]。硬件带宽细节见 [[05 Learning/03 AI & LLM/CS336/CS336 L5 · GPU 与 TPU|L5]]，多卡显存切分见 [[05 Learning/03 AI & LLM/CS336/CS336 L8 · 并行 II|L8]]。

> 视频：[B 站 P2](https://www.bilibili.com/video/BV1msTD6CE6j?p=2) · 张量补充：[《你管这破玩意叫张量？》](https://www.bilibili.com/video/BV1SB2gBFEyu/) · 官方代码：[lecture_02.py](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L1 · 课程总览与分词]] · 下一讲：[[CS336 L3 · 架构与超参数]]

> [!abstract] 要点
> - 训练 FLOPs ≈ 6ND（前向 2ND + 反向 4ND）；`(B×D) @ (D×K)` 的 matmul 是 2BDK
> - AdamW 混合精度每参数 12 字节（bf16 参数 + bf16 梯度 + 两个 fp32 矩），8 × H100 ≈ 53B，还没算激活值
> - 算术强度 = FLOPs ÷ 搬运字节，H100 分界线约 295；MFU = 实测 ÷ 稠密峰值（规格表 1979 要先除以 2），HFU 把重算也算进去
> - fp32 / fp16 / bf16 / fp8 / nvfp4 的位分配决定范围和精度；tensor = storage + shape / stride / offset，view 不复制数据
> - 省显存：梯度累积；activation checkpointing（每 √L 层存一次，计算从 6N 变 8N，selective recomputation 代价最小）

## 0. 两道估算题

### 题 1：用 1024 张 H100 训练 70B 模型、15T token，要多少天？

```
总 FLOPs     = 6 × 70e9 × 15e12                       = 6.3e24
单卡 FLOP/s  = 1979e12 / 2（规格表是稀疏值，稠密要除以 2） = 989.5e12
每天 FLOPs   = 989.5e12 × 0.5(MFU) × 1024 × 86400      ≈ 4.38e22
天数         = 6.3e24 / 4.38e22                         ≈ 144 天
```

### 题 2：8 张 H100 用 AdamW，最大能训练多大的模型？

```
每个参数占的字节 = 2（参数 bf16）+ 2（梯度 bf16）+ 4 + 4（Adam 一阶矩、二阶矩 fp32）= 12
总显存          = 8 × 80e9 = 640e9 字节
参数上限        = 640e9 / 12 ≈ 53B
```

这里没算激活值，激活值随 batch 大小和序列长度变化，所以 53B 是上限。两道题都是粗算（napkin math），目标是知道数量级。12 字节的来历和更常见的 16 字节算法见 [[#6. 优化器与训练内存]]。

---

## 1. 张量与精度

数据、参数、梯度、优化器状态、激活值，全部都是张量。Transformer 里常见 4 维张量 `(B, S, H, D)` = (batch, 序列长度, 头数, 每个头的维度)。

**内存 = 元素个数 × 每个元素的字节数**

### 符号约定：B / T / D / H / K / V

课件写 `(B, S, H, D)` 时 S 是序列长度、D 是每个头的维度；本系列笔记统一用下表（T = 序列长度，D = model dimension，K = head dimension）：

| 符号      | 含义                          | 大白话解释                                                                                           | GPT-2 small（2019）                                          | Llama 3.1 8B         | Llama 3.1 70B        | DeepSeek-V3              |
| ------- | --------------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | -------------------- | -------------------- | ------------------------ |
| `B`     | batch size                  | 一次同时送进模型的样本条数，一条样本就是一段文本。越大，一步训练看的数据越多，显存占用也越多                                                  | 训练时自己设，比如 8                                                | 训练时设                 | 训练时设                 | 训练时设                     |
| `T`     | sequence length             | 每条样本有多少个 token。上限叫 context length（上下文长度，模型一次最多能看的 token 数）                                      | 最多 1024                                                    | 最多 128K              | 最多 128K              | 最多 128K                  |
| `D`     | model dimension             | 每个 token 在模型内部用多少个数字表示，也就是 hidden state 的长度。模型里大部分矩阵的大小由它决定                                     | 768                                                        | 4096                 | 8192                 | 7168                     |
| `H`     | number of heads             | attention（注意力：每个 token 去找前面哪些 token 和自己有关）被分成 H 组同时做，每组叫一个 head，各组可以关注不同的关系。**和 LM head 不是一回事** | 12                                                         | 32                   | 64                   | 128                      |
| `K`     | head dimension，通常 `D = H·K` | 每个 head 分到的数字个数：把 D 个数字平均切成 H 份，每份 K 个                                                          | 64（12 × 64 = 768）                                          | 128（32 × 128 = 4096） | 128（64 × 128 = 8192） | 128～192，H·K ≠ D，见下方说明    |
| `V`     | vocabulary size             | 词表里 token 的个数                                                                                   | 50257 = 256 个 byte + 50000 次 merge + 1 个 `<\|endoftext\|>` | 128256               | 128256               | 129280                   |
| `L`（补充） | number of layers            | Transformer 叠了多少层                                                                               | 12                                                         | 32                   | 80                   | 61                       |
| `N`（补充） | 总参数量                        | 模型里要学的数字一共有多少个                                                                                  | 1.24 亿                                                     | 80 亿                 | 700 亿                | 6710 亿，每个 token 只用 370 亿 |

数据来源：各模型在 Hugging Face 上公开的 `config.json`。GPT、Claude、Gemini 这类闭源模型不公开这些数字。

从 GPT-2 到现在变了多少：

- **D**：768 → 4096～8192，5～10 倍。D 翻倍，大部分矩阵的参数量翻 4 倍。
- **V**：5 万 → 13 万左右，约 2.5 倍，其他语言和代码可以切得更省。Qwen3 系列是 15 万。
- **T 上限**：1024 → 128K，128 倍。
- **K 基本没变**：一直是 64～128。模型变大时靠增加 head 数和层数，每个 head 的大小基本不动。
- **N**：1.24 亿 → 几十亿到几千亿。

几处补充：

- **B 为什么写"训练时设"**：大模型一般按 token 数算 batch。Llama 3 405B 论文里，预训练后期一步约 1600 万 token；每条 8192 个 token 的话，B ≈ 2000。
- **Llama 的 H**：表里的 32 / 64 是 query 的 head 数。attention 里另外两组数字（key、value）只有 8 组，这样做是为了省显存，见 L3 的 GQA。
- **DeepSeek-V3 的 K**：它的 attention 叫 MLA（Multi-head Latent Attention，把 key、value 先压缩成一组更短的数字存起来，用的时候再展开，比 GQA 更省显存）。每个 head 里用来算匹配分数的部分长 192，用来输出的部分长 128，所以 H·K 不等于 D。Qwen3-235B 也是这样：D = 4096，但 H·K = 64 × 128 = 8192。`D = H·K` 只是常见设定，不是必须。
- **DeepSeek-V3 的 N**：它是 MoE（Mixture of Experts，每层有 256 个小网络，每个 token 只挑其中 8 个来用），所以总参数很大，但每个 token 实际只用到约 370 亿，计算量接近一个 37B 的普通模型。见 L4。

这些符号在 tensor（多维数组）形状里怎么出现：

| 阶段 | 形状 | 说明 |
|---|---|---|
| 输入 token id | `[B, T]` | B 条样本，每条 T 个 token id |
| embedding 之后 | `[B, T, D]` | 每个 token id 变成 D 个数字 |
| attention 里切成多个 head | `[B, H, T, K]` | D 拆成 H 组，每组 K 个 |
| LM head 输出 logits | `[B, T, V]` | 每个位置对词表里每个 token 打一个分 |

注意：下面 einops 代码里的小写 `d` 指的是 K（每个 head 的维度），不是上表的 `D`。

`einops` 让 shape transformation 显式可读：

```python
q = rearrange(q, "b t (h d) -> b h t d", h=num_heads)
k = rearrange(k, "b t (h d) -> b h t d", h=num_heads)
scores = einsum(q, k, "b h i d, b h j d -> b h i j")
```

### 补充：从内存理解 tensor

完整例子见 [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]] 和飞天闪客《[你管这破玩意叫张量？](https://www.bilibili.com/video/BV1SB2gBFEyu/)》。

- tensor = 一块线性 storage + 元数据（shape、stride、storage_offset）；`x[i, j]` 的偏移 = offset + i·stride₀ + j·stride₁
- `view` / `transpose` / 切片只改元数据、共享 storage；`transpose` 后非连续，`view(-1)` 报错，`reshape` 必要时复制
- 遇到 `view` 报错先查是否 transpose / permute / 带步长切片造成非连续，再选 `reshape` 或 `contiguous().view(...)`
- 例：连续的 `x` 形状 `[2, 3]`，stride `(3, 1)`；`x.T` 形状 `[3, 2]`，stride `(1, 3)`，指向同一块 storage。`x.T[i, j]` 的偏移 = `i·1 + j·3`

- `torch.zeros(4, 8)` 默认是 fp32：32 × 4 = 128 字节
- GPT-3 FFN 里的一个矩阵 `(12288×4, 12288)`，用 fp32 存 ≈ 2.3 GB

课件代码逐行：

| 代码                      | 意思                                          | 结果         |
| ----------------------- | ------------------------------------------- | ---------- |
| `x = torch.zeros(4, 8)` | 建一个 4 行 8 列、全是 0 的 tensor                   |            |
| `assert ...`            | 检查条件是否成立，不成立就报错。课件用它展示"这个等式是对的"             |            |
| `x.dtype`               | dtype（data type）：每个数用什么格式存，默认 float32       | float32    |
| `x.numel()`             | number of elements，数字的总个数                   | 4 × 8 = 32 |
| `x.element_size()`      | 每个数字占几个 byte（1 byte = 8 bit），32 bit ÷ 8 = 4 | 4          |
| `get_memory_usage(x)`   | 课程自己写的函数 = `numel() × element_size()`       | 128 byte   |

套到整个模型上：Llama 3.1 8B 有 80 亿参数，fp32 存要 32 GB，bf16 存要 16 GB。换一种更短的 dtype，内存直接减半。

| 类型    | 位数  | 符号 / 指数 / 尾数 | 特点                                            | 用在哪                     |
| ----- | --- | ------------ | --------------------------------------------- | ----------------------- |
| fp32  | 32  | 1 / 8 / 23   | PyTorch 默认，又叫单精度                              | 优化器状态                   |
| fp16  | 16  | 1 / 5 / 10   | 指数只有 5 位，`1e-8` 直接变成 0（下溢），训练不稳定              | 现在很少用来训练                |
| bf16  | 16  | 1 / 8 / 7    | Google Brain 2018 年提出；动态范围和 fp32 一样，但精度更低     | 参数、激活值、梯度               |
| fp8   | 8   | E4M3 / E5M2  | 2022 年标准化；E4M3 范围 ±448，E5M2 范围 ±57344         | H100 Transformer Engine |
| nvfp4 | 4   | —            | NVIDIA 2025 年提出；只有 15 个取值（-6 到 6），每一块共享一个缩放因子 | Nemotron 3 Super 用它训练   |

**浮点数怎么从 bit 算出值**

```
值 = 正负号 × 2^(exponent − bias) × (1 + fraction)
```

就是二进制的科学计数法：十进制写 `1.25 × 10⁻¹`，二进制写 `1.25 × 2⁻³`。

| 段                             | 管什么           | 怎么算                                                  |
| ----------------------------- | ------------- | ---------------------------------------------------- |
| sign（符号）                      | 正还是负          | 0 = 正，1 = 负                                          |
| exponent（指数）                  | 2 的几次方，决定大小量级 | 把这几位当成普通二进制整数，再减 bias                                |
| fraction（小数部分，也叫 mantissa 尾数） | 同一个量级里的精确值    | 第 1 位 = 1/2，第 2 位 = 1/4，第 3 位 = 1/8……把是 1 的位加起来，再加 1 |

- **bias（偏移量）** = 2^(exponent 位数 − 1) − 1：8 位 → 127，5 位 → 15，4 位 → 7，2 位 → 1。指数要能表示负数，所以存的时候加上 bias，读的时候再减掉。
- **为什么加 1**：二进制科学计数法里小数点前那一位一定是 1，不用存，省一位。
- **特殊规则**：exponent 全是 0 时不加这个 1，用来表示 0 和很接近 0 的数。

例子，bf16 `0 | 01111100 | 0100000`：

| 步骤 | 计算 | 结果 |
|---|---|---|
| sign | 0 | 正数 |
| exponent | `01111100` = 124，124 − 127 | 2⁻³ = 1/8 |
| fraction | 第 2 位是 1 → 1/4 | 1 + 0.25 = 1.25 |
| 相乘 | 1/8 × 1.25 | **0.15625** |

```quiz
单选：bf16 的 bit 是 `0 | 10000000 | 0100000`，它表示的值是多少？
- [ ] `1.25`
- [x] `2.5`
- [ ] `0.625`
- [ ] `160`
> exponent `10000000` = 128，减 bias 127 得 1，即 `2^1 = 2`；fraction 第 2 位是 1，即 `1 + 1/4 = 1.25`；相乘得 `2 × 1.25 = 2.5`。
> `1.25` 是忘了乘指数部分；`0.625` 是把指数算成了 -1（bias 用错或减反了）；`160` 是把 exponent 当成直接乘上去的整数（`128 × 1.25`），而不是 2 的幂次。
```

**dynamic range 和 resolution**

- **dynamic range（动态范围）**：能表示的最大数和最小数，由 exponent 位数决定
- **resolution（分辨率，也就是精度）**：相邻两个能表示的数差多少，由 fraction 位数决定

| 格式 | exponent | fraction | 最小正数（大约） | 最大数（大约） | 1 到 2 之间的间隔 |
|---|---|---|---|---|---|
| fp32 | 8 | 23 | 1e-38 | 3e38 | 2⁻²³ ≈ 0.0000001 |
| fp16 | 5 | 10 | 6e-8 | 65504 | 2⁻¹⁰ ≈ 0.001 |
| bf16 | 8 | 7 | 1e-38 | 3e38 | 2⁻⁷ ≈ 0.008 |

- bf16 的 exponent 和 fp32 一样是 8 位 → 范围一样，`1e-8` 存成 bf16 不会变成 0。fp16 会，这叫 underflow（下溢：数太小存不下，变成 0）。
- bf16 的 fraction 只有 7 位 → 1 到 2 之间只有 128 格，`1.001` 存成 bf16 会变成 `1.0`。
- 精度差对深度学习影响不大：训练本身有很多随机误差（比如每步只用随机一小批数据算 gradient），bf16 的舍入误差比这些随机误差小。数变成 0 或无穷大才会让训练坏掉，所以 bf16 选择保范围、牺牲精度。

```quiz
多选：关于 fp16 和 bf16，哪些说法正确？
- [x] `1e-8` 存成 fp16 会下溢成 0，存成 bf16 不会
- [x] `1.001` 存成 bf16 会变成 `1.0`
- [ ] bf16 的精度比 fp16 高，所以训练更稳定
- [ ] 混合精度训练里，Adam 的两个状态也用 bf16 存以节省显存
> bf16 有 8 位 exponent，范围和 fp32 一样，所以小数不会下溢；但只有 7 位 fraction，1 到 2 之间只有 128 格，间隔约 0.008，`1.001` 会被舍入到 `1.0`。
> bf16 的精度其实比 fp16 低（7 位 vs 10 位 fraction），它更适合训练是因为保住了范围，不是因为更精确；优化器状态要在很多步里累积平均，bf16 精度不够，所以用 fp32。
```

**同一个数存成 4 种格式**（课件 fp8 那张图，原数约 0.3953）

`E4M3` = 4 位 **E**xponent + 3 位 **M**antissa，前面再加 1 位符号，一共 8 位。

| 格式 | exponent → 减 bias | mantissa → 1 + 小数 | 结果 |
|---|---|---|---|
| FP16（5+10） | `01101` = 13，13 − 15 = −2 | `1001010011` → 1.5811 | 0.25 × 1.5811 = **0.395264** |
| BF16（8+7） | `01111101` = 125，125 − 127 = −2 | `1001010` → 1.5781 | 0.25 × 1.5781 = **0.394531** |
| FP8 E4M3 | `0101` = 5，5 − 7 = −2 | `101` → 1 + 1/2 + 1/8 = 1.625 | 0.25 × 1.625 = **0.40625** |
| FP8 E5M2 | `01101` = 13，13 − 15 = −2 | `10` → 1 + 1/2 = 1.5 | 0.25 × 1.5 = **0.375** |

4 行的指数都是 2⁻²，差别全在 mantissa：位数越少，结果离原数越远。

FP8 有两种，是因为 8 位要在 exponent 和 mantissa 之间分配：

| | 范围 | 精度 | 一般用在 |
|---|---|---|---|
| E4M3 | ±448 | 3 位 mantissa，更准 | forward 里的参数和 activation |
| E5M2 | ±57344 | 2 位 mantissa，更粗 | gradient，大小变化大，更需要范围 |

**NVFP4 的名字和 15 个取值**

NV = NVIDIA，FP4 = 4 位浮点数。4 位分成 **E2M1**：1 位符号 + 2 位 exponent + 1 位 mantissa，bias = 1。

| exponent | 2 的几次方        | mantissa = 0 | mantissa = 1 |
| -------- | ------------- | ------------ | ------------ |
| `00`     | 特殊规则，不加 1     | **0**        | **0.5**      |
| `01`     | 1 − 1 = 0 → 1 | **1**        | **1.5**      |
| `10`     | 2 − 1 = 1 → 2 | **2**        | **3**        |
| `11`     | 3 − 1 = 2 → 4 | **4**        | **6**        |

正数 7 个 + 0 + 负数 7 个 = 15 个。只有这 15 个值太粗，所以 NVIDIA 又加了一套缩放规则："4 位值 + 缩放规则"合起来才叫 NVFP4，见下面。

练习：bf16 `0 | 01111111 | 1000000` 是多少？E4M3 `0 | 0110 | 100` 是多少？

**nvfp4 的缩放因子怎么算**

缩放因子（scale factor）是每一组数字额外存的一个数。存的是 4 位的小数字，真实值 = 4 位值 × 这组的缩放因子。

4 位能表示的值：`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`。正负各 8 个编码，+0 和 −0 是同一个值，所以一共 15 个取值。模型参数大多是 0.03 这种小数，不缩放直接存会全变成 0。

算法（实际每 16 个数一组，这里用 4 个演示）：`[0.03, -0.12, 0.24, 0.6]`

| 步骤 | 做什么 | 结果 |
|---|---|---|
| 1 | 找这组里绝对值最大的数 | 0.6 |
| 2 | s = 最大值 ÷ 6，让最大的数正好对上 6 | s = 0.1 |
| 3 | 每个数 ÷ s | `[0.3, -1.2, 2.4, 6]` |
| 4 | 取最接近的 4 位值，存下来（连同 s） | `[0.5, -1, 2, 6]` |
| 5 | 用的时候 × s | `[0.05, -0.1, 0.2, 0.6]` |

还原出来和原数 `[0.03, -0.12, 0.24, 0.6]` 接近，但有误差。

代价：`[0.001, 5.0]` → s = 5.0 ÷ 6 ≈ 0.83 → 0.001 ÷ 0.83 ≈ 0.0012 → 变成 **0**。s 由这组里最大的数决定，同一组里太小的数会被舍掉。每组只有 16 个数，就是为了减少一组里同时出现一大一小的情况。

存储细节：

- 每 16 个数共享一个缩放因子，这个缩放因子用 fp8 存。平均每个数多 8 ÷ 16 = 0.5 位，实际约 4.5 位一个数。
- 整个 tensor 还有一个 fp32 的总缩放因子，因为 fp8 本身能表示的范围也有限，需要再整体调一次。

练习：`[0.2, -0.9, 1.8]` 按上面 5 步存成 nvfp4，还原出来是多少？

```quiz
单选：把 `[0.1, 0.5, 3.0]` 当作一组，按上面 5 步存成 nvfp4，还原出来是多少？
- [ ] `[0.1, 0.5, 3.0]`
- [x] `[0, 0.5, 3.0]`
- [ ] `[0.25, 0.5, 3.0]`
- [ ] `[0.5, 0.5, 3.0]`
> 最大值 3.0，`s = 3.0 / 6 = 0.5`；每个数除以 s 得 `[0.2, 1, 6]`；`0.2` 离 0 比离 0.5 更近，取 0，其余正好是 `1` 和 `6`；乘回 s 得 `[0, 0.5, 3.0]`。
> nvfp4 不是无损的，第一个数被组内最大值「拖累」变成了 0，这正是正文说的代价；`0.25` 不在 4 位能表示的取值里；`0.5` 是把 0.2 向上取到了较远的那个值。
```

**混合精度训练**

- 参数、激活值、梯度用 bf16
- 优化器状态用 fp32：它要把平方值在很多步里累积平均，bf16 精度不够，会不稳定
- PyTorch AMP：`with torch.amp.autocast("cuda", dtype=torch.bfloat16):`。matmul 这类安全的操作自动转 bf16，`exp` 这类保留 fp32

**课堂问答**

- nvfp4 为什么够用：单个值只有 4 位，但每块有自己的缩放因子，所以整体动态范围比 4 位大。代价是一个值不能和同一块里的邻居差太远。
- 1-bit 模型：通常是先用 bf16 训练，再量化到 1 到 2 位。老师说没见过直接训练出来的可信 1-bit 模型。

**设备**：张量默认在 CPU 上。用 `x.to(device)` 搬到 GPU，或在 `with torch.device(device):` 里直接在 GPU 上创建。不搬到 GPU 就没有加速。

---

## 2. einops：用名字标注维度

问题：`x @ y.transpose(-2, -1)` 里的 -2 和 -1 是哪个维度，要自己去推，很容易写错。

```python
# einsum：输出里没出现的维度会被求和
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # ... = 任意多个批次维度

# reduce：sum / mean / max / min
y = reduce(x, "... hidden -> ...", "sum")  # 等价于 x.sum(dim=-1)

# rearrange：拆开或合并被展平的维度
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)  # 8 → 2 × 4
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")           # 合并回一维
```

- 不用写转置：两个张量按维度名字对齐
- 速度和原生写法一样，只是写法不同
- 合并维度时按括号里写的顺序排（行主序）

**einops 逐步拆解**

einops = Einstein operations，一个 Python 库：操作 tensor 维度时用名字写，不用数字编号。名字来自 Einstein summation（爱因斯坦求和记号：公式里重复出现的下标表示要求和）。PyTorch 自带的 `torch.einsum` 只能用单个字母，einops 可以写完整单词。

`rearrange`：attention 里把 q 切成多个 head（GPT-2 small：B = 8，T = 1024，D = 768，H = 12）

```python
q = rearrange(q, "b t (h d) -> b h t d", h=12)
```

| 部分 | 意思 |
|---|---|
| `b t (h d)` | 输入 3 维；括号表示第 3 维是 h 和 d 合在一起 |
| `b h t d` | 输出 4 维，按这个顺序排 |
| `h=12` | 给出 h，d 自动算：768 ÷ 12 = 64。除不尽会直接报错 |

| 步骤 | 形状 |
|---|---|
| 输入 | `[8, 1024, 768]` |
| 768 拆成 (12, 64) | `[8, 1024, 12, 64]` |
| h 移到 t 前面 | `[8, 12, 1024, 64]` |

等价的原生写法：`q.view(8, 1024, 12, 64).transpose(1, 2)`。`view` 只改形状、不动数字；`transpose(1, 2)` 交换第 1 维和第 2 维（从 0 开始数）。结果一样，但看不出 12 和 64 分别是什么。

`einsum`：**输入里有、输出里没有的维度，会被乘起来再加总。**

```python
scores = einsum(q, k, "b h i d, b h j d -> b h i j")
```

`d` 在输出里消失了 → 每个 query 位置 i 和每个 key 位置 j 做点积（对应位置相乘再加总），等于 `q @ k.transpose(-2, -1)`。

| | 形状 |
|---|---|
| q、k | `[8, 12, 1024, 64]` |
| scores | `[8, 12, 1024, 1024]` |

`reduce`：沿某一维求平均、求和或取最大值，那一维消掉。`reduce(x, "b t d -> b d", "mean")` 就是把 t 这一维求平均。

练习：把切好的 q（`[8, 12, 1024, 64]`）用 `rearrange` 合并回 `[8, 1024, 768]`，箭头两边怎么写？

```quiz
多选：`q` 是连续的 `[8, 1024, 768]` 张量，执行 `x = q.view(8, 1024, 12, 64).transpose(1, 2)` 之后，哪些说法正确？
- [x] `x` 和 `q` 共享同一块 storage
- [ ] `transpose` 把数据按新顺序复制了一份，所以 `x` 是连续的
- [x] `x.view(8, 12, -1)` 会报错
- [x] `x.reshape(8, 12, -1)` 能成功，但会复制出新的数据
> `view` 和 `transpose` 只改 shape / stride，不动底层数据，所以两者共享 storage；`transpose` 之后 `x` 的 stride 是 `(786432, 64, 768, 1)`，不再连续，想把 t 和 d 两维合并没法只改元数据，`view` 报错，`reshape` 会退回到复制。
> 「transpose 会复制数据」是最常见的误解：它只交换了两维的 stride，这也正是之后 `view` 报错的原因。
```

---

## 3. FLOPs

两个名词发音相同，意思不同：

- **FLOPs**：浮点运算次数，衡量计算量
- **FLOP/s**：每秒浮点运算次数，衡量硬件速度

**数量级**

- GPT-3（2020）训练用了 3.14e23 FLOPs
- GPT-4（2023）推测用了 2e25 FLOPs
- H100 规格表上 bf16 是 1979 TFLOP/s，这是稀疏矩阵的数字，稠密矩阵要除以 2 → 989.5 TFLOP/s
- 8 张 H100 跑 2 周 ≈ 9.6e21 FLOPs（`8 * 2 * (60*60*24*7) * h100_flop_per_sec`）

**为什么 1979 要除以 2**

- teraFLOP/s = 每秒 10¹² 次浮点运算
- **with sparsity（带稀疏）**：1979 这个数字的前提是 **2:4 稀疏**，也就是每连续 4 个数里有 2 个是 0。硬件直接跳过这些 0，只算一半，但宣传时把跳过的也算进速度，所以数字翻了一倍
- 训练大模型时矩阵是 dense（稠密，几乎没有 0），用不上这个加速 → `h100_flop_per_sec = 1979e12 / 2` = 989.5 TFLOP/s
- 实际跑 benchmark（基准测试：真运行一遍测速度）连 989.5 也到不了，见下面的 MFU

**规格表 FLOP/s 要打两次折扣：先除以 2 去掉稀疏的加成，再乘上 MFU。**

**矩阵乘法**：`x (B×D) @ w (D×K)` 需要 `2·B·D·K` FLOPs。每个 (i, j, k) 组合做一次乘法、一次加法。

为什么是 2BDK：结果 `y` 是 B×K，每个元素是

```
y[i][k] = x[i][0]*w[0][k] + x[i][1]*w[1][k] + ... + x[i][D-1]*w[D-1][k]
```

D = 3 时算 `y[0][0]`：

| 步骤 | j | 做了什么 | 累计乘法 | 累计加法 |
| --- | --- | --- | --- | --- |
| 1 | 0 | `x[0][0]*w[0][0]`，加进 sum | 1 | 1 |
| 2 | 1 | `x[0][1]*w[1][0]`，加进 sum | 2 | 2 |
| 3 | 2 | `x[0][2]*w[2][0]`，加进 sum | 3 | 3 |

一个元素 = 2D 次运算，B×K 个元素 → `2 × D × (B × K)`。（严格说加法是 D−1 次，D 大时可以忽略。）

- 换一种读法：B = token 数（数据点个数），D×K = 参数数 → **前向 = 2 × token 数 × 参数数**。每个参数对每个 token 做 1 次乘法、1 次加法
  - forward pass（前向：输入送进模型算出输出这一趟）
  - 对 Transformer 是 first-order approximation（一阶近似：只保留影响最大的那一项）
  - 例：1e9 参数、1e6 token → 2 × 1e6 × 1e9 = 2e15 FLOPs
- 逐元素操作（加法、ReLU）对 m×n 矩阵只要 O(mn)，比 matmul 小得多，所以一般只数 matmul。只有 matmul 多乘了一个 D
- 加法和乘法在硬件上一样快

练习：B=2、D=3、K=4，`2*B*D*K` 是多少？数一下 `y` 有几个元素、每个元素几次乘法，对一下。

**MFU（Model FLOPs Utilization）**

先测实际速度，再和规格表比：

```python
actual_time = time_matmul(x, w)                                # 真跑一次，测几秒（wall-clock time）
actual_flop_per_sec = actual_num_flops / actual_time           # 运算次数（2BDK）÷ 秒数
promised_flop_per_sec = get_promised_flop_per_sec(x.dtype)     # 按 dtype 查规格表峰值
```

例：`actual_num_flops = 2e12`，`actual_time = 0.004` 秒 → `actual_flop_per_sec = 5e14` = 500 TFLOP/s。

```
MFU = 实测 FLOP/s / 规格表 FLOP/s
```

- ≥ 0.5 就算很好；0.1 左右说明代码有问题。大模型训练一般 0.3–0.5
- 规格值和数据类型有关：H100 fp32 只有 67.5 TFLOP/s，bf16 有 989.5 TFLOP/s（fp8 稠密约 1979）。每个数位数越少，每秒能算得越多，所以要按自己数据的 dtype 查
- 计时：GPU 是异步执行的，操作前后都要调用 `torch.cuda.synchronize()`，否则测出来的时间会假快。多跑几次取平均

练习：实测 500 TFLOP/s、bf16，MFU 是多少？

**MFU 与 HFU**

**MFU（Model FLOPs Utilization）= 模型实际做到的 FLOP/s ÷ 硬件峰值 FLOP/s**，衡量 GPU 的算力有多少用在了训练模型上。FLOP = 一次小数加法或乘法。

$$\text{MFU}=\frac{6 \times N \times \text{tokens/s}}{\text{peak FLOP/s}}$$

- `6N`：每个 token 训练一次约 6N 次 FLOP，forward（前向计算，从输入算到 loss）2N + backward（反向计算，从 loss 往回算每个参数该怎么改）4N。
- 例子：7B 模型，一张 H100（bf16 峰值约 989 TFLOP/s），10,000 tokens/s → 6 × 7e9 × 1e4 = 420 TFLOP/s → MFU ≈ 42%。大模型训练一般 30–60%，50% 以上算不错。
- 时间浪费在：等显存读写、GPU 之间通信、每次启动 GPU 计算函数（kernel）的开销、数据加载。

**HFU（Hardware FLOPs Utilization）**：分子换成硬件实际执行的 FLOP，activation checkpointing 重算的部分也算进去（见 [[#7. 省内存的两个办法]]）。全量重算时每个 token 是 8N。

| 7B / H100 | tokens/s | MFU | HFU |
|---|---|---|---|
| 不开 checkpointing | 10,000 | 42% | 42% |
| 开全量 checkpointing | 7,500 | 6N → 32% | 8N → 42% |

- HFU 没变，GPU 一直满负荷在算；MFU 降了，多出的算力花在重算上，没换来更多训练 token。
- HFU ≥ MFU，没有重算时相等。HFU 看 kernel 把硬件用得多满；MFU 看花出去的算力有多少用在训练上。PaLM（2022）之后大家改报 MFU，因为 HFU 能靠多做重算刷高。

注意事项：

- 长上下文：6N 没算 attention 里随序列长度增长的那部分，序列长时要加上。
- MoE（每个 token 只用一部分参数的模型）：`N` 只算每个 token 实际用到的参数。
- 分母：FP8 峰值是 bf16 的 2 倍；规格表的 sparsity 峰值又是 dense 的 2 倍。看论文里的 MFU 先确认分母。
- `nvidia-smi` 的 GPU-Util 只表示采样时有没有 kernel 在跑，显示 100% 时 MFU 可能只有 10%。
- 推理的 decode 阶段（一次生成一个 token）受显存带宽限制，看 MBU（Memory Bandwidth Utilization），不看 MFU。

```quiz
单选：一张 H100 用 bf16 训练 7B 模型，吞吐 8000 tokens/s，不开 activation checkpointing。MFU 大约是多少？
- [ ] 约 11%
- [ ] 约 17%
- [x] 约 34%
- [ ] 约 68%
> 每 token 训练约 `6N` FLOP：`6 × 7e9 × 8000 = 3.36e14` FLOP/s = 336 TFLOP/s；分母是稠密 bf16 峰值 989.5 TFLOP/s，`336 / 989.5 ≈ 34%`。
> 17% 是拿规格表的稀疏值 1979 当分母；11% 是只算了前向的 `2N`；68% 是分母除了两次 2（误用了约 495）。
```

---

## 4. 算术强度：MFU 为什么到不了 1

硬件简化模型：数据放在 HBM（显存），计算在芯片上。每次计算 = 从 HBM 读入 → 计算 → 写回 HBM。

```
总时间 = max(传输时间, 计算时间)    ← 假设传输和计算能完全重叠
```

- **加速器强度**（H100）= 989.5e12 FLOP/s ÷ 3.35e12 B/s ≈ **295 FLOPs/字节**
- **算术强度**（某个操作）= FLOPs ÷ 搬运的字节数
- 算术强度 < 295 → **memory-bound**，时间都花在等数据
- 算术强度 > 295 → **compute-bound**，瓶颈在计算
- bottleneck（瓶颈）：最慢、决定总速度的那一步。这里的 communication 指数据在显存和计算单元之间搬，不是多卡之间

**ReLU 例子逐行**

```python
n = 1024 * 1024                                     # 1,048,576 个数
x = torch.ones(n, dtype=torch.bfloat16, ...)
y = torch.relu(x)                                   # 每个数做 max(0, x)

bytes = (2 * n) + (2 * n)                           # 读 x 2n 字节 + 写 y 2n 字节
flops = n                                           # 每个数 1 次比较

communication_time = bytes / h100_bytes_per_sec     # 4.19e6 / 3.35e12  = 1.252e-6 秒
computation_time = flops / h100_flop_per_sec        # 1.05e6 / 989.5e12 = 1.060e-9 秒
total_time = max(communication_time, computation_time)
```

- 搬数据时间 ÷ 计算时间 ≈ **1180 倍** → memory-bound，989 TFLOP/s 的算力几乎没用上
- 用 max 不用相加：假设一边读下一批数据、一边算当前这批（overlap），总时间由慢的那项决定
- 算术强度 = n / 4n = 0.25，远小于 295

**ReLU 每搬 4 字节只做 1 次运算，时间几乎全花在搬数据上。**

练习：B = D = K = 1024 的 bf16 matmul，flops = 2BDK，bytes = 2 × (BD + DK + BK)，算术强度是多少？比 295 大还是小？

bf16，每个数 2 字节：

| 操作 | 搬运字节 | FLOPs | 算术强度 | 结论 |
| --- | --- | --- | --- | --- |
| ReLU（长度 n） | 读 2n + 写 2n = 4n | n（比较） | 1/4 | memory-bound |
| GeLU（长度 n） | 4n | ≈ 20n | 5 | memory-bound |
| 点积（长度 n） | 2n + 2n + 2 | 2n − 1 | ≈ 1/2 | memory-bound |
| 矩阵 × 向量（n×n · n） | 2n² + 4n | n(2n − 1) | ≈ 1 | memory-bound |
| 矩阵 × 矩阵（n×n · n×n） | 6n² | n²(2n − 1) | ≈ n/3 | n = 1024 时 ≈ 341 > 295 → **compute-bound** |

**结论**

- GeLU 的计算量是 ReLU 的 20 倍，但单独运行时两者一样快，瓶颈都在搬数据
- 只有大矩阵乘法是 compute-bound：搬 n² 个数，算 n³ 次。所以大家要大 batch、大矩阵
- Transformer 训练基本就是一堆大 matmul → compute-bound
- 推理每次只生成一个 token → 变成矩阵 × 向量 → memory-bound（第 10 讲细讲）
- 算术强度和精度有关，bf16 和 fp32 算出来不一样
- **坑**：FLOPs 少不一定更快。把几个 memory-bound 操作融合成一个 kernel，FLOPs 不变甚至变多，但中间结果不再写回 HBM，搬运字节变少，反而更快（见 [[05 Learning/03 AI & LLM/CS336/CS336 L5 · GPU 与 TPU|L5]] 的算子融合）

**Roofline 图**：x 轴是算术强度，y 轴是实际达到的 FLOP/s。每条折线对应一种硬件，拐点就是加速器强度。

```
MFU = min(1, 算术强度 / 加速器强度)
```

参考：[How to Scale Your Model · Roofline](https://jax-ml.github.io/scaling-book/roofline/)

```quiz
单选：按 roofline 模型，一个算术强度约为 59 FLOPs/字节的操作，在 H100（加速器强度约 295）上 MFU 的上限大约是多少？
- [ ] 100%，因为 H100 算力很强
- [x] 约 20%
- [ ] 约 5%
- [ ] 无法估计，必须实测
> `MFU = min(1, 算术强度 / 加速器强度) = 59 / 295 = 0.2`。它是 memory-bound：每搬 1 字节只做 59 次运算，算力单元有 80% 的时间在等数据。
> 算力再强也要先把数据搬进来，低于拐点时由带宽决定上限；5% 是把比值弄反或少算了一个数量级；roofline 正是用来在实测之前估上限的工具。
```

---

## 5. 梯度与 6ND

### 最小例子：线性回归

```
x = [1, 2, 3]，w = [1, 1, 1]，loss = 0.5 · (x·w − 5)²

前向：x·w = 6，loss = 0.5 · 1² = 0.5
反向：dloss/dw = (x·w − 5) · x = 1 · [1, 2, 3] = [1, 2, 3]   → w.grad = [1, 2, 3]
```

### 两层网络，只看第 2 层 `h2 = h1 @ w2`（维度都是 D）

```
前向：h2 = h1 @ w2                                               → 2·B·D²

反向要算两样：
  h1.grad = einsum(h2.grad, w2, "batch out, in out -> batch in")  → 2·B·D²  （继续往前传）
  w2.grad = einsum(h2.grad, h1, "batch out, batch in -> in out")  → 2·B·D²  （更新参数用）

反向合计 4·B·D² = 前向的 2 倍
```

用 einsum 写就不用记转置在哪：看输出里缺哪个维度名，就是对哪个维度求和。

### 推广到整个网络

```
前向 = 2 × token 数 × 参数数
反向 = 4 × token 数 × 参数数
合计 = 6 × token 数 × 参数数    → 6ND（N = 参数数，D = token 数）
```

- 对 MLP 是准确的
- 对 Transformer，上下文不太长时近似成立。attention 里 `QKᵀ` 和 `softmax·V` 两次 matmul 不含参数，前向每层约 `4·T²·D` FLOPs（按 token 平均是 `4·T·D`），和参数项 `2·12D²`（每层约 12D² 个参数）相比，比值约 `T / 6D`。D = 4096、T = 4096 时只多约 17%；T = 128K 时 attention 项反超参数项
- **坑**：6ND 里的 D 是训练 token 数；上面两层网络例子里的 D 是隐藏维度，两个 D 不是一回事

---

## 6. 优化器与训练内存

**优化器的关系**

- momentum = SGD + 梯度的指数平均
- AdaGrad（2011）= SGD + 除以累计的梯度平方
- RMSProp = AdaGrad，但梯度平方改用指数平均
- Adam = RMSProp + momentum

AdaGrad 一步的核心（A1 要照这个结构实现 AdamW）：

```python
g2 = state.get("g2", torch.zeros_like(grad))
g2 += torch.square(grad)          # 更新优化器状态
state["g2"] = g2
p.data -= lr * grad / torch.sqrt(g2 + 1e-5)
```

**AdamW 一步**（A1 要实现的版本，`β1 = 0.9`、`β2 = 0.95` 或 `0.999`、`ε = 1e-8`、t 从 1 开始）：

```
m ← β1·m + (1 − β1)·g                 # 一阶矩：梯度的指数平均（momentum）
v ← β2·v + (1 − β2)·g²                # 二阶矩：梯度平方的指数平均（逐参数的尺度）
α_t = lr · sqrt(1 − β2^t) / (1 − β1^t)  # 偏差修正：m、v 从 0 开始，前几步偏小
θ ← θ − α_t · m / (sqrt(v) + ε)
θ ← θ − lr · λ · θ                     # 解耦的权重衰减，不经过 m / v
```

每个参数要多存 m 和 v 两个数，这就是 Adam 比 SGD 多出的 8 字节（fp32）。

**训练内存清单**（深度网络：L 层，每层 D×D，参数数 = D²·L）

| 项 | 大小 | 精度 |
| --- | --- | --- |
| 参数 | 2 × 参数数 | bf16 |
| 梯度 | 2 × 参数数 | bf16 |
| 优化器状态 | AdaGrad 4 × 参数数；Adam 8 × 参数数 | fp32 |
| 激活值 | 2 × B × D × L（按激活算，不按参数算） | bf16 |

**每参数字节数的两种算法**

| 方案 | 参数 | 梯度 | fp32 主权重 | Adam m + v | 合计 | 8 × H100 上限 |
| --- | --- | --- | --- | --- | --- | --- |
| 本讲课件 | bf16 2 | bf16 2 | 无 | 4 + 4 | **12** | 53B |
| 常见混合精度实现（Megatron、ZeRO 论文） | bf16 2 | bf16 2 | 4 | 4 + 4 | **16** | 40B |
| 全 fp32 | 4 | 4 | 无 | 4 + 4 | **16** | 40B |

常见实现多存一份 fp32 主权重（master weights），原因是 bf16 只有 7 位尾数：`θ = 1.0` 加上 `lr·update = 1e-4` 存成 bf16 还是 `1.0`，小更新会被舍掉。所以更新在 fp32 副本上做，再转成 bf16 给前向用。ZeRO 论文里的「每参数 16 字节」指的就是这个方案（2 + 2 + 12）。

```quiz
单选：混合精度训练里，为什么很多框架除了 bf16 参数，还要额外存一份 fp32 的参数副本？
- [ ] 因为 GPU 的 matmul 只能读 fp32 的权重
- [x] 因为 bf16 尾数只有 7 位，很小的更新量加到较大的权重上会被舍入掉
- [ ] 因为 bf16 的动态范围比 fp32 小，权重会溢出
- [ ] 为了让梯度可以用 fp8 存
> bf16 在 1 到 2 之间的间隔约 0.008，`1.0 + 1e-4` 存成 bf16 仍是 `1.0`，几千步的小更新全丢了。在 fp32 副本上累加更新，再转成 bf16 给前向用，就不会丢。
> matmul 恰恰是用 bf16 算才快；bf16 的指数位和 fp32 一样是 8 位，范围相同，问题出在精度不在范围；fp8 梯度和主权重无关。
```

**Transformer 的激活值**：上表的 `2·B·D·L` 只是每层存一个 `[B, D]` 的玩具模型。真实 Transformer 每层要存 QKV、attention 分数、MLP 中间层等，Megatron 的估计（bf16，无重算）是每层约

```
激活字节 ≈ T · B · D · (34 + 5 · H · T / D)
```

其中 `5·H·T²·B` 来自 attention 分数矩阵 `[B, H, T, T]`（softmax 前后、dropout mask 都要存）。

例：7B 级模型 D = 4096、H = 32、L = 32、T = 4096、B = 1：

- `34·T·B·D ≈ 0.57 GB`，`5·H·T²·B ≈ 2.7 GB`，每层约 3.3 GB，32 层约 **104 GB**，和参数 + 梯度 + 优化器状态（7B × 16 ≈ 112 GB）差不多大
- 用 FlashAttention 不存 `T × T` 分数矩阵，第二项基本消失，32 层降到约 **18 GB**

所以激活值随 `B·T` 线性增长，长序列时还有 `T²` 项，是训练时最常 OOM 的部分。

- 除了表里四项，还要算 temporary buffers 和 allocator fragmentation
- 内存有两种成本：一是占 HBM 容量，二是搬运花时间。优化器状态主要占容量，对速度影响不大，但会限制能放下多大的模型
- 一步训练的 FLOPs = 6 × B × 参数数
- Transformer 的内存和 FLOPs 核算在 A1 里自己推。参考：[Transformer 训练内存](https://erees.dev/transformer-memory/) · [Transformer FLOPs](https://www.adamcasson.com/posts/transformer-flops)

---

## 7. 省内存的两个办法

### 梯度累积

- batch 越大训练越稳（到 critical batch size 为止，Tatsu 之后会讲），但激活值和 batch 大小成正比，可能放不下
- 做法：
  1. 把 batch 切成 micro batch，逐个算梯度
  2. 梯度不清零，一直累加
  3. 每 `batch_size / micro_batch_size` 步更新一次参数，然后清零
- 例：B = 64 切成 4 份 micro batch（每份 16），激活内存降为 1/4
- 代码改动很小

```quiz
多选：把 B = 64 的 batch 切成 4 个 micro batch 做梯度累积，哪些说法正确？
- [x] 激活值显存大约降为原来的 1/4
- [x] 参数、梯度和优化器状态占的显存不变
- [ ] 每个 micro batch 算完都要更新一次参数
- [ ] 一步训练的总 FLOPs 变成原来的 1/4
> 激活值和一次送进去的样本数成正比，micro batch 只有 16，所以激活约为 1/4；参数、梯度、优化器状态只和参数量有关，不受 batch 切分影响。
> 梯度累积是 4 个 micro batch 的梯度加起来之后才更新一次；总共还是处理 64 条样本，一步的 FLOPs 仍是 `6 × B × 参数数`，没有减少，只是分 4 次算。
```

### 激活检查点（activation checkpointing = gradient checkpointing = rematerialization）

- 推理不算梯度，只需要保存当前层的激活值；训练时反向传播要用每一层的激活值，所以默认全部保存
- 思路：**用计算换内存**。前向只保存一部分激活值，反向时从最近的检查点重新计算缺的部分

```
全部保存：   x  g1  h1  g2  h2  g3  h3  g4  h4
每块做检查点：x      h1      h2      h3      h4    ← 不存 ReLU 前的 g，省约一半
                                                    反向需要 g3 时，用 h2 重算
```

| 检查点策略 | 激活内存 | 额外重算 |
| --- | --- | --- |
| 每层都存 | O(L) | 无 |
| 都不存 | O(1) | O(L²)（每层都要从头算） |
| 每 √L 层存一次 | O(√L) | O(L) |

重算是 O(L) 而不是 O(√L)：每一段（√L 层）在反向时要重跑一遍前向，√L 段 × 每段 √L 层 = L 层，相当于整个网络多做一次前向。

```python
x = torch.utils.checkpoint.checkpoint(layer, x)
```

**逐步例子：4 层网络怎么省**

也叫 gradient checkpointing：训练时只保存一部分中间结果，其余的到 backward 需要时再重新算。用多花计算时间换少占显存。

| 词 | 意思 |
|---|---|
| 显存（GPU memory） | 显卡自带的内存，H100 只有 80GB。放不下就 OOM（out of memory，报错退出） |
| activation | forward 时每一层算出来的输出，也是下一层的输入 |
| gradient（梯度） | backward 算出来的"每个参数该往哪个方向改、改多少" |

**为什么 backward 要 activation**：一层 `y = w * x`，`w 的 gradient = y 的 gradient × x`，要用到这层的输入 x。所以 forward 时每层的输入都得存着。

**4 层网络**：`x0 → [层1] → x1 → [层2] → x2 → [层3] → x3 → [层4] → loss`

不用 checkpointing：forward 存 x0 x1 x2 x3，最高 **4 份**。

用 checkpointing，只存 x0 和 x2（存下来的点叫 checkpoint）：

| 步骤 | 做什么 | 显存里的 activation |
|---|---|---|
| forward | 只保存 x0、x2 | x0 x2 |
| backward 层4 | 要 x3，没存 → 从 x2 重跑层3，用完删 | x0 x2 x3 |
| backward 层3 | 要 x2，有存 | x0 x2 |
| backward 层2 | 要 x1，没存 → 从 x0 重跑层1，用完删 | x0 x2 x1 |
| backward 层1 | 要 x0，有存 | x0 |

最高 **3 份**。层数多才明显：100 层每 10 层存一个，平时 10 份 + 重算时最多 10 份 = 20 份，对比 100 份。

**代价**：forward 1 份 + backward 约 2 份 + 重算 forward 1 份，计算量从 3 份变 4 份（+33%），就是 HFU 从 6N 变 8N 的来源。训练一般慢 20–30%。

**什么时候开**：activation 显存 ∝ batch size（一次送进模型的样本条数）× sequence length（每条样本的 token 数）。这两个数大时 activation 往往比参数本身还占显存。会 OOM 才开，显存够用别开。

**selective recomputation**：只重算 attention 里占显存大、计算量小的几步（softmax、dropout），多出的计算很少，HFU 和 MFU 几乎一样。现在的框架大多用这种。

**别混淆**：model checkpoint（模型存档）= 把模型参数存到硬盘，训练中断后接着训。和这里完全无关，只是英文撞名。

```python
from torch.utils.checkpoint import checkpoint
y = checkpoint(block, x)   # block 里的 activation 不保存，backward 时重算
```

练习：8 层网络只保存 x0、x2、x4、x6，backward 时显存里最多同时存几份 activation？

```quiz
单选：为什么 selective recomputation 能做到 HFU 和 MFU 几乎一样？
- [ ] 因为它把模型参数存到硬盘，训练中断后可以接着训
- [x] 因为它只重算 softmax、dropout 这类占显存大但计算量小的步骤，多出的 FLOP 很少
- [ ] 因为它完全不重算，只是把激活值压缩成更低精度
- [ ] 因为它重算整个前向，但重算的 FLOP 不计入 HFU
> HFU 和 MFU 的差距就是重算的那部分 FLOP。selective recomputation 只挑「省显存多、重算便宜」的几步，重算量很小，所以两者接近；全量重算才会让每 token 从 6N 变成 8N。
> 第一项说的是 model checkpoint（模型存档），和 activation checkpointing 只是英文撞名；selective recomputation 确实会重算，只是重算得少；HFU 的定义恰恰包含重算的 FLOP。
```

---

## 自测题

> [!question]- 1024 张 H100 训练 70B 模型、15T token，大约要多少天？
> 总 FLOPs $= 6 \times 70\text{e}9 \times 15\text{e}12 = 6.3\text{e}24$。单卡稠密 bf16 = 1979e12 / 2 = 989.5e12 FLOP/s，按 MFU 0.5、1024 卡算，每天 $989.5\text{e}12 \times 0.5 \times 1024 \times 86400 \approx 4.38\text{e}22$ FLOPs，所以约 $6.3\text{e}24 / 4.38\text{e}22 \approx 144$ 天。

> [!question]- 8 张 H100 用 AdamW 混合精度，最大能训多大的模型？12 字节是怎么来的？
> 每个参数：bf16 参数 2 + bf16 梯度 2 + Adam 一阶矩 fp32 4 + 二阶矩 fp32 4 = 12 字节。总显存 $8 \times 80\text{e}9 = 640\text{e}9$ 字节，$640\text{e}9 / 12 \approx 53\text{B}$。这还没算激活值。

> [!question]- ReLU 和大矩阵乘法的算术强度分别是多少？和 H100 的 295 相比说明什么？
> bf16 下 ReLU 读 2n、写 2n 字节，做 n 次运算，算术强度 1/4，远小于 295，是 memory-bound。n×n 矩阵乘矩阵搬 $6n^2$ 字节、算约 $2n^3$ 次，算术强度 ≈ n/3，n = 1024 时约 341 > 295，是 compute-bound。295 来自 989.5e12 FLOP/s ÷ 3.35e12 B/s。

> [!question]- 为什么推理生成是 memory-bound？
> 推理每次只生成一个 token，计算从矩阵 × 矩阵变成矩阵 × 向量，算术强度约为 1，远低于 295，时间主要花在从显存读权重上。

> [!question]- 怎样从单层反向推出「反向 = 2 × 前向」，进而得到 6ND？
> 对 `h2 = h1 @ w2`，前向是 $2BD^2$。反向要算两样：传给前一层的 `h1.grad` 和更新参数用的 `w2.grad`，各 $2BD^2$，合计 $4BD^2$，是前向的 2 倍。推广到整个网络：前向 2ND + 反向 4ND = 6ND（N = 参数数，D = token 数）。

> [!question]- 每 √L 层存一次检查点，内存和重算代价是多少？
> 激活内存 O(√L)，额外重算 O(L)。对比：每层都存是 O(L) 内存、无重算；都不存是 O(1) 内存、O(L²) 重算。

> [!question]- MFU 和 HFU 有什么区别？开全量 checkpointing 后 MFU 为什么从 42% 掉到 32%？
> MFU 的分子只算训练模型必需的 FLOPs（每 token 6N）；HFU 的分子是硬件实际执行的 FLOPs，把重算也算进去（全量重算时每 token 8N）。7B 模型在 H100 上开全量 checkpointing 后吞吐从 10,000 降到 7,500 tokens/s：按 6N 算 MFU ≈ 32%，按 8N 算 HFU 仍是 42%。GPU 一直满负荷，但多出的算力花在重算上，没有换来更多训练 token。
