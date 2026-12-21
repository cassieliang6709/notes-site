---
title: 训一个大模型到底要多少算力和显存？
aliases: [资源核算与 Scaling Laws]
description: 从张量步长、6ND 算力、16 倍显存到 Chinchilla 与 μP
tags: [大语言模型, FLOPs, 显存, 算术强度, PyTorch, scaling law, Chinchilla, muP]
source: Stanford CS336 Lecture 2、9、11, Kaplan et al. 2020, Hoffmann et al. 2022 (Chinchilla), Besiroglu et al. 2024, Korthikanti et al. 2022, Yang et al. 2022 (muP)
updated: 2026-12-21
---

TL;DR：训练一个大模型所需的算力约等于参数量、训练词数和 6 的乘积，而训练占用的静态显存至少是半精度权重大小的 8 倍。

1. 模型参数本身只占训练显存的一小部分。为了让微小的参数更新不被低精度舍入吞掉，主流训练在存半精度参数和梯度之外，还要为每个参数额外存一份单精度主副本和两份优化器历史统计量，这叫混合精度训练，合起来每个参数固定吃掉 16 字节，还不算反向传播留下的中间结果。
2. 一次训练步包含前向算结果、反向传给前一层的梯度、反向算当前权重的梯度，三轮同规模矩阵乘让每个参数每看一个词要做 6 次浮点运算。芯片实际跑出的有效速度除以理论峰值叫模型算力利用率（MFU），大规模集群通常在四到五成之间。
3. 决定耗时的不只计算次数，还有芯片每从显存搬 1 字节数据能复用做多少次运算，这叫算术强度。大矩阵乘搬一次数据能算几百次，速度受计算单元限制；逐元素运算和归一化每搬一次只算一两次，时间几乎全耗在显存搬运上。
4. 算力预算固定时，模型变大就意味着能看的数据变少。通过小模型实测总结误差随规模变化的规律叫缩放律（Scaling Laws）：只追求训练最划算，大约每个参数配 20 个词，而且把小模型调好的学习率按宽度等比例缩小后，可以直接搬到大模型上复用。

> 前置：[[02 · Transformer 架构|Transformer 架构]]、[[01 · 信息的表示|信息的表示]]（浮点数）

## 精度取舍与张量步长

早期深度神经网络全部用 32 位单精度浮点数（FP32）训练，每个数字占 4 字节。模型层数越堆越深，单张显卡很快装不下权重和中间结果。

工程师先尝试把每个数字砍半成 16 位标准半精度（FP16），希望显存减半、计算翻倍。结果训练频频崩溃：FP16 把更多比特分给了小数精度，能表示的最大数值只有 65504，梯度和激活稍大一点就直接变成无穷大（`inf`）。

2018 年前后，Google Brain 的研究者换了个思路：神经网络对数值范围比对小数尾数敏感得多。他们直接保留 FP32 的 8 位指数不动，只截掉低 16 位尾数，造出了 BFloat16（BF16）。BF16 同样只占 2 字节，动态范围和 FP32 几乎一致，代价是小数精度变粗糙——把 `0.001` 加到 `1.0` 上，结果依然停在 `1.0`。

```python
import torch
for dt in (torch.float32, torch.float16, torch.bfloat16):
    fi = torch.finfo(dt)
    print(f"{str(dt):15s} bytes={fi.bits//8}  max={fi.max:.2e}  eps={fi.eps:.1e}")
x = torch.tensor(70000.0)
print(x.to(torch.float16), x.to(torch.bfloat16))
print(torch.tensor(1.0, dtype=torch.bfloat16) + 0.001)
```

```text
torch.float32   bytes=4  max=3.40e+38  eps=1.2e-07
torch.float16   bytes=2  max=6.55e+04  eps=9.8e-04
torch.bfloat16  bytes=2  max=3.39e+38  eps=7.8e-03
tensor(inf, dtype=torch.float16) tensor(70144., dtype=torch.bfloat16)
tensor(1., dtype=torch.bfloat16)
```

这个精度缺口把问题推给了优化器：大矩阵乘法用 BF16 既省带宽又不溢出，但优化器累加微小更新和损失规约必须保留 FP32，否则参数永远挪不动。这就是现代训练标配的混合精度方案（细节见 [[07 · 并行训练|并行训练]]）。

除了单个数字占几字节，张量在显存里的排列方式同样会悄悄吃掉显存和带宽。PyTorch 张量底层只是一块一维连续内存（`storage`），配合一组步长（`stride`）决定沿每一维走一步要跳过几个元素。

![PyTorch 张量底层连续存储、view 与 transpose 非连续步长布局图](../assets/scale-tensor-stride.svg)

```python
import torch
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
print(x.stride(), x.element_size(), x.untyped_storage().nbytes())
y = x[1]            # 第 2 行
z = x[:, 1]         # 第 2 列
print(y.stride(), z.stride(), z.is_contiguous())
print(y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
y[0] = 100.0
print(x[1, 0])
t = x.T
print(t.stride(), t.is_contiguous())
try:
    t.view(-1)
except RuntimeError as e:
    print("view failed:", str(e)[:60])
r = t.reshape(-1)
print(r.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
c = t.contiguous()
print(c.stride(), c.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
```

```text
(4, 1) 4 48
(1,) (4,) False
True
tensor(100.)
(1, 4) False
view failed: view size is not compatible with input tensor's size and str
False
(3, 1) False
```

从输出可以看出三类操作的真实开销：

1. 切片与转置：取行 `x[1]`、取列 `x[:, 1]`、转置 `x.T` 都只改步长，和原张量共享同一块内存，修改 `y[0]` 会直接改动 `x[1, 0]`，不花额外显存。
2. 连续视图重塑：`view` 要求新形状能用一组步长映射回原内存；转置后的 `t` 步长是 `(1, 4)`，按行读取需要每隔 4 格跳读一次，`t.view(-1)` 无法表达这种跳读而直接报错。
3. 隐式与显式复制：`reshape` 遇到非连续张量会自动分配新内存并重排，`contiguous()` 则是显式复制成连续布局，二者底层地址都和 `x` 不同。

→ 写大张量变换时，频繁在转置后调用 `reshape` 或 `contiguous` 会触发整块显存拷贝，同时拉高显存峰值与搬运耗时。

```quiz
单选：`x` 是形状 `(3, 4)` 的连续张量，`t = x.T`。下列哪个操作会分配新的内存？
- [ ] `t[0]`
- [ ] `x[:, 1]`
- [x] `t.reshape(-1)`
- [ ] `x.view(4, 3)`
> `t` 不连续，展平成一维无法用一组 stride 描述原内存，`reshape` 只能复制一份；正文里它的 storage 地址和 `x` 不同。
> 索引取行、取列只改 stride 和偏移，共享内存。`x` 本身是连续的，`view(4, 3)` 只需新的 stride `(3, 1)`，不复制；注意它和 `x.T` 的结果不同，只是换了解读形状的方式。
```

## 算力记账与 6ND 公式

租用上千张 GPU 训几周之前，工程团队需要先在不跑模型的情况下估出总计算量。Transformer 的绝大部分浮点运算（FLOPs）集中在矩阵乘法：`(m × k)` 乘 `(k × n)` 产出 `m · n` 个数，每个数要做 `k` 次乘法和 `k` 次加法，合计 `2mnk` 次浮点运算。

把这条规则套到一个 `Linear` 层——输入 `X` 形状 `(B × d_in)`（`B` 是 token 总数），权重 `W` 形状 `(d_in × d_out)`，参数量 `P = d_in · d_out`：

1. 前向计算：算 `Y = XW`，计算量 `2 · B · d_in · d_out = 2BP`。
2. 反向传输入梯度：算 `∂L/∂X = (∂L/∂Y) Wᵀ` 往上一层传，计算量 `2BP`。
3. 反向算权重梯度：算 `∂L/∂W = Xᵀ (∂L/∂Y)` 更新本层参数，计算量 `2BP`。

→ 三轮矩阵乘合起来是每个参数每个 token 6 次浮点运算；整网参数大多落在这些线性层里，总训练计算量满足：

$$C \approx 6ND$$

其中 `N` 是模型参数量，`D` 是训练 token 总数。这个近似没有计入注意力里不含可学习参数的 `QKᵀ` 和 `AV` 两次矩阵乘。用 GPT-2 XL 的尺寸（48 层、`d_model = 1600`、词表 50257，前馈网络换成 SwiGLU、`d_ff = 6400`）按项核对短上下文和长上下文：

```python
V, L, d, H, dff = 50257, 48, 1600, 25, 6400        # GPT-2 XL 形状，FFN 换成 SwiGLU
attn = 4 * d * d                  # Wq Wk Wv Wo
ffn = 3 * d * dff                 # SwiGLU 三个矩阵
per_layer = attn + ffn + 2 * d    # 加两个 RMSNorm
N = L * per_layer + 2 * V * d + d # 输入 embedding 与 lm_head 不共享，加 final norm
print(f"per layer {per_layer/1e6:.2f}M, total {N/1e9:.3f}B, fp32 weights {N*4/2**30:.2f} GiB")
for T in (1024, 16384):
    # 一条长度 T 的序列的前向 FLOPs，只数矩阵乘（一次乘加 = 2 FLOPs）
    parts = {"attn proj": L * 2 * T * attn,
             "QK^T+AV":   L * 2 * 2 * T * T * d,    # 两个 (T×d)(d×T) 规模的矩阵乘
             "FFN":       L * 2 * T * ffn,
             "lm_head":   2 * T * V * d}
    tot = sum(parts.values())
    print(f"T={T}: total {tot/1e12:.2f} TFLOPs, 2NT = {2*N*T/1e12:.2f}  |  " +
          "  ".join(f"{k} {v/tot:.0%}" for k, v in parts.items()))
```

```text
per layer 40.96M, total 2.127B, fp32 weights 7.92 GiB
T=1024: total 4.51 TFLOPs, 2NT = 4.36  |  attn proj 22%  QK^T+AV 7%  FFN 67%  lm_head 4%
T=16384: total 149.52 TFLOPs, 2NT = 69.70  |  attn proj 11%  QK^T+AV 55%  FFN 32%  lm_head 2%
```

序列长度 `T = 1024` 时，`2NT` 和逐项求和只差 3%，前馈网络占了三分之二。长度拉到 `16384` 后，随 `T²` 增长的 `QKᵀ + AV` 冲到 55%，`2NT` 直接低估了一半以上；长上下文估算需要在每 token 上补加 `6 · n_layer · T · d_model`（按完整注意力矩阵计）。

拿真实大模型验算一遍：LLaMA 2 7B（6.7B 参数、2T token）总算力 `C = 6 × 6.7 × 10⁹ × 2 × 10¹² ≈ 8.0 × 10²²` FLOPs。一张 H100 的 BF16 稠密峰值是 989 TFLOP/s，实际训练因为通信、显存搬运和框架开销达不到峰值，业界用实测有效算力除以芯片峰值定义 **MFU**（Model FLOPs Utilization），大规模训练做到 40%–50% 就属优秀。

按 40% MFU 算，LLaMA 2 7B 需要 `8.0 × 10²² ÷ (989 × 10¹² × 0.4) ≈ 2.0 × 10⁸` GPU 秒，折合 5.6 万 H100 小时，1024 张 H100 大约训 2.3 天。对照 Meta 论文公布的 184,320 个 A100 小时（A100 BF16 峰值 312 TFLOP/s），倒推实际 MFU 约 39%，和经验区间吻合。

```quiz
单选：一个 `Linear` 层有 P 个参数，处理 B 个 token。一次训练步（前向加反向）大约多少 FLOPs？
- [ ] `2BP`，反向和前向一样
- [ ] `4BP`，反向只需要算权重梯度
- [x] `6BP`，反向要算对输入和对权重两个梯度
- [ ] `8BP`，还要加上优化器更新
> 前向一个矩阵乘 `2BP`。反向需要对输入的梯度（继续往前一层传）和对权重的梯度（更新本层），各是一个同规模矩阵乘，共 `4BP`。
> 只算权重梯度的话前一层收不到梯度。优化器更新是逐元素操作，与 P 成正比但与 B 无关，相比 `6BP` 可以忽略。
```

## 算术强度与带宽墙

如果只按 FLOPs 记账，RMSNorm、激活函数和残差相加的计算量连大矩阵乘的 1% 都不到，理应几乎不花时间。但性能剖析经常发现，这批小算子能吃掉训练耗时的两三成。

在同一台 Apple Silicon 机器上，对比方阵乘法与逐元素乘法的真实吞吐：

```python
import torch, time
torch.set_num_threads(1)
def bench(f, flops, nbytes, reps=20):
    f(); t = time.perf_counter()
    for _ in range(reps): f()
    dt = (time.perf_counter() - t) / reps
    return flops / dt / 1e9, flops / nbytes
for n in (64, 256, 1024, 2048):
    a, b = torch.randn(n, n), torch.randn(n, n)
    g, ai = bench(lambda: a @ b, 2 * n**3, 3 * n * n * 4)   # 读 a、b，写结果
    print(f"matmul n={n:4d}  intensity {ai:6.1f} FLOP/B  {g:7.1f} GFLOP/s")
x = torch.randn(2048 * 2048)
g, ai = bench(lambda: x * 2.0, x.numel(), 2 * x.numel() * 4)   # 读一遍、写一遍
print(f"x*2   n=2048^2 intensity {ai:6.3f} FLOP/B  {g:7.1f} GFLOP/s")
```

```text
matmul n=  64  intensity   10.7 FLOP/B    214.5 GFLOP/s
matmul n= 256  intensity   42.7 FLOP/B    808.5 GFLOP/s
matmul n=1024  intensity  170.7 FLOP/B    927.5 GFLOP/s
matmul n=2048  intensity  341.3 FLOP/B    908.4 GFLOP/s
x*2   n=2048^2 intensity  0.125 FLOP/B      6.7 GFLOP/s
```

同一块芯片，有效算力从 `908.4 GFLOP/s` 掉到 `6.7 GFLOP/s`，差了 135 倍。差距来自**算术强度（Arithmetic Intensity）**——每从内存搬 1 字节数据能做多少次浮点运算：

1. 大方阵相乘 `n × n`：搬 `3n²` 个元素、做 `2n³` 次运算，算术强度随 `n` 线性增长，矩阵越大越能喂饱计算单元。
2. 逐元素乘 `x * 2.0`：每个 FP32 元素读 4 字节写 4 字节只做 1 次乘法，算术强度锁死在 `0.125 FLOP/B`，计算单元全程在等内存搬运。

硬件峰值算力除以显存带宽得到芯片的拐点（H100 约 `989 TFLOP/s ÷ 3.35 TB/s ≈ 295 FLOP/B`）。算术强度低于拐点就卡在带宽，高于拐点才卡在算力，这就是 Roofline 分析框架（与把多个逐元素算子合成一次读写的算子融合见 [[05 · GPU 与 Kernel|GPU 与 Kernel]]）。

→ FLOPs 决定大矩阵乘的耗时，内存带宽决定其余一切的耗时；这也是训练 MFU 跑不到 100%，以及单句推理退化成矩阵乘向量后卡死在带宽的原因（见 [[11 · 推理系统|推理系统]]）。

## 显存拆解：每参数 16 字节

按权重算，LLaMA 2 7B 用 BF16 存储只占 `12.5 GiB`，放进一张 80 GB 显存的 GPU 绰绰有余。但一启动混合精度 AdamW 训练，显存瞬间突破 100 GiB 直接溢出。

训练显存里同时装着四类数据：参数、梯度、优化器状态和中间激活值。前三类属于静态显存，只由参数量决定，和 batch 大小无关。

![混合精度 AdamW 训练每参数 16 字节静态显存拆解图（2+2+4+4+4）](../assets/scale-16phi-memory.svg)

因为 BF16 小数尾数太短，优化器不能直接更新半精度参数，必须保留一份 FP32 主权重，再给 AdamW 的一阶动量 `m` 和二阶动量 `v` 各留 4 字节 FP32 空间。合起来每参数固定占用 `2 + 2 + 4 + 4 + 4 = 16` 字节，其中权重本身只占 12.5%。

下面把静态状态和反向传播所需的动态激活值一起算清楚（激活采用 Megatron 论文 Korthikanti et al. 2022 的 16-bit 估算式，每层每 token 占 `34 · d_model` 字节，外加注意力分数 `5 · n_head · s` 字节）：

```python
N = 6.7e9
state = {"bf16 weights": 2, "bf16 grads": 2, "fp32 master weights": 4, "Adam m (fp32)": 4, "Adam v (fp32)": 4}
for k, v in state.items():
    print(f"{k:20s} {v} B/param  {N*v/2**30:6.1f} GiB")
print(f"{'total':20s} {sum(state.values())} B/param  {N*sum(state.values())/2**30:6.1f} GiB")
# 激活（Korthikanti et al. 2022 的估计，16-bit、无重计算、无张量并行）：每层 s*b*h*(34 + 5*a*s/h) 字节
s, b, h, a, L = 4096, 1, 4096, 32, 32
full = L * s * b * h * (34 + 5 * a * s / h)
no_scores = L * s * b * h * 34          # 不存 s×s 的注意力矩阵（FlashAttention 的做法）
print(f"activations per seq: {full/2**30:.1f} GiB, without attention matrix {no_scores/2**30:.1f} GiB")
```

```text
bf16 weights         2 B/param    12.5 GiB
bf16 grads           2 B/param    12.5 GiB
fp32 master weights  4 B/param    25.0 GiB
Adam m (fp32)        4 B/param    25.0 GiB
Adam v (fp32)        4 B/param    25.0 GiB
total                16 B/param    99.8 GiB
activations per seq: 97.0 GiB, without attention matrix 17.0 GiB
```

这组账本直接催生了现代大模型训练的三项核心显存技术：

1. 静态显存切分：7B 模型光静态状态就要 `99.8 GiB`，单张 80 GB 卡根本装不下；ZeRO 与 FSDP 把占大头的 12 字节优化器状态和梯度切分到多张卡上分摊，见 [[07 · 并行训练|并行训练]]。
2. 消除注意力矩阵落显存：序列长度 4096 时，单条样本激活高达 `97.0 GiB`，其中 `80 GiB` 全花在 `s × s` 注意力分数和 Softmax 结果上；[[06 · FlashAttention|FlashAttention]] 在片上分块算完直接丢弃中间分数，把单条激活压到 `17.0 GiB`。
3. 激活重计算（Activation Checkpointing）：batch 进一步放大时，只保留每层入口的输入，反向传播时现算中间激活，用约 33% 额外算力换取大幅显存回落。

→ 评估一张卡能不能训某个模型，不能只看权重大小，必须按 `16 B × 参数量 + 激活峰值` 一起核算。

```quiz
多选：用 bf16 混合精度 + AdamW 训练一个 13B 模型，下列说法哪些正确？
- [x] 参数、梯度、优化器状态共约 208 GB，与 batch size 无关
- [x] 把 batch size 翻倍，激活显存大约翻倍
- [ ] 把权重从 fp32 换成 bf16 存储，就能把这部分显存降到原来的一半，因为 Adam 状态也随之减半
- [ ] 只要显卡显存大于 26 GB（bf16 权重的大小），就能训练这个模型
> 每参数 16 字节，13B 乘 16 是 208 GB，这部分只取决于参数量。激活与 token 数成正比，batch 翻倍它就翻倍。
> 混合精度里 Adam 的两个矩和主权重仍是 fp32，12 字节/参数不变，换 bf16 权重只省了一小部分。26 GB 只够放 bf16 权重做推理，训练还要放梯度、优化器状态和激活。
```

## 缩放律与 Chinchilla 分配

算清每步花多少算力和显存之后，训练前还剩一个决定成败的预算题：手头有一笔固定算力 `C`，既然 `C ≈ 6ND`，把模型做大就必须少喂数据，到底该怎么分？

2020 年以前，模型尺寸和数据量大多靠实验室拍脑袋试出来。2020 年，OpenAI 的 Kaplan 等人横跨七八个数量级训了一批模型，发现只要不被其他瓶颈卡住，测试损失（Loss）对参数量 `N`、数据量 `D` 和总算力 `C` 都遵循干净的幂律关系——画在双对数坐标上是三条直线。

幂律在统计学里并不意外：估计一个均值时误差按 `1/n` 下降，双对数斜率是 `-1`；做 `d` 维非参数回归时误差按 `n^{-1/d}` 下降，斜率是 `-1/d`。语言模型的数据缩放指数大约在 `-0.095`，直观上像在一个高维空间里做统计回归。工程上它意味着两件事：规模每扩大 10 倍，Loss 按固定比例下降；团队可以用便宜的小模型拟合直线，再外推预测大模型表现。

Kaplan 的拟合结论偏向「多加参数、少加数据」（`N` 随 `C` 的 `0.73` 次方增长）。沿着这个配方，业界造出了 GPT-3（175B 参数、300B token）和 DeepMind 的 Gopher（280B 参数、300B token）这类超大模型配较少数据的产物。

2022 年，DeepMind 的 Hoffmann 等人在 Chinchilla 论文里推翻了这个配比。他们发现 Kaplan 实验固定了学习率衰减长度、计数时漏算了词嵌入参数，且模型偏小，导致结论偏向大模型。Chinchilla 用三种独立方法重做实验，最直观的是 **IsoFLOP 曲线**：固定几档算力，每档训一组不同大小的模型，Loss 对参数量画出 U 形曲线，把各档谷底连成直线，得出 `N` 和 `D` 应该同比例扩大，最优配比约每参数 20 个 token。

![固定算力预算下 Chinchilla 最优模型规模与数据量（D≈20N）等高线示意](../assets/scale-chinchilla-curve.svg)

按每参数 20 个 token 代入 `C = 6ND`，可以直接解出固定算力下的最优参数量：

$$C = 6ND = 6N\cdot 20N \Rightarrow N = \sqrt{C/120}$$

论文第三种方法是直接拟合参数化 Loss 曲面 $L(N,D) = E + A/N^\alpha + B/D^\beta$：`E` 是自然语言本身的不可约熵，后两项分别是容量不足和数据不足造成的额外损失。在 `C = 6ND` 约束下可以求出解析最优解。下面把 20 倍经验法则、Hoffmann 2022 原文公布的曲面系数，以及 Epoch AI（Besiroglu et al. 2024）重建数据重拟合的系数放进同一段代码对比：

```python
import math
C = 5.76e23
N = math.sqrt(C / (6 * 20)); D = 20 * N
print(f"20 tok/param: N = {N/1e9:.1f}B, D = {D/1e12:.2f}T")
def opt(E, A, B, a, b, C):
    # 在 C = 6ND 约束下，对 L = E + A/N^a + B/D^b 求最优：解析解
    G = (a * A / (b * B)) ** (1 / (a + b))
    N = G * (C / 6) ** (b / (a + b)); D = C / (6 * N)
    return N, D, E + A / N**a + B / D**b
for name, p in [("Hoffmann 2022", (1.69, 406.4, 410.7, 0.34, 0.28)),
                ("Besiroglu 2024", (1.8172, 482.01, 2085.43, 0.3478, 0.3658))]:
    for c in (1e21, 5.76e23, 1e25):
        N, D, L = opt(*p, c)
        print(f"{name:14s}  C={c:.2e}  N={N/1e9:7.1f}B  D={D/1e12:7.2f}T  D/N={D/N:5.1f}  L={L:.3f}")
```

```text
20 tok/param: N = 69.3B, D = 1.39T
Hoffmann 2022   C=1.00e+21  N=    1.8B  D=   0.09T  D/N= 50.1  L=2.329
Hoffmann 2022   C=5.76e+23  N=   32.2B  D=   2.98T  D/N= 92.6  L=1.931
Hoffmann 2022   C=1.00e+25  N=  116.8B  D=  14.27T  D/N=122.1  L=1.845
Besiroglu 2024  C=1.00e+21  N=    2.8B  D=   0.06T  D/N= 21.6  L=2.306
Besiroglu 2024  C=5.76e+23  N=   72.2B  D=   1.33T  D/N= 18.4  L=1.974
Besiroglu 2024  C=1.00e+25  N=  312.1B  D=   5.34T  D/N= 17.1  L=1.912
```

这段输出藏着两条实战教训：

1. 拟合细节会放大外推偏差：按 `20 tok/param` 算 Gopher 预算得到 `69.3B` 参数与 `1.39T` token，DeepMind 据此训出 Chinchilla（70B、1.4T），同算力下全面击败 4 倍大的 Gopher。但 Hoffmann 原文公布的曲面系数却算出 `D/N` 从 `50` 漂到 `122`；Besiroglu 等人复现发现原优化提前停止且系数截断过粗，修正后回到 `17–22`，才和 IsoFLOP 方法吻合。
2. 训练最优不等于部署最优：Chinchilla 优化的只是单次训练成本，而线上模型要被调用几十亿次，推理开销与 `N` 成正比。如今主流小模型都会刻意「过训练」——LLaMA 3 8B 吃了 `15T` token，达到约 `1900 tokens/param`，多花训练算力换更轻快的推理速度。

→ 外推缩放律前必须用 IsoFLOP 与曲面拟合交叉核对，落到生产选型时还要把后续推理总量算进总账。

```quiz
单选：按 Chinchilla 的 20 tokens/param，把训练算力增加到原来的 4 倍，最优的模型大小和数据量应该怎么变？
- [ ] 模型变 4 倍，数据不变
- [x] 模型和数据各变 2 倍
- [ ] 模型不变，数据变 4 倍
- [ ] 模型变 16 倍，数据变 1/4
> `C = 6ND` 且 `D = 20N`，所以 `C = 120N²`，N 与 C 的平方根成正比；算力 4 倍，N 变 2 倍，D 也变 2 倍。
> 只加模型是 Kaplan 时代的倾向，导致了 Gopher 这样数据不足的模型。只加数据在推理受限时可能是合理选择，但不是训练算力最优。最后一项乘起来算力不变，不符合题意。
```

## μP 与超参数跨规模迁移

缩放律成立的前提是每个尺寸的模型都用上了各自最优的超参数。但在百亿参数模型上扫一遍学习率动辄花费数百万美元，工程师自然想在宽度 256 的小模型上调好学习率，直接抄给宽度 4096 的大模型。

标准参数化下这么做会直接训崩：模型越宽，最优学习率越小，而且难以手拍换算。背后的数学原因用 10 行代码就能测出来：

```python
import torch
torch.manual_seed(0)
lr = 1e-3
for n in (256, 1024, 4096):
    x = torch.randn(1, n)                           # 输入每个分量 O(1)
    W = torch.randn(n, n) / n**0.5                  # 1/fan_in 初始化：输出每个分量 O(1)
    delta = torch.randn(1, n)                       # 从上游传回的梯度
    grad = x.T @ delta                              # Linear 的权重梯度是外积，与输入同向
    for name, step in [("same lr", lr), ("lr*256/n", lr * 256 / n)]:
        dW = -step * grad.sign()                    # Adam 早期近似 sign 更新：每个元素挪 lr
        print(f"n={n:4d} {name:9s} |xW| {(x @ W).abs().mean():.2f}   |x dW| {(x @ dW).abs().mean():.3f}")
```

```text
n= 256 same lr   |xW| 0.81   |x dW| 0.190
n= 256 lr*256/n  |xW| 0.81   |x dW| 0.190
n=1024 same lr   |xW| 0.80   |x dW| 0.813
n=1024 lr*256/n  |xW| 0.80   |x dW| 0.203
n=4096 same lr   |xW| 0.80   |x dW| 3.260
n=4096 lr*256/n  |xW| 0.80   |x dW| 0.204
```

初始化时 `1 / sqrt(n)` 缩放保住了初始输出 `xW` 的幅度（始终约 `0.80`），但管不住参数更新。Adam 早期近似按梯度符号更新，每个权重固定挪动 `lr`；而线性层权重梯度 `xᵀ δ` 与输入 `x` 同向，结果 `x · ΔW` 把 `n` 个同号项直接相加，宽度扩大 4 倍，单步激活改变量就膨胀 4 倍（`0.190 → 0.813 → 3.260`），很快把激活冲爆。把隐藏层学习率乘上 `256 / n` 后，激活改变量稳稳留在 `0.20` 附近。

Yang 等人在 2022 年把这套分析系统化成 **μP（Maximal Update Parametrization）**，核心目标是让宽度趋于无穷时，每层激活和每步激活增量同时维持在常数尺度。对 Adam 训练，实践中有两条主线：

1. μP 宽度迁移（Cerebras-GPT、MiniCPM 等采用）：隐藏层权重按 `1/fan_in` 初始化、学习率按 `1/width` 缩放，输出层 logits 额外乘 `1/width`，小宽度的最优学习率就能直接搬到大宽度。局限是它只覆盖宽度扩展，深度扩展需要额外缩放，改换归一化层或优化器也可能破坏迁移前提。
2. 超参数缩放律 + WSD 调度（DeepSeek LLM 采用）：不依赖 μP，直接在多个中小规模上网格搜索最优学习率与 batch 大小，拟合出超参数随算力变化的幂律再外推。同时用 **WSD（warmup-stable-decay）** 替代余弦退火：在稳定的恒定学习率阶段随时存下检查点，想测哪个数据量就从对应检查点接一段短衰减，一次训练就能扫出整条 Chinchilla 曲线所需的多个数据点。

```quiz
单选：标准参数化下，固定 Adam 的学习率，把隐藏层宽度从 1024 加到 4096。一步更新对该层输出的改变量大约怎么变？
- [ ] 不变，因为初始化已经按 1/fan_in 缩放了
- [ ] 变为 1/4，因为每个权重的梯度变小了
- [x] 变为约 4 倍，因为 n 个方向一致的更新在输出端累加
- [ ] 变为 16 倍，因为参数量是宽度的平方
> 初始化缩放只保证了 `xW` 的尺度与宽度无关。更新 `ΔW` 的每个元素约为 lr（Adam 对梯度做了归一化），且梯度是外积、与 x 同向，所以 `x·ΔW` 是 n 个同号项之和，正比于 n，正文实测 0.81 到 3.26。
> Adam 的更新大小与梯度绝对值无关，梯度变小不会让更新变小。参数量增长 16 倍，但每个输出只与一行 n 个权重相关，所以是 n 倍。
```

## 延伸阅读

- [Stanford CS336](https://stanford-cs336.github.io/) Lecture 2（PyTorch 与资源核算）、Lecture 9 与 11（Scaling Laws）
- [Kaplan et al. 2020: Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Hoffmann et al. 2022: Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) 与 [Besiroglu et al. 2024: Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102)
- [Korthikanti et al. 2022: Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
- [Yang et al. 2022: Tensor Programs V (μP)](https://arxiv.org/abs/2203.03466)
- [Transformer Math 101 (EleutherAI)](https://blog.eleuther.ai/transformer-math/)

<details class="course-glossary">
<summary>术语速查</summary>

- `BF16`：16 位脑浮点数，保留 FP32 的 8 位指数防止训练溢出，只保留 7 位小数尾数，占 2 字节。
- `Stride（步长）`：沿张量每一维移动一格时，在底层一维连续内存里需要跳过的元素个数。
- `FLOPs`：浮点运算次数，一次乘法和一次加法各记 1 次，用于衡量模型总计算量。
- `MFU`：模型算力利用率，实测有效吞吐除以芯片理论峰值算力，反映硬件真实吃满程度。
- `算术强度`：总浮点运算次数除以总显存读写字节数，低于硬件拐点受带宽限制，高于拐点受算力限制。
- `混合精度训练`：前向和反向矩阵乘用 BF16 提速省显存，主权重副本与 AdamW 动量保留 FP32 防止小更新被吞。
- `激活重计算`：训练时只存每层入口激活，反向传播需要中间结果时再现算，用额外算力换显存空间。
- `Scaling Laws（缩放律）`：模型测试损失随参数量、数据量和总算力呈幂律下降的经验规律，支持从小模型外推大模型。
- `IsoFLOP 曲线`：固定几档总算力，每档测试不同参数量画出的 U 形损失曲线，谷底对应算力最优配比。
- `μP（Maximal Update Parametrization）`：按宽度缩放初始化与学习率的参数化规则，让小模型调好的学习率可直接迁移到宽模型。
- `WSD 调度`：由预热、恒定学习率和短衰减三段组成的学习率策略，方便在一次训练中切出多个数据量检查点。

</details>
