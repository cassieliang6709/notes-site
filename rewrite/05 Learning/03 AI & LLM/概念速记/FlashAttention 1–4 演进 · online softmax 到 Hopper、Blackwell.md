---
title: FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell
description: online softmax 推导，FA1–FA4 各代针对的瓶颈与改动
type: 学习笔记
updated: 2026-10-21
source: FlashAttention 1–4 论文（arXiv:2205.14135、2307.08691、2407.08608、2603.05451）
tags:
  - 学习笔记
  - Transformer
  - LLM推理
  - GPU
  - FlashAttention
---

# FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell

> **前置知识**：attention 的计算 $O=\operatorname{softmax}\!\left(QK^\top/\sqrt{d_k}\right)V$；FlashAttention 的基本思路（分块、重计算）见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention]]；HBM（GPU 显存）、SRAM / shared memory（SM 上的片上高速存储）、warp（32 个线程组成的调度单位）等硬件概念见 [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构]]。

> [!abstract] 要点
> - safe softmax 要读 3 遍；online softmax 边扫边用 $e^{m_{old}-m_{new}}$ 修正，降到 2 遍；再把 $\tilde O$ 也在线累加，K/V 只读 1 遍
> - 状态 $(m, \ell, \tilde O)$ **可以两两合并且满足结合律** → 能分块、能并行（Flash-Decoding）
> - FA1 解决显存读写；FA2 减少非矩阵乘 FLOPs、改并行划分；FA3、FA4 解决 exp 等非矩阵乘运算和数据搬运拖慢 Tensor Core
> - FA2：`grid = (Q块数, B*H)`，每个 block 固定一个 $Q_i$ 扫完全部 KV
> - FA3：TMA 搬数据 + 生产者/消费者 warpgroup + 异步 WGMMA + ping-pong + warpgroup 内流水重叠

---

## 1. Online Softmax

### 1.1 safe softmax 要读三遍
$$
m = \max_j x_j,\qquad d = \sum_j e^{x_j - m},\qquad y_i = \frac{e^{x_i - m}}{d}
$$
1. 求 max → 2. 求和 → 3. 归一化。前两遍有依赖（求 $d$ 必须先有 $m$）。GPU 上瓶颈常在读显存，多一遍就多一份开销。

### 1.2 边走边修正
状态 $(m, d)$，初始 $m_0=-\infty$，$d_0=0$：
$$
\boxed{
\begin{aligned}
m_i &= \max(m_{i-1},\ x_i)\\
d_i &= d_{i-1}\cdot e^{\,m_{i-1}-m_i} \;+\; e^{\,x_i-m_i}
\end{aligned}}
$$
**归纳证明**：若 $d_{i-1}=\sum_{j<i} e^{x_j - m_{i-1}}$，乘上 $e^{m_{i-1}-m_i}$ 就把基准换成新最大值，再加当前项即得 $d_i=\sum_{j\le i} e^{x_j-m_i}$。缩放因子 $\le 1$，不会溢出。

**例子** $x=[1,3,2]$：

| 步 | $x_i$ | $m$ | $d$ |
|---|---|---|---|
| 0 | – | $-\infty$ | 0 |
| 1 | 1 | 1 | $1$ |
| 2 | 3 | 3 | $e^{-2}+1$ |
| 3 | 2 | 3 | $e^{-2}+1+e^{-1}$ |

### 1.3 两段状态可以合并
$$
m = \max(m_a, m_b),\qquad d = d_a e^{m_a-m} + d_b e^{m_b-m}
$$
满足结合律 → 可以分块、可以多个线程块并行算再合并（Flash-Decoding / split-KV）。

### 1.4 连输出一起在线算
对第 $j$ 个 KV 块：
$$
\begin{aligned}
m_{\text{new}} &= \max(m,\ \text{rowmax}(S_j))\\
P_j &= e^{S_j - m_{\text{new}}}\\
\ell_{\text{new}} &= \ell\cdot e^{m-m_{\text{new}}} + \text{rowsum}(P_j)\\
\tilde O_{\text{new}} &= \tilde O\cdot e^{m-m_{\text{new}}} + P_j V_j
\end{aligned}
$$
最后 $O = \tilde O / \ell$。$\tilde O$ 和 $\ell$ 用同一个缩放因子，因为 $\tilde O$ 就是"用 $V$ 加权的 $\ell$"。

```python
import torch

# 教学版：二维 Q/K/V、非空 KV、无 mask；不是 GPU 优化 kernel。
def online_attention(q, k, v, block=16):
    scale = q.shape[-1] ** -0.5
    # 在 float32 中维护统计量和输出累加器，避免低精度下累计舍入误差。
    qf, kf, vf = q.float(), k.float(), v.float()
    m = qf.new_full((q.shape[0], 1), float("-inf"))
    l = qf.new_zeros((q.shape[0], 1))
    o = qf.new_zeros((q.shape[0], v.shape[-1]))  # 输出维度由 V 决定，不是 Q
    for start in range(0, k.shape[0], block):
        kj, vj = kf[start:start + block], vf[start:start + block]
        scores = (qf @ kj.T) * scale
        m_new = torch.maximum(m, scores.amax(-1, keepdim=True))
        p = torch.exp(scores - m_new)
        alpha = torch.exp(m - m_new)  # 旧状态换到新最大值基准
        l = l * alpha + p.sum(-1, keepdim=True)
        o = o * alpha + p @ vj
        m = m_new
    return o / l

q, k, v = torch.randn(8, 64), torch.randn(100, 64), torch.randn(100, 32)
ref = torch.softmax(q @ k.T / 8, dim=-1) @ v
print(torch.allclose(online_attention(q, k, v), ref, atol=1e-5))  # True
```

### 1.5 实现中的坑
1. **整行被 mask**：$m_{\text{new}}=-\infty$ 时 $e^{-\infty-(-\infty)}$ = NaN。必须同时安全处理差值与该行输出：可将无有效 key 的行定义为零输出，并确保 $\ell=0$ 时不执行 $\tilde O/\ell$；不能仅替换最大值而不处理分母
2. **用 exp2**：GPU 上更快，把 $\log_2 e$ 预先乘进 scale：$e^x = 2^{x\log_2 e}$
3. **保存 LSE**：反向只需每行 $\text{lse}=m+\log\ell$，用 $P=e^{S-\text{lse}}$ 重算；split-KV 合并也靠 LSE
4. **累加器用 fp32**：即使输入是 fp16 / bf16

```quiz
多选：实现 online softmax / FlashAttention 时，下面哪些做法是正确的？
- [x] 某一行被整行 mask 时，`m_new` 是负无穷，要先判断并替换，否则会得到 NaN
- [x] 把 `log2(e)` 预先乘进 scale，用更快的 `exp2` 代替 `exp`
- [ ] 输入是 bf16 时累加器也用 bf16，节省寄存器
- [x] 每行保存 `lse = m + log(l)`，反向重算 P 和 split-KV 合并都靠它
- [ ] 缩放因子 `exp(m_old - m_new)` 可能远大于 1，需要额外防溢出
> 正确：负无穷减负无穷是 NaN，必须特判；`e^x = 2^(x * log2 e)`，exp2 在 GPU 上更快；LSE 一个数就概括了一行的归一化信息。
> 错项：累加器要用 fp32，低精度累加会丢精度；`m_new >= m_old`，所以缩放因子总是不超过 1，不会溢出。
```

---

## 2. $P$ 和 $j$ 是什么

单个 head，$Q,K,V$ 都是 $[N, d]$：$S = QK^\top$ 和 $P=\text{softmax}(S)$ 都是 $[N,N]$，$O=PV$ 是 $[N,d]$。**$P$ 是注意力权重矩阵**，第 $r$ 行是第 $r$ 个 query 对所有 key 的权重。

K、V 沿序列切成 $T=N/B_c$ 块，**$j=1..T$ 是 KV 块编号**；Q 也切成块 $Q_i$（每块 $B_r$ 行）。

```
              K_1    K_2    K_3   ...  K_T      ← j = 1..T
           ┌──────┬──────┬──────┬────┬──────┐
     Q_i   │ S_i1 │ S_i2 │ S_i3 │ .. │ S_iT │
           └──────┴──────┴──────┴────┴──────┘
           S_ij = Q_i K_jᵀ           [B_r, B_c]
           P_ij = exp(S_ij − m_new)   [B_r, B_c]，未归一化
           Õ   += P_ij V_j            [B_r, d]
```
- $P_j$ 还没除以 $\ell$，只是 $P$ 对应位置的**分子**
- 完整的 $S$、$P$ 从未同时存在，每次只有一个 $[B_r,B_c]$ 的小块在 SRAM / 寄存器里

```quiz
单选：FlashAttention 循环中算出的 `P_ij = exp(S_ij - m_new)` 是什么？
- [ ] 完整注意力矩阵 P 的第 j 行，已经归一化
- [x] P 中对应 `[B_r, B_c]` 小块的分子，还没有除以 `l`
- [ ] 第 j 个 KV 块的 softmax 结果，每块内部各自归一化后求平均
- [ ] 一个 `[N, N]` 的矩阵，只是暂存在 SRAM 里
> 正确：`j` 是 KV 块编号，`P_ij` 只是 Q 块 i 和 KV 块 j 之间的小块，按当前最大值算出的未归一化分子，最后整体除以 `l`。
> 错项：它既不是整行也没归一化；块内各自归一化再平均得不到正确 softmax；完整的 `[N, N]` 矩阵在 FlashAttention 中从不同时存在。
```

---

## 3. FA1–4 总览
| 版本 | 年份 | 硬件 | 核心改动 |
|---|---|---|---|
| FA1 | 2022 | A100 及更早 | IO-aware 分块，$N\times N$ 矩阵不进显存 |
| FA2 | 2023 | A100 | 调整并行与 warp 分工，减少非矩阵乘运算 |
| FA3 | 2024 | H100 | 异步硬件 + warp 特化，softmax 与 GEMM 重叠，FP8 |
| FA4 | 2025（代码）/ 2026（论文） | B200 | 软件模拟 exp、有条件 rescale、更深的异步流水 |

### FA1：IO-aware
- **问题**：标准 attention 把 $S$、$P$ 写回 HBM 再读出，瓶颈在显存读写
- **分块**：Q/K/V 切成能放进 SRAM 的块，用 online softmax 累加，避免显式存储 $N\times N$ 注意力矩阵，使该矩阵相关的额外显存从 $O(N^2)$ 降至 $O(N)$ 级别（固定 head 维度时）；这与 HBM IO 复杂度不是一回事。块大小 $B_c=\lceil M/4d\rceil$、$B_r=\min(B_c,d)$（M 为 SRAM 能放的元素数）
- **循环顺序**：外层 KV 块 $j$、内层 Q 块 $i$。每个内层步要从 HBM 读 $O_i, m_i, \ell_i$，更新后写回
- **重计算**：前向只存 $m$、$\ell$（或 LSE），反向从 Q、K 重算 $P$。多出的是 Tensor Core 上的矩阵乘，省掉的是 $\Theta(N^2)$ 的 HBM 读写
- 原论文给出的 HBM IO 复杂度为 $\Theta(N^2d^2/M)$（在论文的 SRAM 容量与维度假设下）；普通 attention 的 IO 复杂度为 $\Theta(Nd+N^2)$，二者不是无条件可直接相除的固定加速比；A100 上只达到峰值的 25%–40%
- 推导、实测数据见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention]] §3、§5、§6

### FA2：并行与分工
FA1 在 A100 上只跑到峰值的 25%–40%，原因不在访存，而在 GPU 内部的工作划分。

1. **减少非矩阵乘 FLOPs**。A100 的 FP16/BF16 矩阵乘峰值 312 TFLOPs，非矩阵乘的 FP32 运算只有 19.5 TFLOPs，**一次非矩阵乘 FLOP 约等于 16 次矩阵乘 FLOP 的代价**。两处改动：
   - 循环里不再每步把 $\tilde O$ 除以 $\ell$，只乘 rescale 因子，最后除一次
   - 反向只存 $L=m+\log\ell$ 一个数，不再分别存 $m$ 和 $\ell$
2. **序列方向并行**：FA1 一个线程块负责一个 (batch, head)；FA2 再把 Q 块分给不同线程块（见 §4）。反向按 KV 块分线程块，dQ 用 atomic add 累加
3. **交换循环顺序 + 改 warp 分工**：
   - FA1 外层 KV、内层 Q → $O$ 反复读写显存；FA2 外层 Q、内层 KV → $O_i$ 一直在寄存器
   - FA1 的 4 个 warp 切 K（split-K），要经 shared memory 归约；FA2 按 Q 切，warp 间无需通信
4. 支持 head dim 到 256，原生支持 MQA / GQA（按下标找 KV 头，不复制）
- 效果：比 FA1 快约 2×；A100 上前向达峰值的 73%（约 230 TFLOPs），反向 63%；GPT 类模型端到端训练每卡 225 TFLOPs

```quiz
单选：FA2 论文强调要减少 rescale、除法这类非矩阵乘运算，哪怕它们的 FLOPs 只占很小比例。原因是什么？
- [ ] 非矩阵乘运算会写 HBM，而矩阵乘不会
- [x] A100 上非矩阵乘 FP32 吞吐只有矩阵乘的约 1/16，少量这类运算也会占掉可观的时间
- [ ] 除法在 GPU 上结果不精确，需要尽量避免
- [ ] 非矩阵乘运算不能并行，只能由单个线程执行
> 正确：312 TFLOPs 对 19.5 TFLOPs，每个非矩阵乘 FLOP 约贵 16 倍，所以把除法推迟到最后、只存 LSE 都能明显提速。
> 错项：这些运算在寄存器里完成，不涉及 HBM；除法精度不是问题；它们照样由大量线程并行执行，只是走的是 CUDA Core 而不是 Tensor Core。
```

```quiz
多选：FA2 把循环顺序改成"外层 Q、内层 KV"，并把 warp 改成按 Q 切分。这带来了哪些好处？
- [x] `O_i` 及其 `m`、`l` 可以一直留在寄存器里，扫完全部 KV 后只写一次 HBM
- [x] 各 warp 负责不同的 Q 行，彼此不需要经 shared memory 做归约
- [ ] 每个线程块不再需要读全部 K、V，总访存减半
- [ ] attention 的数学结果因此更精确
> 正确：FA1 外层 KV、内层 Q，`O` 要反复读写显存；FA1 的 warp 切 K（split-K），结果要经 shared memory 归约。FA2 两点都避免了。
> 错项：FA2 每个线程块仍要读全部 K、V（多半命中 L2）；FA1 到 FA4 的数学都一样，改的只是执行方式。
```

### FA3：Hopper（详见 §5）
**瓶颈变化**：H100 SXM5 的 FP16 矩阵乘 989 TFLOPs，而 exp 这类特殊函数只有 3.9 TFLOPs（每 SM 每周期 16 次 × 132 SM × 1830 MHz），相差约 256 倍。head dim 128 时矩阵乘 FLOPs 约是 exp 次数的 512 倍，算下来 **exp 耗时可达矩阵乘的一半**。FA2 的同步写法又让搬数据、矩阵乘、exp 依次执行。

改动：
1. **异步 + warp 特化**：TMA 搬数据、WGMMA 异步矩阵乘，生产者 warpgroup 只搬数据，消费者 warpgroup 只算
2. **GEMM 与 softmax 交错**：warpgroup 之间 ping-pong（head dim 128、N=8192 的 FP16 前向从 570 提到 620–640 TFLOPs），warpgroup 内部跨迭代流水
3. **FP8**：
   - 块量化：每个块一个缩放系数，而不是整个张量一个
   - 非相干处理（incoherent processing）：Q、K 都乘同一个随机正交矩阵 $M$（用 Hadamard 变换实现，$O(d\log d)$）。因为 $MM^\top=I$，$(QM)(KM)^\top=QK^\top$ 不变，但离群值被打散到各维，量化误差变小
   - 数值误差比基线 FP8 attention 低 2.6 倍
- 效果：比 FA2 快 1.5–2.0×；BF16 约 740 TFLOPs（~75% 利用率），FP8 接近 1.2 PFLOPs

### FA4：Blackwell
**瓶颈变化**：B200 的 Tensor Core 吞吐比 H100 再翻一倍，但 shared memory 带宽和 exp 单元没有同步增长，**exp 和 shared memory 读写成为主要瓶颈**。论文《FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling》（2026），实现全部用 Python 里的 CuTe-DSL 写成。
1. **软件模拟 exp2**：一部分 exp 不走 SFU，交给 FMA 单元用多项式近似算。做法是 $2^x$ 拆成整数部分和小数部分：小数部分用低次多项式近似，整数部分直接写进浮点数的指数位。Modal 的逆向分析给出的是三次多项式
2. **有条件 rescale**：只有最大值增长超过阈值才 rescale $\tilde O$，否则沿用旧 $m$。分子与分母必须使用一致的指数基准；在实数精确运算下，改变基准不改变 softmax 结果，但浮点实现中的近似指数与舍入仍产生数值误差。阈值帮助限制指数范围、兼顾数值稳定性与 rescale 成本
3. **更深的异步流水 + 更大的 tile**：累加器放在 TMEM（Blackwell 上专给 Tensor Core 用的片上内存），用 tcgen05 指令发 MMA；warp 分工拆成 load、MMA、softmax、correction（负责 rescale）几类
4. **反向**：用 TMEM 和 2-CTA MMA 模式（两个 CTA 合作做一个更大的矩阵乘）减少 shared memory 流量和 atomic add
- 效果（B200，BF16）：最高 1613 TFLOPs（71% 利用率），比 cuDNN 9.13 快最多 1.3×，比 Triton 实现快最多 2.7×

```quiz
单选：FA4 的“有条件 rescale”在最大值增长不大时沿用旧基准。为什么这样在数学上仍可得到同一个 softmax？
- [ ] 因为增长很小时误差可以忽略，结果是近似的
- [x] 因为分子 `Õ` 和分母 `l` 使用同一个指数基准，归一化时基准抵消；实际浮点计算仍有近似误差
- [ ] 因为 FA4 会在最后再从头重算一遍 softmax
- [ ] 因为 Blackwell 的 Tensor Core 自动处理了缩放
> 正确：实数数学中 softmax 与共同的指数基准无关，但实际浮点数的 exp 近似和舍入会引入误差。阈值是在重缩放开销和指数数值范围间折中，并非保证逐位精确。
> 错项：不能因此断言浮点实现完全精确；没有从头重算；缩放由 kernel 控制，而不是 Tensor Core 自动完成。
```

---

## 4. FA2 怎么把 Q 块分给不同线程块

**靠 kernel 启动时的 grid 形状。** 每个 block 读取自己的 `blockIdx`（Triton 中 `tl.program_id`）来决定处理哪块数据。

```python
grid = (cdiv(Lq, BLOCK_M), B * H)
#       └─ Q 被切成几块      └─ (batch, head) 组合数
flash_attn_fwd[grid](Q, K, V, O, ...)
```
batch=2、head=16、长度 4096、`BLOCK_M=128` → $32\times32=1024$ 个 block，硬件调度器把它们依次分到 132 个 SM 上。

```python
@triton.jit
def flash_attn_fwd(Q, K, V, O, ...):
    i  = tl.program_id(0)        # 第 i 个 Q 块
    bh = tl.program_id(1)        # 第 bh 个 (batch, head)
    q = tl.load(Q 的第 i 块)      # 之后一直在 SRAM / 寄存器
    m = full([BLOCK_M], -inf);  l = zeros([BLOCK_M]);  acc = zeros([BLOCK_M, d])
    for j in range(0, Lk, BLOCK_N):
        k = tl.load(K 的第 j 块);  v = tl.load(V 的第 j 块)
        s = tl.dot(q, tl.trans(k))
        # ... online softmax 更新 m、l、acc
    tl.store(O 的第 i 块, acc / l[:, None])   # 只写一次
```

**为什么能拆**：softmax 按行进行，$O_r$ 只依赖 $Q_r$ 和全部 K、V，与其他 query 无关 → Q 块之间无需通信。代价是每个 block 都要读全部 K、V，但大多命中 L2。

```
FA1:  grid = (B*H,)              ← 只在 batch、head 上并行
      for j in KV块: for i in Q块: 读 O_i、m_i、l_i → 更新 → 写回 HBM
FA2:  grid = (Q块数, B*H)         ← 多了序列方向
      固定 Q_i; for j in KV块: 更新寄存器中的 acc; 最后写一次 O_i
```
- FA1 在 batch=1、head=16 时只有 16 个 block，132 个 SM 大多闲着
- **causal 负载不均**：靠后的 Q 块工作量大，通常让它们先启动
- **decode 时只有 1 个 query** → 序列并行失效 → Flash-Decoding 改为沿 KV 切分，用 LSE 合并（§1.3）

---

## 5. FA3 在 H100 上的实现

### 5.1 为什么 FA2 在 H100 上只有 ~35%
| 环节 | FA2（Ampere 写法） | H100 上的问题 |
|---|---|---|
| 矩阵乘 | `mma.sync`：单 warp、同步 | 达不到 Hopper 峰值，全速只能用 `wgmma` |
| 读数据 | `cp.async`：每线程自己算地址 | 占线程和寄存器 |
| 流程 | 读 → GEMM → softmax → GEMM 依次执行 | softmax 时 Tensor Core 闲，GEMM 时 SFU 闲 |

### 5.2 改动一：TMA 搬数据
TMA 是每个 SM 上专门在 HBM 和 shared memory 之间搬多维张量块的硬件单元。
1. **host 端建张量描述符**（tensor map）：地址、形状、步长、块大小、swizzle
2. **kernel 里一个线程发一条指令**，地址计算、越界、swizzle 都由硬件完成
3. **用 mbarrier 通知完成**：先登记预计字节数，数据全部到达后 barrier 翻转

```cpp
if (threadIdx.x == 0) {
    mbarrier_arrive_expect_tx(&bar_K[stage], bytes_of_K_tile);
    tma_load(&tensormap_K, smem_K[stage], &bar_K[stage], /*坐标*/ j, 0);
}
mbarrier_wait(&bar_K[stage], phase);   // 消费者等待数据到达
```

### 5.3 改动二：WGMMA 异步矩阵乘
warpgroup = 4 个 warp = 128 线程。`wgmma.mma_async` 由一个 warpgroup 共同发出，**异步执行**。B 必须在 shared memory，A 可在 shared memory 或寄存器，累加器在寄存器。
```cpp
wgmma_fence();                    // 操作数已就绪
wgmma(acc_S, smem_Q, smem_K);     // 发出 S = Q Kᵀ，立即返回
wgmma_commit_group();
// ... 可以做别的事，比如 softmax ...
wgmma_wait_group<0>();            // 等结果
```

### 5.4 改动三：warp 特化（生产者 / 消费者）
```
┌────────────────────────── 一个 CTA（head dim=128）───────────────────┐
│  Warpgroup 0：生产者 —— 只发 TMA，循环加载 K_j、V_j 到环形缓冲区        │
│  Warpgroup 1：消费者 A        Warpgroup 2：消费者 B                    │
│    负责 Q 块一部分行            负责 Q 块另一部分行                      │
│  SMEM 环形缓冲区：[ K/V stage 0 ] [ K/V stage 1 ]                      │
│    每个 stage：full（可读）/ empty（可覆盖）两个 mbarrier                 │
└──────────────────────────────────────────────────────────────────────┘
生产者：for j: 等 empty[s] → TMA 加载到 stage s → （完成后自动 full[s]）
消费者：for j: 等 full[s]  → 计算                → 标记 empty[s]
```
**`setmaxnreg` 重分配寄存器**：
```cpp
if (warpgroup_id == 0) setmaxnreg_dec<24>();    // 生产者几乎不需要寄存器
else                   setmaxnreg_inc<240>();   // 消费者要存 Õ 和 S
```

### 5.5 改动四：ping-pong（两个消费者之间重叠）
```
时间 →
WG1:  [ GEMM ][ softmax ][ GEMM ][ softmax ][ GEMM ] ...
WG2:          [ GEMM ]  [ softmax ][ GEMM ][ softmax ] ...
```
用 named barrier（编号的 `bar.sync`）强制两者的 GEMM 错开：WG1 做完 GEMM 通知 WG2，反之亦然。

```quiz
单选：FA3 的 ping-pong 调度让两个消费者 warpgroup 的 GEMM 错开执行，主要目的是什么？
- [ ] 让两个 warpgroup 不会同时读 shared memory，避免 bank conflict
- [x] 一个 warpgroup 在 SFU 上做 softmax 时，另一个正好用 Tensor Core 做 GEMM，两类硬件都不闲着
- [ ] 减少 HBM 访问次数，因为两个 warpgroup 共享同一个 Q 块
- [ ] 让生产者 warpgroup 有时间重新分配寄存器
> 正确：FA2 的写法是依次执行，softmax 时 Tensor Core 闲、GEMM 时 SFU 闲。错开两个消费者，让它们的 GEMM 与 softmax 交替重叠。
> 错项：ping-pong 针对的是计算单元利用率，不是 bank conflict 或 HBM 访问；寄存器重分配由 `setmaxnreg` 在开始时完成，与 ping-pong 无关。
```

### 5.6 改动五：warpgroup 内部流水重叠
```python
S = wgmma(Q, K_0ᵀ);  wait()
P = softmax_update(S)
for j in 1 .. T-1:
    S_next = wgmma_async(Q, K_jᵀ)           # ① 发出下一块 QKᵀ
    wgmma_async(acc_O += P @ V_{j-1})       # ② 发出当前块 PV
    wait(S_next)
    P_next = softmax_update(S_next)         # ③ SFU 上做 softmax，② 仍在 Tensor Core 上跑
    wait(acc_O)
    rescale(acc_O)
    P = P_next
acc_O += P @ V_{T-1};  O = acc_O / l
```
代价：同时存 $S_{\text{next}}$ 和 $P$，寄存器压力更大 → 这也是要给消费者多分寄存器的原因。

### 5.7 五个改动的关系
```
        TMA（硬件搬运）                    ← 改动一
              │
     生产者 WG：环形缓冲区 + mbarrier       ← 改动三：搬运与计算重叠
              │
  ┌───────────┴───────────┐
消费者 WG1             消费者 WG2          ← 改动四：ping-pong
  WGMMA 异步                               ← 改动二
  WG 内流水重叠                             ← 改动五
```
**FA3 的数学和 FA2 完全一样**，区别全在执行方式：从依次执行变成数据搬运、矩阵乘、softmax 同时运行的流水线。

---

## 相关
- [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention · 分块 + online softmax + 重计算]]（基础机制、反向、GQA）
- [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级]]（SM、TMA、shared memory、bank conflict、exp 瓶颈）
- [[05 Learning/03 AI & LLM/CS336/CS336 L6 · Kernel 与 Triton|CS336 L6 · Kernel 与 Triton]]

## 自测题

> [!question]- safe softmax 为什么要读三遍数据？online softmax 怎么降到更少？
> safe softmax 要先求 max，再求 $\sum e^{x_j-m}$，最后归一化，前两遍有依赖。online softmax 边扫边维护 $(m,d)$，遇到更大的 max 时用 $e^{m_{old}-m_{new}}$ 修正已有的和，降到 2 遍；再把 $\tilde O$ 也在线累加，K/V 只需读 1 遍。

> [!question]- 为什么 online softmax 的状态可以分块并行计算？
> 两段状态 $(m_a,d_a)$、$(m_b,d_b)$ 可以用 $m=\max(m_a,m_b)$、$d=d_a e^{m_a-m}+d_b e^{m_b-m}$ 合并，且满足结合律，所以可以分块、由多个线程块并行算再合并（Flash-Decoding / split-KV）。

> [!question]- FA2 的 grid 是怎么划分的？为什么 Q 块之间不需要通信？
> `grid = (Q块数, B*H)`，每个 block 固定一个 $Q_i$ 扫完全部 KV。softmax 按行进行，$O_r$ 只依赖 $Q_r$ 和全部 K、V，与其他 query 无关，所以 Q 块之间无需通信。

> [!question]- decode 阶段为什么 FA2 的序列并行会失效？怎么办？
> decode 时只有 1 个 query，Q 方向切不出多个块。Flash-Decoding 改为沿 KV 切分，每块算出局部状态后用 LSE 合并。

> [!question]- FA3 相比 FA2 在 H100 上做了哪些改动？数学上有区别吗？
> TMA 硬件搬数据、WGMMA 异步矩阵乘、warp 特化（生产者 / 消费者 warpgroup）、两个消费者之间 ping-pong、warpgroup 内部流水重叠。数学和 FA2 完全一样，区别全在执行方式：数据搬运、矩阵乘、softmax 同时运行。

> [!question]- FA4 在 Blackwell 上要解决的主要瓶颈是什么？
> B200 的 Tensor Core 更快，exp 成为主要瓶颈。FA4 用 FMA 单元软件模拟部分 exp2，并且只在最大值增长超过阈值时才 rescale $\tilde O$。
