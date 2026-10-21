---
title: FlashAttention · 分块 + online softmax + 重计算
description: FlashAttention 用分块、online softmax、重计算省访存
type: 学习笔记
updated: 2026-10-22
source: Dao et al., FlashAttention (arXiv:2205.14135)；FlashAttention-2 (arXiv:2307.08691)；flash-attention 源码
tags:
  - 学习笔记
  - Transformer
  - LLM推理
  - GPU
---

# FlashAttention · 分块 + online softmax + 重计算

> **前置知识**：attention 的计算 $O=\text{softmax}(QK^\top/\sqrt d)\,V$ 与 softmax 的定义；多头注意力与 GQA 见 [[05 Learning/03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA]]；GPU 层级与 roofline 见 [[05 Learning/03 AI & LLM/CS336/CS336 L5 · GPU 与 TPU|CS336 L5]]。

> [!abstract] 要点
> - FlashAttention 是**精确** attention，不是近似：只改计算顺序，不把 N×N 的 S、P 写进 HBM，额外显存 O(N²) → O(N)
> - 瓶颈是 HBM 带宽而非算力；块大小由 SRAM 容量 M 决定：$B_c=\lceil M/4d\rceil$，$B_r=\min(B_c, d)$
> - HBM 访问量从 $\Theta(Nd+N^2)$ 降到 $\Theta(N^2d^2/M)$；FLOPs 不变（反向还多一点）
> - online softmax 每来一个 KV 块就用 $e^{m_{old}-m_{new}}$ 修正已累加的 $\ell$ 和 $O$
> - 反向只存每行的 logsumexp，现算 P：多花的 FLOPs 远比省下的 HBM 读写便宜

---

## 1. GPU 的 SM、SRAM 与 HBM

```
┌──────────────────── GPU 芯片 ────────────────────┐
│  SM0     SM1     SM2    ...   SM107  （A100 共 108 个）│
│  每个 SM 内部：                                     │
│   • 64 个 FP32 核 + 4 个 Tensor Core                │
│   • 寄存器 256 KB                                   │
│   • 共享内存/L1 192 KB   ← FlashAttention 说的 SRAM │
│                                                  │
│            L2 cache 40 MB（所有 SM 共享）           │
└──────────────────────────────────────────────────┘
                     ↕  ~1.5–2 TB/s   ← 瓶颈在这
            HBM 显存 40/80 GB（片外）
```
（H100：132 个 SM，每个 228 KB 共享内存，L2 50 MB）

- **SM（Streaming Multiprocessor）**：真正干活的计算单元。kernel 被切成很多**线程块**分发到各 SM；**一个线程块只跑在一个 SM 上，只能用该 SM 的共享内存**
- **SRAM（Static RAM）**：6 个晶体管锁存一位，不用刷新 → 极快但占面积大，只能做很小。FlashAttention 论文里的 "SRAM" 指 shared memory（加寄存器）
- **DRAM / HBM**：1 电容 + 1 晶体管一位，要刷新 → 慢但密度高，能做几十 GB

| | 容量 | 带宽（A100） |
|---|---|---|
| HBM | 40–80 GB | ~1.5–2 TB/s |
| SRAM（全部 SM 合计） | ~20 MB | ~19 TB/s（约快 10 倍） |

完整的内存层级与 H100 数据见 [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级]]。

---

## 2. 问题：标准 attention 卡在搬数据
```
S = Q @ Kᵀ        → 写 (N, N) 到 HBM
P = softmax(S)    → 读 S，写 P 到 HBM
O = P @ V         → 读 P
```
- 读 Q、K、V、写 O 是 $\Theta(Nd)$；读写 S、P 是 $\Theta(N^2)$。合计 **$\Theta(Nd+N^2)$ 次 HBM 访问**；N 远大于 d（如 N=8192、d=128）时 $N^2$ 项占绝对多数
- N = 8K、32 头、fp16：单层单样本的 S 就 **4 GB**（$8192^2\times 2\,\text{B}\times 32$），要在 HBM 里来回读写好几遍
- softmax、mask、dropout 每个元素只做几次运算，算术强度极低 → **memory-bound**，Tensor Core 大部分时间在等数据
- 训练时还得把 P 存下来给反向 → 显存 O(N²)

FlashAttention 的出发点（IO-aware）：**数据尽量留在 SRAM 里算完，少碰 HBM。**

```quiz
多选：关于 FlashAttention 为什么比普通 attention 快，下面哪些说法正确？
- [x] 普通 attention 的时间主要花在 HBM 读写 N×N 的 S、P 上，是 memory-bound
- [x] FlashAttention 让 S、P 只以小块形式留在 SRAM 里，不完整写入 HBM，从而大幅减少访存
- [ ] FlashAttention 把 attention 的 FLOPs 从 `O(N^2 d)` 降到了 `O(N d)`
- [ ] FlashAttention 用近似的 softmax 换速度，结果和标准 attention 有微小差别
> 正确：瓶颈是 HBM 带宽而不是算力，FlashAttention 是 IO-aware 的，省的是 HBM 读写。
> 错项：FLOPs 仍然是 `O(N^2 d)`，反向还因为重计算多了一点；结果和标准 attention 完全相同，不是近似。
```

---

## 3. 分块（tiling）
Q 切成大小 $B_r$ 的行块，K/V 切成大小 $B_c$ 的块：
```
for 每个 Q 块（留在 SRAM）:
    for 每个 K/V 块:
        读入 K_j, V_j → 在 SRAM 里算 s = Q_i K_jᵀ → 更新 O_i
    把 O_i 写回 HBM（只写一次）
```
- S 只以 $B_r\times B_c$ 的小块出现在 SRAM 里，**从不完整写入 HBM**
- 上面是 FA2 的循环顺序（外层 Q、内层 KV）。FA1 论文是外层 KV、内层 Q，$O_i$ 要反复读写 HBM，区别见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell|FA1–4 演进]]

### 块大小：$B_c$、$B_r$ 与 SRAM 容量 M
设一个 SM 的 SRAM 能放 M 个元素。一次内层迭代要同时放下 $Q_i, O_i$（各 $B_r\times d$）和 $K_j, V_j$（各 $B_c\times d$），大约 $4\cdot B\cdot d \le M$。FA1 论文（Algorithm 1）取：
$$
B_c=\left\lceil \frac{M}{4d}\right\rceil,\qquad B_r=\min\!\left(\left\lceil \frac{M}{4d}\right\rceil,\ d\right)
$$
- $B_r\le d$ 保证分数块 $S_{ij}$ 也放得下：$B_r\times B_c\le d\cdot \frac{M}{4d}=\frac{M}{4}$
- 例：M = 49152 个 fp32 元素（192 KB），d = 64 → $B_c=192$，$B_r=64$；d = 128 → $B_c=B_r=96$
- **head dim d 越大，块越小**
- 公式只给量级。实际 kernel 还要算上寄存器、warp 数、双缓冲，块大小靠手调：FA2 在 {64, 128} × {64, 128} 里按 head dim 挑

难点：softmax 要整行的最大值和总和，但一次只能看到一块 → online softmax。

```quiz
单选：按 FA1 论文的取法 `B_c = ceil(M / 4d)`、`B_r = min(B_c, d)`，SRAM 容量 M 不变，head dim 从 64 增大到 128，会发生什么？
- [ ] 块变大，因为每行数据更多，一次能处理更多信息
- [x] 块变小，因为每一行占 d 个元素，同样的 SRAM 只能放更少的行
- [ ] 块大小不变，块大小只和序列长度 N 有关
- [ ] `B_r` 变大到 128，`B_c` 不变
> 正确：Q、K、V、O 四个块每行都是 d 个元素，`4 * B * d <= M`，d 翻倍时 B 大约减半。
> 错项：块大小由 SRAM 容量和 d 决定，与 N 无关，N 只决定要切多少块；`B_c` 随 d 变小，`B_r` 还要再取 `min`，不会涨到 128。
```

---

## 4. online softmax（边算边修正）
softmax 为数值稳定要减最大值：`softmax(s)_k = exp(s_k − m) / Σ exp(s_k − m)`

每行维护三个量：$m$ 当前最大值、$\ell$ 当前分母、$O$ 当前未归一化的输出，初值 $m=-\infty,\ \ell=0,\ O=0$。第 j 个块 $S_j=Q_iK_j^\top/\sqrt d$ 到来时：
$$
\begin{aligned}
m_{\text{new}} &= \max\big(m_{\text{old}},\ \text{rowmax}(S_j)\big)\\
\tilde P_j &= \exp(S_j - m_{\text{new}})\\
\ell_{\text{new}} &= e^{\,m_{\text{old}}-m_{\text{new}}}\,\ell_{\text{old}} + \text{rowsum}(\tilde P_j)\\
O_{\text{new}} &= e^{\,m_{\text{old}}-m_{\text{new}}}\,O_{\text{old}} + \tilde P_j V_j
\end{aligned}
$$
全部块走完后 $O = O/\ell$。

```python
m_new = max(m, s.max())        # 最大值可能变大
scale = exp(m - m_new)         # 之前按旧 m 算的，乘这个系数修正
p     = exp(s - m_new)
l     = l * scale + p.sum()
o     = o * scale + p @ V_j
m     = m_new
# 全部块走完：O = o / l
```
- **rescale 因子** $e^{m_{\text{old}}-m_{\text{new}}}$：因为 $e^{x-m_{old}}\cdot e^{m_{old}-m_{new}}=e^{x-m_{new}}$，旧累加值乘一个系数就换到新基准，不用回头重算
- $m_{\text{new}}\ge m_{\text{old}}$，因子 ≤ 1，不会溢出
- $\ell$ 和 $O$ 乘同一个因子：两者的旧项都是按 $m_{\text{old}}$ 累加的
- 坑：某行被整行 mask 时 $m_{\text{new}}=-\infty$，$-\infty-(-\infty)$ 得 NaN，要特判

### 实测验证
```python
def flash(q, K, V, Bc):
    m = torch.full((q.shape[0], 1), -float('inf')); l = torch.zeros(q.shape[0], 1); o = torch.zeros_like(q)
    for j in range(0, K.shape[0], Bc):
        s = q @ K[j:j+Bc].T / d**0.5
        m_new = torch.maximum(m, s.max(-1, keepdim=True).values)
        p = torch.exp(s - m_new); scale = torch.exp(m - m_new)
        l = l * scale + p.sum(-1, keepdim=True)
        o = o * scale + p @ V[j:j+Bc]
        m = m_new
    return o / l
```
```
S=8, d=4, 每块 2 个 key
分块 online softmax == 标准 attention: True
```

```quiz
单选：online softmax 处理到新的 K 块时，发现这一块里的最大值比之前的 `m` 更大。对已经累加好的 `l` 和 `o` 应该怎么做？
- [ ] 丢弃之前的结果，从第一个块开始按新最大值重算
- [x] 两者都乘上 `exp(m_old - m_new)` 修正，再加上新块的贡献
- [ ] 不用处理，减最大值只是为了数值稳定，用哪个最大值结果都一样
- [ ] 只修正 `l`，`o` 在最后除以 `l` 时会自动修正
> 正确：旧结果是按 `m_old` 算的，因为 `exp(x - m_old) * exp(m_old - m_new) = exp(x - m_new)`，乘一个系数就能换到新基准，不用回头重算。
> 错项：重算会失去分块的意义；最终比值确实与基准无关，但 `l` 和 `o` 中新旧两部分必须用同一个基准，混用会出错；`o` 和 `l` 里的旧项都按旧基准累积，两个都要乘系数。
```

---

## 5. IO 复杂度：省了多少 HBM 访问
FA1 论文 Theorem 2（N 序列长度，d head dim，M SRAM 大小，$d\le M\le Nd$）：

| | HBM 访问量 |
|---|---|
| 标准 attention | $\Theta(Nd+N^2)$ |
| FlashAttention | $\Theta(N^2d^2/M)$ |

推导（按 FA1 的循环顺序）：K、V 每块只读一次，共 $\Theta(Nd)$；但每处理一个 KV 块都要把全部 Q、O 扫一遍，共 $T_c=N/B_c=\Theta(Nd/M)$ 遍，每遍 $\Theta(Nd)$ → 合计 $\Theta(N^2d^2/M)$。

- 典型 d = 64–128、M ≈ 100 KB 时 $d^2/M$ 远小于 1，$N^2d^2/M$ 比 $N^2$ 小很多倍
- 论文 Proposition 3：对所有 $M\in[d, Nd]$，**不存在** HBM 访问量为 $o(N^2d^2/M)$ 的精确 attention 算法，这个量级已经最优
- 实测（A100，GPT-2 medium，N=1024，d=64，16 头，batch 64，前向 + 反向）：

| | GFLOPs | HBM 读写 | 用时 |
|---|---|---|---|
| 标准 attention | 66.6 | 40.3 GB | 41.7 ms |
| FlashAttention | 75.2 | 4.4 GB | 7.3 ms |

FLOPs 多了 13%（重计算），HBM 读写少了约 9 倍，总时间快约 5.7 倍：**时间由访存决定，不由 FLOPs 决定。**

---

## 6. 反向重计算（recomputation）
- 标准反向要用 P（N×N），所以前向得把 P 存进 HBM
- FlashAttention 前向只存 O 和每行一个数：logsumexp $L = m + \log \ell$（O(N)）
- 反向时重新读 Q、K、V 块，用 $P = \exp(QK^\top/\sqrt d - L)$ 在 SRAM 里**现算** P，再算 dQ、dK、dV

**为什么划算**：
1. 多出来的是一次 $QK^\top$ 和 exp。矩阵乘跑在 Tensor Core 上，是 compute-bound 的，额外 FLOPs 只占一小部分（上表 66.6 → 75.2 GFLOPs）
2. 省掉的是 $\Theta(N^2)$ 的 HBM 读写（把 P 写出去、反向再读回来），而 attention 恰好卡在访存
3. 额外显存从 O(N²) 降到 O(N)，长序列下能放更大的 batch 或更长的上下文

这是**用算力换访存**。和 activation checkpointing 不同：checkpointing 用时间换显存，会变慢；FlashAttention 的重计算既省显存又更快。

```quiz
单选：FlashAttention 反向传播时需要注意力概率 P，它是怎么得到的？
- [ ] 前向时把完整的 P 存进 HBM，反向直接读取
- [ ] 前向时把 P 压缩成 FP8 存下来，反向时解压
- [x] 前向只存每行的 logsumexp `L`，反向时重新读 Q、K 块，用 `exp(QK^T - L)` 在 SRAM 里现算
- [ ] 反向不需要 P，梯度可以只用 O 和 dO 算出来
> 正确：只存 `O(N)` 的 `L`，反向现算 P，多花一点算力但省掉大量 HBM 读写，整体更快。
> 错项：存完整 P 正是要避免的 `O(N^2)` 显存；压缩存储不是 FlashAttention 的做法；反向算 dQ、dK、dV 都要用到 P。
```

---

## 7. 多头在训练时怎么跑（FA2）
输入布局 `q: (B, S, Hq, d)`、`k/v: (B, S, Hkv, d)`，按 stride 直接读，不需要先 transpose 成 contiguous（stride 见 [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]）。**各头互不相关，当成额外的 batch 维并行。**

**前向**：`grid = (N/Br 个 Q 块, B, Hq)`，每个线程块负责（样本 b, 头 h, 第 m 个 Q 块）
1. Q 块读进 SRAM
2. 循环 K/V 块，online softmax 累加
3. 写出 O 和 logsumexp `L`

**反向**：`grid = (N/Bc 个 KV 块, B, H)`
- 每个线程块拿住 K_j、V_j，遍历所有 Q 块，用 L 重算 P
- dK_j、dV_j 在寄存器累加，最后写一次
- dQ 被多个 KV 块写 → 用 fp32 `atomicAdd` 累加到 `dq_accum`

---

## 8. FlashAttention 里的 GQA
### 前向：只改一个指针偏移
```cpp
// flash_fwd_kernel.h（大意）
row_offset_k = ... + (bidh / params.h_h_k_ratio) * params.k_head_stride;
//                    ↑ h_h_k_ratio = Hq/Hkv = g，即 i // g
```
- K/V **不复制**，同组 g 个线程块读同一块显存
- 重复读取多半命中 **L2**（所有 SM 共享），实际 HBM 流量接近 Hkv 份

### 反向：先展开再求和
一个 KV 头的梯度 = 同组 g 个 Q 头贡献之和。g 个线程块同时写同一个 dK 会冲突，FA2（`mha_bwd`）这样处理：
```cpp
if (num_heads_k != num_heads) {
    dk_expanded = torch::empty({B, S, num_heads, d});   // 按 Hq 个头分配，各写各的
    ...
    at::sum_out(dk, dk_expanded.reshape({B, S, Hkv, g, d}), {3});  // 组内求和
}
```

### 解码：把 Q 头当成 Q 位置
解码时 `seqlen_q = 1`，一个线程块只算 1 行 Q 太浪费。满足条件时（`seqlenq_ngroups_swapped`）：
```
q: (B, 1, Hq, d)  →  (B, g, Hkv, d)
```
同组 g 个 Q 头当成 g 个 query 位置，一个线程块读一次 K/V 就算完整组，即 [[05 Learning/03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA 分组查询注意力]] 里的“写法 B：分组广播”。FA3 把它推广为 `PackGQA`。

```quiz
多选：关于 FlashAttention 里的 GQA 支持，下面哪些说法正确？
- [ ] 前向前要先把 K/V 用 `repeat_interleave` 复制成 Hq 个头
- [x] 前向时第 `bidh` 个 Q 头通过 `bidh / g` 找到对应的 KV 头，K/V 不复制
- [x] 反向时 g 个 Q 头会对同一个 KV 头产生梯度，FA2 先按 Hq 个头分别写，再组内求和
- [x] 解码时 `seqlen_q = 1`，可以把同组 g 个 Q 头当成 g 个 query 位置，读一次 K/V 算完整组
> 正确：前向只改指针偏移，同组线程块读同一块显存（重复读多半命中 L2）；反向展开再求和避免写冲突；解码时 PackGQA 提高线程块利用率。
> 错项：FlashAttention 不需要复制 K/V，k/v 可以直接传 Hkv 个头。复制会浪费显存和带宽，这正是 GQA 想避免的。
```

---

## 9. 效果对比
| | 普通 attention | FlashAttention |
|---|---|---|
| 结果 | — | 完全相同 |
| FLOPs | O(N²d) | O(N²d)（反向多一点重算） |
| HBM 读写 | O(N² + Nd) | O(N²d²/M)，M = SRAM 大小，小很多 |
| 额外显存 | O(N²)（存 S、P） | **O(N)**（只存 L） |
| 速度 | — | 通常 2–4× |

显存 O(N²) → O(N)，是 32K / 128K 长上下文能训练的关键之一。

常见误解：
- “FlashAttention 降低了计算复杂度”：没有，FLOPs 仍是 $O(N^2d)$，降的是 HBM 访问和显存；长序列下 attention 依然是平方复杂度
- “结果有误差”：数学上精确；和标准实现的数值差异只来自浮点运算顺序不同

## 10. 版本演进
- **FA1（2022）**：分块 + online softmax + 重计算
- **FA2（2023）**：减少非矩阵乘 FLOPs；外层循环 Q、内层循环 KV，并沿序列维并行；warp 按 Q 切分
- **FA3（2024）**：针对 H100：TMA 异步搬运、WGMMA、warp 特化、GEMM 与 softmax 交错执行、FP8
- **FA4（2025 代码，2026 论文）**：针对 B200：软件模拟 exp、有条件 rescale、TMEM

每一代的具体改动见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell|FA1–4 演进]]。

## 11. 实际怎么用
```python
F.scaled_dot_product_attention(q, k, v, is_causal=True)   # PyTorch 自动选 Flash 后端
F.scaled_dot_product_attention(q, k, v, enable_gqa=True)  # GQA：k/v 直接传 Hkv 个头
# 或
from flash_attn import flash_attn_func
flash_attn_func(q, k, v, causal=True)                     # 布局 (B, S, H, d)，k/v 可以是 Hkv 个头
```
- 布局不同：SDPA 要 `(B, H, S, d)`，`flash_attn_func` 要 `(B, S, H, d)`；形状碰巧对得上时传错不报错，结果却是错的
- SDPA 的 Flash 后端只接受 CUDA 上的 fp16 / bf16；输入是 fp32 等不满足条件时会自动换用其他后端，不会报错

---

## 相关
- [[05 Learning/03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA 分组查询注意力]]（为什么有的代码要复制 KV）
- [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]
- [[05 Learning/03 AI & LLM/概念速记/FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell|FlashAttention 1–4 演进]]（online softmax 推导、FA2 grid、FA3 的 TMA / WGMMA / ping-pong、FA4）
- [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级]]（SRAM 指什么、L1 vs shared memory）
