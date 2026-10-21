---
title: GQA 分组查询注意力 · 多个 Q 头查同一套 KV
description: GQA 多个 Q 头共享 K/V：形状、写法与 KV cache 账本
type: 学习笔记
updated: 2026-10-22
source: Ainslie et al., GQA (arXiv:2305.13245)；Llama 2 (arXiv:2307.09288)；HuggingFace transformers 源码
tags:
  - 学习笔记
  - Transformer
  - LLM推理
---

# GQA 分组查询注意力 · 多个 Q 头查同一套 KV

> **前置知识**：单头 attention 的计算 $\text{softmax}(QK^\top/\sqrt{d})V$、矩阵乘法与张量形状；PyTorch 的 `view` / `transpose` 见 [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]。架构选型脉络见 [[05 Learning/03 AI & LLM/CS336/CS336 L3 · 架构与超参数|CS336 L3]]，推理系统（PagedAttention、batching）见 [[05 Learning/03 AI & LLM/CS336/CS336 L10 · 推理|CS336 L10]]。

> [!abstract] 要点
> - GQA 只把 Wk/Wv 变小（Hkv·dh 行）；Q 头数、注意力图数量（Hq 张）、attention FLOPs 都不变
> - Q 头 i 使用 KV 头 `i // g`，g = Hq/Hkv，相邻 g 个 Q 头一组；MHA（Hkv=Hq）与 MQA（Hkv=1）是特例
> - KV cache 字节 = 2 × L × Hkv × dh × S × B × bytes，比 MHA 省 Hq/Hkv 倍；Llama-2-70B 4K 上下文每条序列 10 GB → 1.25 GB
> - 解码是读 KV cache 的带宽受限过程，所以 cache 变小 = 解码变快 + 能放更大的 batch
> - 实现上不必复制 KV：Q 分组广播或 SDPA `enable_gqa=True`；HF `repeat_kv` 会真实复制，但 cache 仍只存 Hkv 份

## 定义与符号
**GQA（Grouped-Query Attention，分组查询注意力）= 多个 Q 头去查同一套 K/V。** 和 MHA 相比，唯一的改动是 **K/V 的投影矩阵变小了**，所以 K/V 头变少；Q 头数不变。后面的 attention 计算一模一样。

符号约定（全文通用）：
| 符号 | 含义 | Llama-2-70B 取值 |
|---|---|---|
| D | 模型隐藏维度 | 8192 |
| Hq | Q 头数 | 64 |
| Hkv | K/V 头数 | 8 |
| dh | 每个头的维度（= D / Hq） | 128 |
| g = Hq / Hkv | 每组有几个 Q 头共享一个 KV 头 | 8 |
| L | 层数 | 80 |

---

## 0. 前置：MHA 是怎么算的
### 为什么要“多头”
单头 attention 里每个 token 只有**一组**注意力权重，只能用一种方式看上下文。但一句话里同时有多种关系，比如 “The animal didn't cross the street because **it** was tired” 里的 it 既要找指代（animal），又要看句法邻居、语义相关词（tired）。

**多头 = 并行做 H 次独立 attention**，每个头有自己的 Wq/Wk/Wv 切片，学一种“看”的方式，最后拼起来。

### 计算步骤（D=512, H=8, dh=64）
```
x                             (B, S, 512)

① 投影（一个大 GEMM，8 个头一起算）
q = x @ Wq.T                  (B, S, 512)     Wq: (512, 512)
k = x @ Wk.T                  (B, S, 512)
v = x @ Wv.T                  (B, S, 512)

② 切头：512 维拆成 8 头 × 64 维
q → view(B, S, 8, 64) → transpose → (B, 8, S, 64)
k, v 同理                        (B, 8, S, 64)

③ 每个头独立做 attention（batched GEMM，头维当 batch 维）
scores = q @ kᵀ / √64         (B, 8, S, S)    每个头一张 S×S 分数图
scores += causal_mask         未来位置设为 -inf（decoder）
attn   = softmax(scores, -1)  (B, 8, S, S)
out    = attn @ v             (B, 8, S, 64)

④ 拼回去
out → transpose → reshape(B, S, 512)

⑤ 输出投影：把各头信息混合
y = out @ Wo.T                (B, S, 512)     Wo: (512, 512)
```

### 容易忽略的点
- **多头不增加计算量**：dh = D/H，8 个 64 维头和 1 个 512 维单头的投影参数、FLOPs 一样；代价只是 softmax 做 H 次、存 H 张注意力图
- **“切头”只是 reshape**：Wq 的第 0–63 行是头 0 的投影，64–127 行是头 1 的……所以 ① 一个大 GEMM 就够
- **头之间在 ③ 里完全不交流**，信息到 ⑤ 的 Wo 才混合，所以 Wo 不能省
- **除以 √dh**：点积方差 ≈ dh，不缩放 softmax 会接近 one-hot，梯度几乎为零
- **causal mask**：位置 i 只看 ≤ i，所以训练时整段一次并行算完，推理时新 token 的 q 只需查已缓存的 K/V

### 训练 vs 推理
| | 训练 / prefill | 解码（每步 1 个新 token） |
|---|---|---|
| q 形状 | (B, H, S, dh)，全部 token 一起算 | (B, H, **1**, dh)，只算新 token |
| K/V | 当场算出整段 | 新 k/v 追加进 cache，再读整个 cache |
| 分数图 | (S × S)，加 causal mask | (1 × S)，不用 mask（cache 里只有过去） |
| 瓶颈 | 计算（大 GEMM） | 读 KV cache 的带宽 |

### 最短代码
```python
def mha(x, Wq, Wk, Wv, Wo, H):
    B, S, D = x.shape; dh = D // H
    q = (x @ Wq.T).view(B, S, H, dh).transpose(1, 2)   # (B, H, S, dh)
    k = (x @ Wk.T).view(B, S, H, dh).transpose(1, 2)
    v = (x @ Wv.T).view(B, S, H, dh).transpose(1, 2)
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), 1)
    scores = (q @ k.transpose(-1, -2) / dh**0.5).masked_fill(mask, float('-inf'))
    out = scores.softmax(-1) @ v                        # (B, H, S, dh)
    return out.transpose(1, 2).reshape(B, S, D) @ Wo.T
```
**→ GQA 只需改两处**：Wk、Wv 的输出维从 `H·dh` 改成 `Hkv·dh`；第 i 个 q 头查第 `i // g` 个 KV 头。其余一行不动。

---

## 1. 先破除误解：K/V 本来就不是某个 Q 专用的
- 即使在普通 MHA 里，同一个 head 中 S 个 token 的 q 都在查**同一组** K、V
- 类比：**K/V 是资料库，Q 是问题**。资料库只有一份，问题不同 → `softmax(q·Kᵀ)` 得到的权重不同 → 从 V 里取出的结果也不同
- 所以多个 Q 头共享 KV，**不是**“一个 K 代表两个 Q”，而是“两个 Q 头查同一个资料库，各查各的”

### 每个 q 只查一次
“一个 q” = **一个 token 在一个头里的 q 向量**，它只做一次查询：
```
q (1 × dh) 和该头所有可见 k 各点积一次 → 一行分数 (1 × S)
softmax 一次 → 权重 → 对 V 加权求和一次 → 该头输出 (1 × dh)
```
- **MHA**：一个 token 被投影成 H 个 q，各查**自己头**的 K/V，各查一次
- **GQA**：同样 Hq 个 q、各查一次；只是每 g 个 q 查的是**同一份** K/V —— 查询次数和 MHA 一样，**被查的 KV 份数变少**

这个不对称就是 KV cache 存在的原因：

| | 被用几次 | 推理时 |
|---|---|---|
| q | 只在该 token 被处理时用 **1 次** | 用完即丢，**不缓存** |
| k、v | 之后**每个**新 token 都来查它，用 **很多次** | **缓存**（KV cache） |

```quiz
单选：自回归解码时，为什么只缓存 K、V，而不缓存 Q？
- [ ] Q 的维度比 K、V 大，缓存成本太高
- [x] 一个 token 的 q 只在处理它的那一步查询一次就用完了；而 k、v 之后每个新 token 都要来查
- [ ] Q 由 causal mask 屏蔽，后面的 token 看不到
- [ ] Q 每一步都会被 Wo 修改，缓存了也不能复用
> 正确：q 是"提问"，只用 1 次；k、v 是"资料库"，被后续所有 token 反复查询，所以缓存它们才能避免重复计算。
> 错项：MHA 里 q、k、v 维度相同，不是因为大小；causal mask 限制的是"当前 token 只能看过去的 k"，与是否缓存 q 无关；Wo 只作用在 attention 输出上，不会修改 q。
```

---

## 2. 从投影开始：改动只发生在 Wk / Wv
输入 `x: (B, S, D)`，三个线性投影：

| 投影 | MHA 形状 | GQA 形状 | Llama-2-70B（GQA） |
|---|---|---|---|
| Wq | (Hq·dh, D) | (Hq·dh, D)  ← 不变 | 8192 × 8192 |
| Wk | (Hq·dh, D) | **(Hkv·dh, D)** ← 变小 | **1024** × 8192 |
| Wv | (Hq·dh, D) | **(Hkv·dh, D)** ← 变小 | **1024** × 8192 |
| Wo | (D, Hq·dh) | (D, Hq·dh)  ← 不变 | 8192 × 8192 |

- `x @ Wk.T` 的输出只有 `Hkv·dh = 1024` 维，切成 8 个头，每头 128 维
- 顺带省了参数：Wk、Wv 各从 64M 降到 8M（每层），但这只是副产品，**主要收益在 KV cache**（第 6 节）

---

## 3. 计算流程（逐步看形状）
```
x                         (B, S, D)
q = x @ Wq.T  → 切头      (B, Hq,  S, dh)    64 个头
k = x @ Wk.T  → 切头      (B, Hkv, S, dh)     8 个头
v = x @ Wv.T  → 切头      (B, Hkv, S, dh)     8 个头

—— 匹配：每个 Q 头找到它所在组的那个 KV 头（第 4 节）——

scores = q_i @ k_{i//g}ᵀ / √dh   (B, Hq, S, S)    每个 Q 头仍各算一张注意力图
attn   = softmax(scores)          (B, Hq, S, S)
out_i  = attn_i @ v_{i//g}        (B, Hq, S, dh)
concat → (B, S, Hq·dh) → @ Wo.T → (B, S, D)
```
关键：**scores 和 attn 仍然是 Hq 张**，不是 Hkv 张。KV 少了，但“提问”的次数没少。

```quiz
单选：Llama-2-70B 的一层 attention 里 Hq=64、Hkv=8。对一条长度为 S 的序列，这一层会算出多少张 S×S 的注意力权重图？
- [ ] 8 张，因为只有 8 个 KV 头
- [x] 64 张，每个 Q 头各算一张
- [ ] 1 张，同组 Q 头共享 K 后分数相同，可以合并
- [ ] 512 张，64 × 8
> 正确：每个 Q 头都要用自己的 q 去和 K 点积，Hq 个 Q 头就有 Hq 张注意力图。GQA 减少的是被查的 KV 份数，不是查询次数。
> 错项：同组的 Q 头虽然共享 K/V，但 q 不同，分数和注意力分布也不同（实测里 head0 和 head1 的权重完全不同），不能合并；每个 Q 头只查自己组的那一个 KV 头，不是 64 × 8 两两组合。
```

---

## 4. 怎么匹配：Q 头 i 用 KV 头 `i // g`
Hq=8, Hkv=2, g=4 的例子：

| Q 头 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 用哪个 KV 头 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

- **相邻**的 g 个 Q 头为一组（不是 0,2,4,6 交错）
- 这个对应关系是**训练时就固定好的约定**，不是学出来的；Wq 的第 i 组输出行在训练中自然学会了和对应的 KV 头配合
- 从 MHA checkpoint 转成 GQA 时（GQA 论文的 uptraining），把同组 H/G 个 KV 头的投影权重**取平均**（mean-pooling）作为新 KV 头，再用原预训练约 5% 的算力继续训练。论文比较过只保留一个头、随机初始化，取平均效果最好

### 三种实现写法

**写法 A：复制 KV（好理解，但会多占内存）**
```python
k = k.repeat_interleave(g, dim=1)   # (B, Hkv, S, dh) → (B, Hq, S, dh)
v = v.repeat_interleave(g, dim=1)   # 等价于 einops: 'b h s d -> b (h g) s d'
out = ((q @ k.transpose(-1, -2)) / dh**0.5).softmax(-1) @ v
```
`repeat_interleave` 得到 [k0,k0,k0,k0,k1,k1,k1,k1]，正好对应上面的表。

**写法 B：把 Q 分组，广播 KV（不复制，真实 kernel 的思路）**
```python
qg = q.view(B, Hkv, g, S, dh)       # 把 Q 头拆成 (组, 组内序号)
kg = k.unsqueeze(2)                 # (B, Hkv, 1, S, dh)，组内广播
vg = v.unsqueeze(2)
out = ((qg @ kg.transpose(-1, -2)) / dh**0.5).softmax(-1) @ vg
out = out.view(B, Hq, S, dh)
```
**写法 C：PyTorch 内置**
```python
F.scaled_dot_product_attention(q, k, v, enable_gqa=True)  # k/v 直接传 Hkv 个头
```
FlashAttention、vLLM 等也一样：kernel 里按 `i // g` 直接索引同一份 KV，从不物化复制品（细节见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention]] 第 7 节）。

### 为什么有的代码还要复制 KV
典型是 HuggingFace Llama 的 `repeat_kv`：
```python
def repeat_kv(x, n_rep):          # x: (B, Hkv, S, d)
    x = x[:, :, None].expand(B, Hkv, n_rep, S, d)   # 不复制，stride=0
    return x.reshape(B, Hkv * n_rep, S, d)           # 这里真的复制了
```
实测：
```
expand 共享内存: True   stride (256, 128, 0, 16, 1)   ← g 那一维 stride=0
reshape 后共享内存: False                              ← 发生了复制
dK == 组内梯度求和: True                               ← autograd 自动组内求和
```
- expand 后不连续，没法 view 合并头维，所以 reshape 只能复制
- **为什么这么写**：① 复制后就是普通 MHA，任何 attention 实现都能用（老版 SDPA 没有 `enable_gqa`）；② 反向不用自己写，autograd 自动组内求和（和 FA2 手写的“展开再求和”是一回事）；③ 不影响 KV cache —— cache 存的是复制**前**的 `(B, Hkv, S, d)`
- **代价**：每层临时多出 (g−1) 份 K/V 的显存和带宽；训练时还会被存下来给反向；解码本来就卡带宽，复制等于把 GQA 省下的带宽又花回去

```quiz
多选：关于 HuggingFace Llama 的 `repeat_kv`，下面哪些说法正确？
- [x] `expand` 那一步不复制数据，新增的 g 维 stride 为 0
- [x] 后面的 `reshape` 因为张量不连续、无法 view 合并头维，会真实复制出 g 份
- [ ] KV cache 存的是复制后的 Hq 个头，所以 HF 实现里 GQA 不省 KV cache
- [ ] 复制之后必须手写反向，把 g 个头的梯度加回同一个 KV 头
- [x] 解码时每层临时多搬 (g-1) 份 K/V，会把 GQA 省下的部分带宽又花回去
> 正确：expand 只改 stride，reshape 才复制；复制出来的临时 K/V 要被读写，在本来就卡带宽的解码阶段是额外开销。
> 错项：cache 存的是复制前的 `(B, Hkv, S, d)`，KV cache 显存仍然省；反向不用手写，autograd 会自动把复制出来的各份梯度组内求和。
```

---

## 5. 实测验证（Hq=4, Hkv=2, dh=4, D=16）
```
Wq (16, 16)   Wk (8, 16)   Wv (8, 16)          ← Wk/Wv 只有 Wq 的一半
q (1, 4, S, 4)   k (1, 2, S, 4)   v (1, 2, S, 4)
复制后 k: head0==head1: True   head1==head2: False   ← 0,1 一组；2,3 一组
写法A(复制) vs 写法B(广播) 结果一致: True
写法A vs SDPA(enable_gqa=True) 一致: True
同一个 token 在 head0 的注意力权重: [0.10, 0.00, 0.90, 0.00]
同一个 token 在 head1 的注意力权重: [0.07, 0.01, 0.00, 0.92]
```
→ **head0 和 head1 的 KV 完全相同，但 Q 不同，所以注意力分布完全不同。**
（具体数值随随机种子变化，结论不变。）

---

## 6. 省了哪些 KV cache

### 6.1 推理时缓存的是什么
自回归解码每步只输入 1 个新 token：
```
新 token → q_new (Hq 个头), k_new, v_new (Hkv 个头)
k_new, v_new  append 到 cache        ← cache 里只存 Hkv 个头
q_new 和 cache 里全部 K/V 做 attention，q 用完即丢（不缓存）
```
所以 **cache 的大小只取决于 Hkv**：
```
KV cache 字节数 = 2(K和V) × L × Hkv × dh × S × B × 每元素字节数
```
- 节省倍数 = MHA / GQA = **Hq / Hkv**，其余因子都相同，直接约掉
- `2` 是 K 和 V 各一份，不是 fp16 的 2 字节，两个 2 都要乘
- 和 Q 头数、模型隐藏维度 D 无关：只看层数、KV 头数、head dim

### 6.2 算一笔账（Llama-2-70B 结构，fp16，L=80, dh=128）
|         | KV 头数 | 每 token（全部层） | 4K 上下文 / 每条序列 |
| ------- | ----- | ------------ | ------------- |
| MHA     | 64    | 2560 KB      | 10.00 GB      |
| **GQA** | **8** | **320 KB**   | **1.25 GB**   |
| MQA     | 1     | 40 KB        | 0.16 GB       |


表中 KB、GB 按 1024 进位。逐项代入（GQA，每 token 全部层）：
$$
2\times 80\times 8\times 128\times 2\ \text{B}=327{,}680\ \text{B}=320\ \text{KB}
$$
乘 S = 4096 得 1.25 GB；MHA 把 8 换成 64，结果乘 8。

→ GQA 的 KV cache 是 MHA 的 **Hkv/Hq = 1/8**。省下的就是那 56 个 KV 头的 K 和 V。

放到显卡上看：batch = 8、每条 4K，GQA 的 cache 是 10 GB；MHA 要 80 GB，相当于整张 80 GB 的 H100，还没算 70B 模型 fp16 权重本身的约 140 GB。GQA 是 70B 模型能以较大 batch 服务长上下文的前提之一。

```quiz
单选：Llama-2-70B（L=80、Hq=64、Hkv=8、dh=128，fp16）同时服务 8 条 4096 token 的序列。GQA 和假想的 MHA 版本，KV cache 各需要多少？
- [ ] GQA 1.25 GB，MHA 10 GB
- [x] GQA 10 GB，MHA 80 GB
- [ ] GQA 10 GB，MHA 10 GB，因为 Q 头数一样
- [ ] GQA 80 GB，MHA 640 GB
> 正确：每条序列 GQA 1.25 GB，乘 batch 8 得 10 GB；MHA 是它的 `Hq / Hkv = 8` 倍，80 GB。
> 错项：第一项忘了乘 batch；KV cache 只和 KV 头数有关，与 Q 头数无关；最后一项把每条序列的大小又多乘了 8。
```

```quiz
单选：某模型 L=32 层、Hq=32、Hkv=8、dh=128，KV cache 用 fp16。每个 token 在全部层上占多少 KV cache？
- [ ] 64 KB
- [x] 128 KB
- [ ] 256 KB
- [ ] 512 KB
> 正确：`2 × L × Hkv × dh × 2 字节 = 2 × 32 × 8 × 128 × 2 = 131072` 字节，即 128 KB。
> 错项：64 KB 漏掉了 K 和 V 两份的系数 2；512 KB 是错把 Hq=32 当成 KV 头数（相当于 MHA 的大小）；256 KB 是把 fp16 误当成每元素 4 字节（那是 fp32）。
```

### 6.3 省了什么、没省什么
|                          | 是否减少      | 原因                 |
| ------------------------ | --------- | ------------------ |
| KV cache 显存              | ✅ ×Hkv/Hq | 只存 Hkv 个头          |
| 解码时读 KV cache 的显存带宽      | ✅ ×Hkv/Hq | 解码的主要瓶颈，所以**解码变快** |
| Wk / Wv 参数和投影计算          | ✅ ×Hkv/Hq | 投影矩阵变小             |
| Q 的计算 / Wq / Wo          | ❌         | Q 头数不变             |
| attention 打分和加权求和的 FLOPs | ❌         | 仍要算 Hq 张 S×S 注意力图  |

为什么省带宽就能变快：解码每步每个头只有 1 个 q，计算量很小，但要把整个 KV cache 从显存搬进来 —— 是**带宽受限**的。KV 小 8 倍，搬运量就小 8 倍；省下的显存还能放更大的 batch 或更长的上下文。

### 6.4 代价与坑
- KV 的“表达角度”变少（8 套而不是 64 套）。GQA 论文中效果接近 MHA，明显好于 MQA；G 是质量和速度之间的旋钮
- **张量并行**：按头切分时每张卡至少要分到一个 KV 头。TP 数大于 Hkv 时（如 Hkv=8 跑在 16 卡上），推理框架只能在多张卡上复制同一个 KV 头，这部分 cache 节省就打了折扣
- **训练时省得少**：训练不用 KV cache，主要省的是 Wk/Wv 参数和激活；GQA 的收益集中在推理

```quiz
多选：把 MHA（Hq=Hkv=64）换成 GQA（Hq=64, Hkv=8）后，下面哪些量会减少？
- [x] KV cache 占用的显存
- [x] 解码时每步从显存读取 KV cache 的数据量
- [x] Wk、Wv 的参数量
- [ ] attention 打分和加权求和的 FLOPs
- [ ] Wq、Wo 的参数量
> 正确：cache 和 Wk/Wv 都只剩 Hkv 个头，缩小到 1/8；解码是带宽受限的，搬运量变小所以解码变快。
> 错项：Q 头数不变，仍要算 64 张 S×S 注意力图，打分 FLOPs 不变；Wq、Wo 的形状和 Q 头数相关，也不变。
```

---

## 7. MHA / GQA / MQA 对比
|         | Q 头数 | K/V 头数                             | KV cache |
| ------- | ---- | ---------------------------------- | -------- |
| MHA     | H    | H（每个 Q 头有自己的 KV）                   | 1        |
| **GQA** | H    | G（1 < G < H，每 H/G 个 Q 头一组，组内共享 KV） | G/H      |
| MQA     | H    | 1（所有 Q 头共享一套 KV）                   | 1/H      |

MHA 和 MQA 都是 GQA 的特例：G = H 就是 MHA，G = 1 就是 MQA。

---

## 相关
- [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]（`transpose` 只换两个维，`permute` 重新排所有维，两者都只改 stride；写法 B 里 q 经过 transpose 已经不 contiguous，但 `q.view(B, Hkv, g, S, dh)` 仍然能用：只是把 Hq 这一个维拆成两个维，stride 拆成 (g·dh, dh) 就行，不需要搬数据）
- [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention]]（FA 前向用 `bidh / g` 找 KV 头、反向“展开再求和”、解码时把 Q 头当成 Q 位置）
