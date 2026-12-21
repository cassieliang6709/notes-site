---
title: 怎么让注意力更省显存、模型更大却不算更贵？
aliases: [注意力变体与 MoE]
description: 从 MHA、GQA、MLA 与长上下文变体，到稀疏 MoE 路由与负载均衡
tags: [大语言模型, GQA, MLA, 线性注意力, 稀疏注意力, MoE, DeepSeek]
source: Stanford CS336 Lecture 3 与 Lecture 4, Ainslie et al. 2023 (GQA), DeepSeek-V2 / V3 技术报告, Fedus et al. 2022 (Switch Transformer), Katharopoulos et al. 2020
updated: 2026-12-21
---

TL;DR：让多个查询头共用历史记忆或先压缩再存，就能大幅缩小注意力缓存；把前馈网络拆成多个专家、每个词只唤醒其中几个，就能把模型做大却不增加每个词的计算量。

1. 模型逐字生成回答时，每写一个新词都要回头读一遍前面所有词算好的键向量和值向量，这组存进显存的历史数据叫 KV 缓存。上下文一长，缓存动辄占掉上百 GB 显存，芯片大部分时间都在等显存搬运。
2. 压小缓存有两条路：让多个查询头共用同一份历史记忆（叫分组查询注意力，GQA），或者把每个词的键和值先压成一个低维向量再存下来（叫多头潜注意力，MLA），DeepSeek-V3 用后一种办法把缓存缩到标准多头的五十七分之一。
3. 对话拉长到几十万词后，每个词还看全部前文就会让计算量按长度平方暴涨，工程上改用滑动窗口、压缩成固定状态的线性注意力，或先用轻量索引挑出关键前文的稀疏注意力，常和标准注意力混排使用。
4. 想让模型记住更多知识又不想让算力成倍飙升，可以把每层前馈网络拆成很多份子网络，由一个小路由器给每个词只挑几个来算，这叫混合专家架构（MoE）。训练时还要调节各专家的分配比例，防止少数专家包揽全部词、其余专家一直闲置。

> 前置：[[02 · Transformer 架构|Transformer 架构]]、[[04 · 资源核算与 Scaling Laws|资源核算与 Scaling Laws]]

## 注意力缓存的显存墙

2017 年 Transformer 刚发表时，模型只有几亿参数，单条文本只有几百个词。标准多头注意力（MHA）让每个头各存一份历史记忆，显存轻松装得下，工程师也没觉得这是负担。

几年后模型涨到几百亿参数、对话拉长到几万个词，逐字生成撞上了硬墙。生成时，前面词算过的键（K）和值（V）永远不会再变，推理引擎把它们存进显存复用，这就是 KV 缓存（分页与调度管理见 [[11 · 推理系统|推理系统]]）。每吐一个新词，GPU 都要把前面全部历史 K 和 V 完整搬出来读一遍。

每个词在显存里占多少字节，由五项直接相乘决定：

$$\text{每 token 字节数} = 2\ (\text{K 和 V}) \times n_\text{layer} \times n_\text{kv\_head} \times d_\text{head} \times \text{每元素字节数}$$

拿 LLaMA 2 70B 的形状（80 层、64 个查询头、`d_head = 128`、BF16 存 2 字节）算三档 KV 头数的账：

```python
def kv_bytes(layers, kv_heads, hd, bytes_per=2):
    return 2 * layers * kv_heads * hd * bytes_per          # K 和 V 各一份
cfgs = {
    "MHA, 64 kv heads": (80, 64, 128),
    "GQA, 8 kv heads":  (80, 8, 128),
    "MQA, 1 kv head":   (80, 1, 128),
}
for name, (L, kv, hd) in cfgs.items():
    b = kv_bytes(L, kv, hd)
    print(f"{name:17s} {b/1024:8.0f} KiB/token   32K ctx x 16 seqs = {b*32768*16/2**30:6.1f} GiB")
```

```text
MHA, 64 kv heads      2560 KiB/token   32K ctx x 16 seqs = 1280.0 GiB
GQA, 8 kv heads        320 KiB/token   32K ctx x 16 seqs =  160.0 GiB
MQA, 1 kv head          40 KiB/token   32K ctx x 16 seqs =   20.0 GiB
```

标准多头注意力下，每个词占 2.5 MiB，16 条 32K 序列光缓存就要 1.28 TB，相当于 16 张 80 GB 显卡，而 70B 模型权重本身才 140 GB。

缓存太大还会直接拖慢吐字速度。逐词生成（decode）阶段每步只进 1 个新词，每个头读入长度为 T 的 K 和 V（`2·T·d_head` 个数），只做 `2·2·T·d_head` 次浮点运算（`q·K` 和 `权重·V`）。MHA 下每个查询头独享一份 K 和 V，每搬 1 字节 BF16 数据大约只做 1 次浮点运算。

H100 的 BF16 算力约 989 TFLOP/s、显存带宽约 3.35 TB/s，吃满算力需要每字节约 300 次浮点运算（详见 [[05 · GPU 与 Kernel|GPU 与 Kernel]]）。逐词生成时的注意力离这个门槛差了两个数量级，GPU 绝大部分时间都在等显存；训练和预填充阶段一次处理整段序列，同一份 K 和 V 读进来能供 T 个查询复用，不会掉进这个坑。

## MQA、GQA 与 MLA

沿着「减少每个词写入显存的字节数」这个目标，工业界先后走出了头维度共享和特征维度低秩压缩两条路线。

![MHA、MQA、GQA 与 DeepSeek MLA 的 KV 缓存结构四栏对照图](../assets/moe-mha-gqa-mla.svg)

### MQA 与 GQA：头维度共享

2019 年 Noam Shazeer 提出 **MQA（Multi-Query Attention）**：既然 K 和 V 读得多、用得少，干脆让所有查询头共用同一份 K 和 V。缓存立刻按头数成倍缩小，代价是部分任务质量可见下降、训练也更容易抖动。

2023 年 Google 团队提出 **GQA（Grouped-Query Attention）**作为折中：把查询头分成 G 组，每组共享一份 K 和 V。用代码看清三者的统一结构，差别只在 `n_kv_head` 取多少：

```python
import torch
def attention(x, Wq, Wk, Wv, n_head, n_kv_head):
    B, T, C = x.shape; hd = C // n_head
    q = (x @ Wq).view(B, T, n_head, hd).transpose(1, 2)
    k = (x @ Wk).view(B, T, n_kv_head, hd).transpose(1, 2)   # K/V 只有 n_kv_head 个头
    v = (x @ Wv).view(B, T, n_kv_head, hd).transpose(1, 2)
    g = n_head // n_kv_head
    # 每组 g 个 query 头共用同一份 K/V：沿头维复制，不需要新参数
    k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
    s = q @ k.transpose(-2, -1) / hd**0.5
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    return (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, C)
torch.manual_seed(0)
C, H = 64, 8
x = torch.randn(2, 10, C)
Wq = torch.randn(C, C) / C**0.5
for kv in (8, 2, 1):
    Wk = torch.randn(C, C // H * kv) / C**0.5; Wv = torch.randn(C, C // H * kv) / C**0.5
    y = attention(x, Wq, Wk, Wv, H, kv)
    print(f"n_kv_head={kv}: out {tuple(y.shape)}, K/V params {Wk.numel() + Wv.numel()}")
```

```text
n_kv_head=8: out (2, 10, 64), K/V params 8192
n_kv_head=2: out (2, 10, 64), K/V params 2048
n_kv_head=1: out (2, 10, 64), K/V params 1024
```

`n_kv_head = n_head` 就是 MHA，`n_kv_head = 1` 就是 MQA，GQA 连起了中间的连续谱。代码里用 `repeat_interleave` 演示逻辑；真实推理核函数不复制显存，直接让同组 g 个查询头读同一块 K 和 V，每搬 1 字节就能做 g 倍运算，算术强度跟着放大 g 倍。

GQA 用 8 个 KV 头就能保住接近 MHA 的质量，缓存只剩八分之一，所以 LLaMA 2 70B、LLaMA 3 全系、Mistral 和 Qwen 都选了它。GQA 论文还验证了省钱的迁移做法：把已训好 MHA 模型每组的 K 和 V 权重取平均合为一个头，再用原预训练算力的约 5% 续训，就能平滑转成 GQA。

```quiz
单选：一个模型从 MHA（32 个 KV 头）改成 GQA（8 个 KV 头），其他不变。下列哪个说法正确？
- [ ] 训练时每个 token 的 FLOPs 减少为原来的 1/4
- [x] KV cache 变为原来的 1/4，decode 时注意力的算术强度变为原来的 4 倍
- [ ] query 头的数量也必须降到 8
- [ ] 模型的上下文长度上限扩大为原来的 4 倍
> 缓存大小正比于 KV 头数，32 到 8 缩小 4 倍；每读一份 K/V 给 4 个 query 头复用，同样字节数做 4 倍的运算。
> 注意力打分和加权求和仍然对 32 个 query 头各做一遍，只有 K/V 投影这一小部分参数变少，总 FLOPs 基本不变。query 头数不受影响。上下文长度由位置编码和训练数据决定，缓存变小只是让同样显存能放更长的序列或更多请求。
```

### MLA：把所有头的 K/V 压成一个低维潜向量

2024 年 DeepSeek-V2 换了压缩维度：GQA 砍的是 KV 头数，**MLA（Multi-head Latent Attention）**把每个词全部头的 K 和 V 联合投影成一个窄向量 $c_t$，显存里只存它。

$$c_t = W_{DKV}\, x_t \in \mathbb{R}^{d_c},\qquad k_t^{(h)} = W_{UK}^{(h)} c_t,\quad v_t^{(h)} = W_{UV}^{(h)} c_t$$

在 DeepSeek-V2 和 V3 里，$d_c = 512$，而 128 个头的完整 K 和 V 加起来有 `2 × 128 × 128 = 32768` 维。表面看每次读取都要先乘 $W_{UK}$ 升维，多了一步计算；转折在于矩阵乘法可以预先合并：

1. 打分吸收：$q^{(h)\top} k^{(h)} = q^{(h)\top} W_{UK}^{(h)} c_t = (W_{UK}^{(h)\top} q^{(h)})^\top c_t$，把 $W_{UK}$ 并进查询向量一侧，直接拿变换后的查询和潜向量 $c_t$ 点积。
2. 输出吸收：同理把 $W_{UV}$ 并进输出投影矩阵 $W_O$，推理时全程不需要把各头的完整 K 和 V 展开到显存里。
3. 解耦 RoPE：旋转位置编码（RoPE）依赖具体位置，夹在 $q$ 和 $W_{UK} c_t$ 之间会挡住矩阵合并。DeepSeek 额外给每个词算一个 64 维、全头共享的键向量专门承载 RoPE，与不带位置编码的主体拼起来打分。

→ 每层每个词只缓存 `512 + 64 = 576` 个数，按 DeepSeek-V3 形状（61 层、128 头、`d_head = 128`）和 MHA 对比：

```python
L = 61
mha = 2 * L * 128 * 128 * 2          # 如果用标准 MHA，bf16
mla = L * (512 + 64) * 2             # MLA：latent + 共享的 RoPE key
print(f"V3 if MHA: {mha/1024:.0f} KiB/token,  MLA: {mla/1024:.1f} KiB/token,  ratio {mha/mla:.1f}x")
```

```text
V3 if MHA: 3904 KiB/token,  MLA: 68.6 KiB/token,  ratio 56.9x
```

缓存直接压到标准多头的 1/57，比 LLaMA 2 70B 的 GQA-8（320 KiB）还要小四倍多，DeepSeek-V2 报告显示它的质量不低于 MHA。代价在工程复杂度：训练时按展开路径算，推理时走吸收路径，RoPE 通道还要单独拼接，推理引擎必须专门编写核函数。

```quiz
单选：DeepSeek 的 MLA 为什么要额外拆分出一个 64 维共享键向量专门做 RoPE，而不直接把 RoPE 加在潜向量展开后的 K 上？
- [ ] 因为潜向量只有 512 维，维度太低放不下位置信息
- [x] 因为 RoPE 的旋转矩阵依赖 token 位置，夹在 Q 和升维矩阵之间会阻止矩阵吸收，拆分后主体部分仍可吸收进 Q 侧
- [ ] 因为 RoPE 只能作用在 64 维向量上，无法支持 128 维
- [ ] 为了把缓存再多砍掉一半
> 矩阵吸收依赖结合律把 Q 侧投影与 K 侧升维矩阵合并成一个静态矩阵；如果在中间插入随位置变化的旋转矩阵，合并就失效了。
> 解耦后，不带位置的主体走矩阵吸收只存 512 维潜向量，64 维共享键单独做 RoPE 并入缓存，总共只存 576 维。
```

## 长上下文注意力变体

GQA 和 MLA 把每个词的缓存压得很小，但只要每个新词依然和前面全部词两两打分，计算量还是 $O(T^2)$、缓存还是 $O(T)$。文本拉到几十万词时，工程师沿三条思路打破「全序列两两配对」。

### 滑动窗口与交错全局

滑动窗口让每个词只看最近 W 个词（如 Mistral 7B 取 4096），缓存上限锁死在 W，计算降到 $O(TW)$。第 $\ell$ 层能看到第 $\ell - 1$ 层的窗口，L 层叠起来理论感受野达到 $L \times W$，但跨层间接传话会丢细节。

工程上更常见的是局部与全局交错排布，例如 Gemma 3 用 5 层滑动窗口（1024）配 1 层全局注意力。局部层省掉大部分显存，全局层负责精确的远距离检索。

### 线性注意力与门控混合

2020 年 Katharopoulos 等人把矛头对准了 Softmax：如果把 $\exp(q \cdot k)$ 换成特征映射内积 $\phi(q) \cdot \phi(k)$，注意力就变成纯矩阵乘，可以换括号顺序先算 $K^\top V$。

```python
import torch, time
torch.manual_seed(0)
T, d = 4096, 64
phi = lambda x: torch.nn.functional.elu(x) + 1      # 保证"相似度"非负，代替 exp
Q, K, V = phi(torch.randn(T, d)), phi(torch.randn(T, d)), torch.randn(T, d)
t = time.time(); a = (Q @ K.T) @ V; t1 = time.time() - t   # 先算 T×T
t = time.time(); b = Q @ (K.T @ V); t2 = time.time() - t   # 先算 d×d
print(f"max rel diff {((a-b).abs().max()/a.abs().max()):.1e}", f"(QK^T)V {t1*1e3:.1f} ms   Q(K^T V) {t2*1e3:.1f} ms")
print(f"FLOPs: {2*2*T*T*d/1e9:.2f} G vs {2*2*T*d*d/1e9:.3f} G, ratio T/d = {T//d}")
# 因果版本 = 一个 RNN：状态 S 是 d×d，每来一个 token 加一个外积
S = torch.zeros(d, d); out = []
for t in range(T):
    S = S + K[t:t+1].T @ V[t:t+1]
    out.append(Q[t] @ S)
causal = (Q @ K.T).tril() @ V
print(torch.allclose(torch.stack(out), causal, rtol=1e-3, atol=1e-2))
```

```text
max rel diff 3.2e-06 (QK^T)V 25.1 ms   Q(K^T V) 0.5 ms
FLOPs: 4.29 G vs 0.067 G, ratio T/d = 64
True
```

归一化分母也能用同样方式递推。换括号后计算量从 $O(T^2 d)$ 跌到 $O(T d^2)$，因果形式更是直接变成一个状态固定为 $d \times d$ 矩阵的 RNN，生成时每步只往矩阵加一个外积，缓存不再随上下文增长。

瓶颈很快换到记忆容量：标准 Softmax 注意力保留了每个历史词的原件，能精确大海捞针；线性注意力把全部历史塞进固定大小的矩阵里不断累加，旧信息擦不掉、越写越糊。沿着这个痛点，后续架构接连补了三刀：

1. 衰减门控（Mamba-2）：每步给状态矩阵乘一个随当前输入变化的衰减系数，主动遗忘过期信息。
2. Delta 覆写（DeltaNet）：先减去状态对当前键的旧预测，再写入新值，实现有针对性的局部覆盖。
3. 混合排布（Gated DeltaNet 与 Qwen3-Next）：把衰减和 Delta 覆写合在一起，并和标准注意力混排——例如 Qwen3-Next 用 3 层 Gated DeltaNet 配 1 层标准注意力，兼顾长文本成本和精确检索。

### 稀疏注意力

另一条路保留 Softmax 精度，只删掉无关的历史词。DeepSeek-V3.2 的 DSA（DeepSeek Sparse Attention）先用头数少、维度低、运行在 FP8 上的轻量索引器给全部历史词打分，每个查询只挑得分最高的 2048 个词送进真正的 MLA 计算。

主注意力因此从 $O(T^2)$ 降到 $O(Tk)$。索引器本身仍要扫全序列，但单步计算极轻，总开销远低于稠密全注意力。

```quiz
多选：关于线性注意力，哪些说法正确？
- [x] 去掉 softmax 后可以先算 `K^T V`，计算量从与 `T^2` 成正比变为与 `T` 成正比
- [x] 因果线性注意力可以写成状态大小固定的 RNN，decode 时缓存不随上下文增长
- [ ] 它与 softmax 注意力在数学上等价，只是计算顺序不同
- [ ] 它的状态能精确存储并取回任意一个历史 token
> 结合律让 `(QK^T)V = Q(K^T V)`，后者中间结果是 `d×d`，正文实测 FLOPs 相差 `T/d = 64` 倍。因果版本每步只加一个外积到状态 S 上，就是一个 RNN。
> softmax 不能拆成两个独立特征映射的内积，所以换成 `φ(q)·φ(k)` 已经是另一个模型，不等价。固定大小的状态只能有损地压缩历史，这正是线性注意力检索能力弱、需要门控和混合架构的原因。
```

## 稀疏 MoE 架构与路由

注意力之外，前馈网络（FFN）面对另一笔算力账（见 [[04 · 资源核算与 Scaling Laws|资源核算与 Scaling Laws]]）。稠密模型越做越大、损失越低，但每个词的训练计算固定是 $6N$，参数翻倍，算力就必须翻倍。

混合专家架构（Mixture of Experts，MoE）把参数容量和单步计算拆开：将每层的 1 个 FFN 换成 E 个并列的 FFN（专家），前面放一个轻量的线性路由器（router），给每个词打分并只挑最高的 k 个专家计算。参数放大到 E 份，每个词的计算只花 k 份。

```python
import torch, torch.nn as nn, torch.nn.functional as F
class MoE(nn.Module):
    def __init__(self, d, d_ff, n_exp, k):
        super().__init__()
        self.k = k
        self.router = nn.Linear(d, n_exp, bias=False)
        self.w1 = nn.Parameter(torch.randn(n_exp, d, d_ff) / d**0.5)
        self.w2 = nn.Parameter(torch.randn(n_exp, d_ff, d) / d_ff**0.5)
    def forward(self, x):                       # x: (N, d)，batch 和序列已展平
        probs = self.router(x).softmax(-1)      # (N, E)
        w, idx = probs.topk(self.k, dim=-1)     # 每个 token 选 k 个专家
        w = w / w.sum(-1, keepdim=True)         # 只在选中的专家之间重新归一化
        out = torch.zeros_like(x)
        for e in range(self.w1.shape[0]):
            tok, slot = (idx == e).nonzero(as_tuple=True)   # 哪些 token 选了专家 e
            if len(tok) == 0: continue
            h = F.silu(x[tok] @ self.w1[e]) @ self.w2[e]
            out.index_add_(0, tok, h * w[tok, slot, None])
        return out, probs, idx
torch.manual_seed(0)
d, d_ff, E, k = 64, 128, 8, 2
moe = MoE(d, d_ff, E, k)
x = torch.randn(1024, d)
y, probs, idx = moe(x)
total = sum(p.numel() for p in moe.parameters())
active = d * E + k * 2 * d * d_ff
print(f"total params {total:,}, active per token {active:,}")
print("tokens per expert:", torch.bincount(idx.flatten(), minlength=E).tolist())
```

```text
total params 131,584, active per token 33,280
tokens per expert: [222, 264, 277, 232, 228, 285, 264, 276]
```

8 选 2 的结构把总参数扩到单个 FFN 的 8 倍，每个词只激活约四分之一。工程实现的关键是按专家分组：先把选中专家 e 的词凑成一块做一次大矩阵乘，算完再按路由权重加回各自原来的位置。

`topk` 取下标是离散操作，本身不可导，梯度靠的是输出乘上的路由权重 `w`。被选中专家的输出乘以归一化概率 `w` 再求和，损失对输出的梯度会经 `w` 反传回路由器，教它给帮上忙的专家打更高分；未选中的专家这一步收不到梯度。

现代 MoE 演进主要围绕三个旋钮展开：

1. 激活数 k：2021 年 Switch Transformer 走极简的 top-1；Mixtral 8x7B 改成 8 选 2（总参数 46.7B，每词激活约 12.9B），兼顾组合灵活度和稳定性。
2. 专家粒度：DeepSeekMoE 把大专家切细、数量翻倍同时调高 k，组合数暴涨，每个小专家更容易学出专精领域。
3. 共享专家：固定留出一两个所有词必经的常驻专家专门承载通用语法与常识，避免不同路由专家重复学同一套基础知识。

→ 从大而粗的 8 选 2 走向「细粒度路由专家 + 常驻共享专家」，是近年开源旗舰 MoE 的共同演进方向。

```quiz
单选：上面的 MoE 实现中，router 是如何获得梯度的？
- [ ] 通过 `topk` 的索引，PyTorch 对离散选择自动做了可导近似
- [x] 通过把专家输出乘以路由权重 `w`，loss 对 `w` 的梯度传回 router
- [ ] router 不需要梯度，它是随机初始化后固定不变的
- [ ] 通过 load balancing loss，router 只从这个辅助损失获得梯度
> `topk` 返回的索引是整数，不可导；但选中专家的输出乘以 softmax 得来的概率 `w`，`w` 是 router 输出的可导函数，梯度沿这条路传回去。
> router 必须训练，否则就是随机分配。平衡损失只是额外的一项，主要的学习信号来自主任务的 loss 经过 `w` 的梯度。
```

## 路由坍缩与负载均衡

MoE 上机训练很快就会遇到路由坍缩。训练初期哪个专家碰巧多收到几个词，参数更新就比别人快、效果更好，路由器接着就会把更多词派给它；滚几轮雪球后，少数热门专家包揽全局，其余专家长期空转、参数白白闲置。

在多卡专家并行（见 [[07 · 并行训练|并行训练]]）下，负载失衡还会直接拖垮系统：热门专家所在的显卡排长队，冷门显卡空等同步，超出单专家容量缓冲区的词甚至会被直接丢弃。

![稀疏 MoE 门控路由（Top-k 激活专家）与负载均衡示意图](../assets/moe-routing-balance.svg)

解决坍缩先后出现了两代主流方案。第一代是 Switch Transformer 的**辅助平衡损失**：记 $f_i$ 为当前批里实际分到专家 $i$ 的词占比，$P_i$ 为所有词给专家 $i$ 的平均路由概率，向总损失里加一项惩罚：

$$\mathcal{L}_\text{bal} = \alpha \cdot E \sum_{i=1}^{E} f_i\, P_i$$

$f_i$ 来自离散选取，不可导，梯度只走 $P_i$ 且大小正比于 $f_i$：分得越多的专家，概率被压得越狠。分配完全均匀时这一项等于 $\alpha$，越偏斜数值越大：

```python
import torch
def switch_loss(f, P):            # f：实际分到的 token 比例；P：路由概率的平均
    return len(f) * (f * P).sum()
print(f"{switch_loss(torch.tensor([.7,.1,.1,.1]), torch.tensor([.6,.2,.1,.1])):.2f}",
      f"{switch_loss(torch.full((4,), .25), torch.full((4,), .25)):.2f}")
```

```text
1.84 1.00
```

辅助损失的硬伤在于它和主任务的语言建模损失在抢梯度：系数 $\alpha$ 小了压不住坍缩，调大了又会把路由硬掰均匀、拉低模型质量。

DeepSeek-V3 换了第二代办法——**无辅助损失负载均衡**：给每个专家挂一个可调偏置 $b_i$，只在挑 top-k 时加到路由分数上，不进输出加权。每走完一步，直接看各专家实际分到的词数，过载的把 $b_i$ 往下扣一点，闲置的往上加一点：

```python
import torch
torch.manual_seed(0)
N, E, k, gamma = 4096, 16, 2, 0.01
skew = torch.linspace(1.5, 0, E)                 # 模拟一个偏心的 router：前几个专家天生得分高
bias = torch.zeros(E)
for step in range(301):
    scores = torch.sigmoid(torch.randn(N, E) + skew)
    idx = (scores + bias).topk(k, -1).indices    # bias 只影响"选谁"，不进入输出的加权
    load = torch.bincount(idx.flatten(), minlength=E).float()
    if step in (0, 100, 300):
        print(f"step {step:3d}  max/mean load {load.max()/load.mean():.2f}  min/mean {load.min()/load.mean():.2f}")
    bias += gamma * torch.sign(load.mean() - load)   # 过载的专家降 bias，闲置的升 bias
```

```text
step   0  max/mean load 2.40  min/mean 0.16
step 100  max/mean load 1.21  min/mean 0.82
step 300  max/mean load 1.16  min/mean 0.89
```

300 步后，最忙专家从均值的 2.40 倍降到 1.16 倍，最闲专家从 0.16 倍抬到 0.89 倍。偏置不进反向传播，彻底解开了和主损失的梯度拉扯；DeepSeek-V3 仅额外保留了一项权重极小的序列级平衡损失，防止单条样本内部极端扎堆。

训练 MoE 还有三个常见的工程细节：

1. 路由数值稳定：路由器 Softmax 在低精度下容易溢出或抖动，工程上常切到 FP32 计算并加一项 z-loss 约束打分幅度。
2. 微调过拟合：同等计算量下 MoE 总参数多得多，小数据微调时更容易死记硬背，常需调高 dropout 或控制学习率。
3. 稠密升级（Upcycling）：不必每次都从随机初始化重训，可以直接把已训好的稠密模型 FFN 复制成多份专家权重，加路由器后继续训练。

```quiz
单选：DeepSeek-V3 的无辅助损失负载均衡中，偏置 `b_i` 为什么只用于选择专家、不参与输出加权？
- [ ] 因为偏置太小，加进去对输出没有影响
- [x] 为了只改变路由的分配，而不改变被选中专家的输出贡献，从而不干扰主任务的梯度
- [ ] 因为偏置是负数，加进去会让输出变号
- [ ] 因为加进输出会让每个 token 激活的专家数变多
> 偏置的目的只是调整谁被选中以平衡负载。如果也参与加权，它就会改变模型的输出函数，等于引入一个与主任务无关的扰动；只放在 top-k 选择里，它不直接进入 loss，也就不会像辅助损失那样和主 loss 争抢梯度。
> 偏置会持续累积，并不一定小，也可正可负。激活的专家数由 k 固定，与偏置放在哪无关。
```

## 实战拆账：DeepSeek-V3

DeepSeek-V3 把上面所有模块拼在了一起：61 层网络配 MLA 注意力，前 3 层用稠密 FFN，其余 58 层用细粒度 MoE（每层 256 个路由专家加 1 个共享专家，每词选 8 个），配合无辅助损失负载均衡。

直接拿官方公开配置把总参数 671B、每词激活 37B 这两个数字核对一遍：

```python
# DeepSeek-V3 配置（来自官方 config.json）
d, L, dense_L, V = 7168, 61, 3, 129280
H, hd_nope, hd_rope, hd_v, q_rank, kv_rank = 128, 128, 64, 128, 1536, 512
E, k, shared, d_exp, d_dense = 256, 8, 1, 2048, 18432
mla = (d * q_rank + q_rank * H * (hd_nope + hd_rope)      # q 先降到 1536 维再升回来
       + d * (kv_rank + hd_rope)                            # 压缩成 512 维 latent + 共享的 RoPE key
       + kv_rank * H * (hd_nope + hd_v)                     # latent 升维出每个头的 K、V
       + H * hd_v * d)                                      # 输出投影
expert = 3 * d * d_exp
moe_L = L - dense_L
total = L * mla + dense_L * 3 * d * d_dense + moe_L * (E + shared) * expert + 2 * V * d
active = L * mla + dense_L * 3 * d * d_dense + moe_L * (k + shared) * expert + 2 * V * d
print(f"attention/layer {mla/1e6:.0f}M, expert {expert/1e6:.1f}M")
print(f"total {total/1e9:.0f}B, active {active/1e9:.1f}B ({active/total:.1%})")
print(f"forward FLOPs/token ~ 2*active = {2*active/1e9:.0f} GFLOPs; FP8 weights {total/1e9:.0f} GB")
```

```text
attention/layer 187M, expert 44.0M
total 671B, active 37.4B (5.6%)
forward FLOPs/token ~ 2*active = 75 GFLOPs; FP8 weights 671 GB
```

算出的 671B 与 37.4B 和官方数字吻合（这里按主权重矩阵核算，未计入归一化和路由器的小额参数以及额外的多词预测头，词表查表本身也不产生矩阵乘加）。

→ 这笔账把 MoE 的核心取舍摊在了台面上：它省的是算力，不省显存。每吐一个词的计算量只相当于 37B 稠密模型，但全部 671B 参数必须常驻显存，按 FP8 存也要 671 GB，至少占满一整台 8 卡机器，且专家跨卡分布会带来密集的全互联（all-to-all）通信。

DeepSeek-V3 还加入了 **MTP（Multi-Token Prediction）**：在主干之外挂一个轻量预测头，在每个位置顺带预测再往后一个词。训练时它能提高每个样本的监督密度，推理时既可以直接丢弃，也可以当成草稿头做投机采样（见 [[11 · 推理系统|推理系统]]）。

## 延伸阅读

- [Stanford CS336](https://stanford-cs336.github.io/) Lecture 3（GQA/滑动窗口）与 Lecture 4（注意力替代方案与 MoE）
- [Ainslie et al. 2023: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [DeepSeek-V2 技术报告（MLA、DeepSeekMoE）](https://arxiv.org/abs/2405.04434) 与 [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [Fedus et al. 2022: Switch Transformers](https://arxiv.org/abs/2101.03961)
- [Katharopoulos et al. 2020: Transformers are RNNs（线性注意力）](https://arxiv.org/abs/2006.16236)
- [Yang et al. 2024: Gated Delta Networks](https://arxiv.org/abs/2412.06464)

<details class="course-glossary">
<summary>术语速查</summary>

- `KV 缓存`：逐字生成时把历史词算好的键向量和值向量存进显存复用，避免每步重算前文。
- `MHA`：标准多头注意力，每个查询头各配一套独立的键和值，显存缓存最大。
- `MQA`：多查询注意力，全部查询头共用同一份键和值，最省显存但容易损失模型质量。
- `GQA`：分组查询注意力，把查询头分成多组、每组共享一份键和值，兼顾质量与缓存体积。
- `MLA`：多头潜注意力，把全部头的键和值联合压成一个低维向量缓存，推理时通过矩阵吸收省去展开。
- `线性注意力`：用特征映射内积代替 Softmax，通过改变矩阵乘顺序把复杂度从序列长度平方降到线性，因果形式等价于固定状态 RNN。
- `MoE`：混合专家架构，把每层前馈网络拆成多个并列专家，由路由器给每个词只激活其中 k 个。
- `路由坍缩`：MoE 训练中正反馈导致少数热门专家包揽绝大多数词，其余专家闲置不更新的现象。
- `无辅助损失负载均衡`：DeepSeek-V3 采用的平衡机制，用独立偏置调节选专家的排序，不干扰主任务梯度。
- `MTP`：多词预测，在主模型外加轻预测头同时预测后续多个词，训练增密信号、推理可辅助投机采样。

</details>
