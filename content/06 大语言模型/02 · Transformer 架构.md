---
title: 一个 GPT 到底由哪些零件拼出来？
aliases: [Transformer 架构]
description: 从序列瓶颈出发拆解注意力、RoPE、SwiGLU 与完整可运行 GPT
tags: [大语言模型, Transformer, self-attention, RoPE, SwiGLU, RMSNorm]
source: Karpathy "Let's build GPT" 与 nanoGPT, Stanford CS336 Lecture 3 与 Assignment 1, Vaswani et al. 2017, Su et al. 2021 (RoFormer), Shazeer 2020 (GLU Variants)
updated: 2026-12-21
---

TL;DR：现代 GPT 只靠四类重复堆叠的零件拼出来，分别负责跨词查信息、记住词距、逐词加工特征，以及让几十层网络稳定训练下去。

1. 语言模型根据前文预测下一个词，如果像旧模型那样只能逐词向后传话，长句子开头的信息很快会失真。让每个词直接按内容相关度从前面任意位置提取信息，这叫因果自注意力；为了防止训练时偷看后面的标准答案，还必须把未来位置全部遮掉。
2. 自注意力把输入当成无序集合，单独看它分不清词的先后顺序。现代模型在算相关度前，按词所在位置把向量两两旋转不同角度，让两个词的匹配分只取决于它们的相对距离，这叫旋转位置编码（RoPE）。
3. 注意力只负责把信息从别处搬过来，每个词自身的非线性加工交给紧跟在后面的前馈网络（现代模型普遍用带门控的 SwiGLU）。把这两步叠几十层而不训崩，靠一条从输入直通输出的加法通道（残差流），以及放在每条支路入口的轻量缩放（均方根归一化，RMSNorm）。
4. 公开大模型的尺寸配比高度趋同：网络宽度除以层数大多落在 100 到 200 之间，预训练一般关闭随机丢弃，规模拉大后的训练震荡也大多集中在 Softmax 打分尺度上。

> 前置：[[01 · 从线性回归到神经网络|从线性回归到神经网络]]、[[03 · 序列模型与注意力的起源|序列模型与注意力的起源]]、[[01 · 线性代数|线性代数]]

## 为什么抛弃循环网络

经过 [[01 · 分词|分词]] 后，一段文本变成一串整数编号，语言模型的任务是根据前面的词预测下一个词的概率分布。最朴素的做法只看前一个词查表（Bigram），它能记住 `q` 后面常跟 `u`，但面对「故事开头主角叫 Lucy，几句话后的 She 指代她」这类跨距离呼应就束手无策。

2010 年代中期，研究者用循环神经网络（RNN、LSTM）把前文压进一条固定长度的隐藏状态，一词一词往后传递。随着语料和模型越做越大，这套串行结构撞上了两堵硬墙：

1. 信息瓶颈：几百个词全挤进同一个固定向量里，越早出现的细节越容易在反复覆写中丢失。
2. 算力闲置：第 t 步必须等第 t - 1 步算完才能开工，GPU 上成千上万个并行计算单元只能干等，长文本训练慢得难以扩展。

2017 年，Google 研究者在 *Attention Is All You Need* 里干脆拆掉了循环结构，让序列中每个位置直接一步连向前面所有位置，所有词同步并行计算。循环一拆，新的问题马上浮现：怎样让位置 t 自由读取前文，又不偷看到后面还没发生的答案？

## 因果自注意力与缩放

让位置 `t` 获得前文信息，最简单的起步方案是把位置 `0..t` 的向量直接取平均。训练时序列里每个位置都在预测它的下一个词，如果位置 `t` 能看到 `t + 1`，答案就直接泄露了，所以必须严守「只看自己和前文」的因果边界。

写成循环很慢，换成下三角矩阵乘法就能一次并行算完，也可以先把上三角填成 `-inf` 再过 Softmax：

```python
import torch
torch.manual_seed(0)
B, T, C = 1, 4, 2
x = torch.randn(B, T, C)
w = torch.tril(torch.ones(T, T))
w = w / w.sum(1, keepdim=True)
print(w)
print((w @ x)[0, 2], x[0, :3].mean(0))
# 等价写法：上三角填 -inf 再 softmax，-inf 经过 exp 变成 0
s = torch.zeros(T, T).masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
print(torch.softmax(s, -1)[2])
```

```text
tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000],
        [0.3333, 0.3333, 0.3333, 0.0000],
        [0.2500, 0.2500, 0.2500, 0.2500]])
tensor([-0.5741, -0.3745]) tensor([-0.5741, -0.3745])
tensor([0.3333, 0.3333, 0.3333, 0.0000])
```

这里 `s` 全是 0，所以每个合法位置分到一样的平均权重。如果把打分矩阵 `s` 改成由词向量内容动态算出，每个位置就能决定从哪些前文多取一点、从哪些少取一点，这就是**自注意力（Self-Attention）**。

每个位置的向量 `x_i` 经三个线性矩阵投影出三个角色：

1. 查询向量（Query，`q_i = x_i W_Q`）：表示当前词正在找什么信息。
2. 键向量（Key，`k_j = x_j W_K`）：表示前文某个词对外挂出的检索标签。
3. 值向量（Value，`v_j = x_j W_V`）：表示被选中后实际传递出去的内容。

位置 `i` 对位置 `j` 的匹配分就是点积 `q_i · k_j`，加上因果掩码 `M`（上三角为 $-\infty$、其余为 0）并经 Softmax 归一化后，再对所有 `v_j` 加权求和：

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

![因果注意力下三角掩码与自回归信息流图](../assets/tf-causal-mask.svg)

因果掩码必须加在 Softmax 之前。如果先算完 Softmax 再把上三角清零，每一行剩下的权重之和就会小于 1，整条概率分布直接错位。

公式里还要除以 $\sqrt{d_k}$，因为两个各分量独立、方差为 1 的向量做点积时，累加 $d_k$ 项会让结果方差放大到 $d_k$。维度越高，打分绝对值越极端，Softmax 会迅速塌缩成近似 one-hot，一个位置拿走几乎全部权重，其余位置的梯度接近 0，训练初期完全学不动：

```python
import torch
torch.manual_seed(0)
for d in (16, 64, 256):
    q, k = torch.randn(10000, d), torch.randn(10000, d)
    s = (q * k).sum(-1)
    print(f"d={d:3d}  var(q.k)={s.var():7.1f}  var(q.k/sqrt(d))={(s / d**0.5).var():.2f}")
logits = torch.tensor([1.0, 2.0, 3.0])
print(torch.softmax(logits, -1), torch.softmax(logits * 16, -1))
```

```text
d= 16  var(q.k)=   15.8  var(q.k/sqrt(d))=0.99
d= 64  var(q.k)=   63.5  var(q.k/sqrt(d))=0.99
d=256  var(q.k)=  261.3  var(q.k/sqrt(d))=1.02
tensor([0.0900, 0.2447, 0.6652]) tensor([1.2664e-14, 1.1254e-07, 1.0000e+00])
```

→ 除以 $\sqrt{d_k}$ 把打分方差拉回 1，保证 Softmax 落在梯度饱满的区域，模型在任何维度下都能顺利起步。

```quiz
单选：训练语言模型时，self-attention 里的因果 mask 为什么必不可少？
- [ ] 因为不加 mask 时 softmax 会数值溢出
- [x] 因为训练时每个位置都在预测下一个 token，不加 mask 它能直接看到答案
- [ ] 因为 mask 让注意力的计算量减半，是一种加速手段
- [ ] 因为推理时只有一个 token，训练要和推理形状一致
> 一个长度为 T 的序列同时提供了 T 个「预测下一个 token」的训练样本。位置 t 的目标就是位置 t+1 的输入，没有 mask，模型抄答案就能把 loss 降到接近 0，学不到语言规律。
> 溢出靠减去行最大值解决，和 mask 无关。朴素实现里 mask 之后矩阵还是完整算出来的，并不省计算。推理时的 prefill 同样一次处理多个 token，形状一致不是加 mask 的原因。
```

## 多头切分与 RoPE 旋转位置

单组 Q、K、V 在一层里只能表达一种关注模式，但一个词常常需要同时找主语、找上一个名词、找配对引号。**多头注意力**把总宽度 `d_model` 切成 `h` 份，每份宽 `d_head = d_model / h`，各头在各自子空间独立算完注意力后拼回原宽，再过一个输出矩阵 `W_O` 混合。总参数量和单头一样（四个 `d × d` 矩阵），但同一层能并行追踪多种语义关系。

拆掉循环网络还留下一个意想不到的副作用：自注意力把输入当成无序集合，完全不知道词的先后顺序。把输入序列打乱，输出只是跟着原样重排：

```python
import torch
torch.manual_seed(0)
T, d = 5, 8
x = torch.randn(T, d)
Wq, Wk, Wv = (torch.randn(d, d) for _ in range(3))
def attn(x):  # 不带 mask、不带位置信息
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    return torch.softmax(q @ k.T / d**0.5, -1) @ v
perm = torch.tensor([4, 2, 0, 1, 3])
print(torch.allclose(attn(x)[perm], attn(x[perm]), atol=1e-5))
```

```text
True
```

在它眼里，「狗咬人」和「人咬狗」只是一袋相同的词，必须显式注入位置信息。位置编码经历了三代演进：

1. 2017 年原始 Transformer：给每个绝对位置加上一条固定的正弦波向量。
2. 2019 年 GPT-2：给每个位置学一条独立的可训练向量，直接加到词向量上。
3. 共同短板：这两种做法记录的都是绝对位置，而语言里起关键作用的通常是相对距离——「紧邻的前一个词」出现在第 5 位和第 500 位，语法关系完全一样。

→ 2021 年苏剑林团队提出**旋转位置编码（RoPE）**，不再往词向量里硬加位置偏移，而是在每层注意力内部对 `q` 和 `k` 做旋转，让两者的点积只取决于相对位置差 `m - n`。

二维平面里，把位置 $m$ 的 `q` 旋转角度 $m\theta$、位置 $n$ 的 `k` 旋转角度 $n\theta$，点积只取决于两者的夹角之差：

$$\langle R_{m\theta}\, q,\ R_{n\theta}\, k\rangle = q^\top R_{m\theta}^\top R_{n\theta}\, k = q^\top R_{(n-m)\theta}\, k$$

![RoPE 旋转位置编码把相对位置写进 Q/K 夹角的几何示意图](../assets/tf-rope-rotation.svg)

扩展到高维时，把 `d_head` 维两两配成 `d_head / 2` 对平面，第 $i$ 对按频率 $\theta_i = 10000^{-2i/d}$ 旋转。前面的通道转速快，对相邻词距敏感；后面的通道转速慢，用来覆盖长距离依赖。RoPE 只作用在每层注意力里的 `q` 和 `k` 上，不碰 `v`，也不往残差流里加任何额外向量。

```python
import torch
def rope(x, pos, theta=10000.0):
    d = x.shape[-1]
    freqs = theta ** (-torch.arange(0, d, 2) / d)       # 每对通道一个频率
    ang = pos[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return out.flatten(-2)
torch.manual_seed(0)
q, k = torch.randn(1, 64), torch.randn(1, 64)
for m, n in [(3, 1), (10, 8), (1002, 1000)]:
    s = (rope(q, torch.tensor([float(m)])) * rope(k, torch.tensor([float(n)]))).sum()
    print(f"m={m:4d} n={n:4d} m-n={m-n}  q.k={s:.4f}")
```

```text
m=   3 n=   1 m-n=2  q.k=-10.1427
m=  10 n=   8 m-n=2  q.k=-10.1427
m=1002 n=1000 m-n=2  q.k=-10.1427
```

三组位置差都是 2，算出的内积完全相同。RoPE 没有可学参数，`cos` 与 `sin` 表可以预先算好，LLaMA 之后几乎所有开源模型都默认采用它，长上下文扩展（调大底数 $\theta$ 或对频率做插值）也都建在它之上。

```quiz
多选：关于 RoPE，哪些说法正确？
- [x] 它让 q 和 k 的内积只依赖两者的相对位置
- [x] 它没有可学习的参数
- [ ] 它和 GPT-2 一样，把一个位置向量加到 token embedding 上
- [ ] 它同时旋转 q、k 和 v
> 旋转矩阵满足转置等于逆、两次旋转可以合并，所以内积里只剩下角度差，正文用位置 (3,1)、(10,8)、(1002,1000) 验证了内积相同。旋转角度由固定公式算出，没有可学习参数。
> RoPE 在每层注意力里对 q、k 做乘性旋转，不往残差流里加东西。v 不参与打分，旋转它对相对位置没有帮助，所以不旋转。
```

## SwiGLU、残差流与 RMSNorm

自注意力擅长在词与词之间搬运信息，但计算过程只是对 `v` 做加权平均，对每个词自身的非线性加工很弱。所以每层注意力后面都紧接一个逐位置的前馈网络（FFN）：先把维度升到 `d_ff`，过非线性激活，再压回 `d_model`。

2017 年原始 Transformer 用两层线性变换配 ReLU，中间宽度 `d_ff = 4 · d_model`。2020 年 Shazeer 系统对比多种门控变体后，现代模型普遍换成了带门控的 **SwiGLU**：

$$\text{FFN}(x) = W_2\big(\text{SiLU}(W_1 x) \odot W_3 x\big),\qquad \text{SiLU}(z) = z\,\sigma(z)$$

一条支路经过 `SiLU` 非线性激活，另一条支路 `W_3 x` 充当线性门控，两者逐元素相乘后再由 `W_2` 降维。由于多了第三个矩阵，为了让总参数量和计算量与原来的两矩阵 `4d` 持平（$2 \cdot d \cdot 4d = 8d^2$），中间宽度缩到 $\frac{8}{3}d$（$3 \cdot d \cdot \frac{8}{3}d = 8d^2$），工程实现里再向上取整到 64 或 256 的倍数，让 GPU 矩阵乘更顺手。

把注意力和前馈网络叠到几十层而不训崩，靠三项关键演化：

1. 残差连接：每个子层写成 `x = x + f(x)`，让 `x` 成为一条贯穿全网的残差流，子层只负责从流里读取特征并把增量加回去。反向传播时，加法把梯度原样传回底层，就算某一层 `f` 的梯度很小，前面几十层照样能收到来自损失函数的更新信号。
2. 从 Post-Norm 到 Pre-Norm：2017 年原始 Transformer 把归一化放在残差相加之后（`LN(x + f(x))`），主干每过一层都要重缩放一次，层数一深梯度衰减严重，极依赖精细的学习率预热。GPT-2 之后的模型几乎全改成了 Pre-Norm（`x + f(LN(x))`），归一化退到支路入口，残差主干保持干净的加法链，只在所有层出口补一次最终归一化来收束尺度。
3. 从 LayerNorm 到 RMSNorm：LayerNorm 需要先减均值、再除标准差、再乘缩放并加偏置；2019 年提出的 **RMSNorm** 删掉了减均值和偏置项，只除以均方根：

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}\odot \gamma$$

归一化在总计算量里占比微不足道，但它要把整块激活从显存完整读一遍再写回一遍，受显存带宽限制。省掉一次均值统计就少一次数据读写，出于同样的带宽考量，现代模型的线性层也普遍去掉了偏置 `bias`。

![现代 Decoder-only Transformer Block（Pre-RMSNorm + RoPE + SwiGLU + 残差流）结构图](../assets/tf-block-flow.svg)

```quiz
单选：SwiGLU 的 FFN 有三个矩阵 `W1`、`W2`、`W3`。如果希望它的参数量与 `d_ff = 4·d_model` 的普通两矩阵 FFN 相同，`d_ff` 应该取多少？
- [ ] `4·d_model`
- [ ] `2·d_model`
- [x] `8/3·d_model`
- [ ] `12·d_model`
> 普通 FFN 参数是 `2·d·4d = 8d²`。三矩阵时参数是 `3·d·d_ff`，令它等于 `8d²` 得 `d_ff = 8d/3`。
> 取 `4·d_model` 会让参数多 50%；`2·d_model` 只有 `6d²`；`12·d_model` 是把等式方向弄反了。
```

## 组装并训练一个微型 GPT

把全部零件按 LLaMA 风格串起来，整张前向链路只有四段：

`Token Embedding → N × Pre-Norm Block → Final RMSNorm → Linear 输出 logits`

把完整模型存成 `gpt.py`：

```python
import math, torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def rope(x, theta=10000.0):              # x: (B, H, T, hd)
    T, hd = x.shape[-2], x.shape[-1]
    freqs = theta ** (-torch.arange(0, hd, 2, device=x.device) / hd)
    ang = torch.arange(T, device=x.device)[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.h = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)   # 三个投影合成一次矩阵乘，GPU 上更高效
        self.proj = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, H, T, hd)：每个头在自己的 hd 维子空间里独立做注意力
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        q, k = rope(q), rope(k)
        att = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)   # transpose 后不连续，只能 reshape
        return self.proj(y)

class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self, d, n_head, d_ff):
        super().__init__()
        self.ln1, self.attn = RMSNorm(d), Attention(d, n_head)
        self.ln2, self.ffn = RMSNorm(d), SwiGLU(d, d_ff)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm：norm 只在支路上，残差主干保持干净
        x = x + self.ffn(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab, d=128, n_layer=4, n_head=4, d_ff=344):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, n_head, d_ff) for _ in range(n_layer))
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, n, ctx):
        for _ in range(n):
            logits, _ = self(idx[:, -ctx:])     # 超过上下文长度就截断，RoPE 表只覆盖 ctx 以内
            nxt = torch.multinomial(logits[:, -1].softmax(-1), 1)
            idx = torch.cat([idx, nxt], 1)
        return idx
```

代码里有两处实现细节：`transpose(1, 2)` 交换步长后张量在内存中不再连续，直接调 `.view` 会抛 `RuntimeError`，必须改用 `.reshape`（张量步长模型见 [[04 · 资源核算与 Scaling Laws|资源核算与 Scaling Laws]]）；`d_ff = 344` 来自 $\frac{8}{3} \times 128 \approx 341$ 向上取整到 8 的倍数。

拿 TinyStories（GPT-4 生成的简单英文儿童故事）前 100 万个字符按字符切分，训练目标设为「输入整体右移一位」，直接在笔记本 CPU 上训练 1500 步：

```python
import time, torch
from gpt import GPT
torch.manual_seed(0)
text = open("stories.txt", encoding="utf-8").read()[:1_000_000]
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data)); train, val = data[:n], data[n:]
ctx, bs = 128, 32
def batch(d):
    ix = torch.randint(len(d) - ctx - 1, (bs,))
    x = torch.stack([d[i:i + ctx] for i in ix])
    return x, torch.stack([d[i + 1:i + ctx + 1] for i in ix])   # 目标 = 输入右移一位
model = GPT(len(chars))
print(f"vocab {len(chars)}, params {sum(p.numel() for p in model.parameters()):,}")
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
t = time.time()
for step in range(1501):
    x, y = batch(train)
    _, loss = model(x, y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        with torch.no_grad():
            vl = sum(model(*batch(val))[1].item() for _ in range(10)) / 10
        print(f"step {step:4d}  train {loss.item():.3f}  val {vl:.3f}")
print(f"{time.time()-t:.0f}s")
out = model.generate(torch.full((1, 1), stoi["O"]), 200, ctx)[0]
print("".join(chars[i] for i in out))
```

```text
vocab 74, params 810,624
step    0  train 4.495  val 3.523
step  500  train 1.005  val 1.105
step 1000  train 0.953  val 1.038
step 1500  train 0.818  val 1.007
348s
One day, and the food. He wanted to make a magicmb. They tried to skip tretn on the kitchen.
One day, Lucy saw the bakery new friend. He smiled and smiled. Lucy was so happy to have fun with all the bo
```

核对一下参数账：嵌入层与输出层各 `74 × 128 = 9472`；每个 Block 内注意力 `4 × 128² = 65536`、SwiGLU `3 × 128 × 344 = 132096`、两个归一化共 `256`，合计 `197888`；4 层加上出口归一化 `128`，总参数正好 `810624`。第 0 步训练损失 `4.495` 贴近均匀随机猜测的 `ln 74 = 4.30`（第 0 步验证损失在第一次参数更新后测得，所以略低）。

CPU 跑 6 分钟后，80 万参数已经写出句子结构、人名、标点与换行，只是偶有拼写错误。把字符级换成 BPE、再把模型尺寸和语料放大几个数量级，就是 GPT-2 的完整配方；工业级规模还需要混合精度、多卡切分与检查点机制（见 [[07 · 并行训练|并行训练]]）。

```quiz
单选：上面的 `Attention.forward` 里，如果把 `(att @ v).transpose(1, 2).reshape(B, T, C)` 改成 `.view(B, T, C)`，会发生什么？
- [ ] 结果一样，`view` 只是更快
- [x] 报错，因为 `transpose` 之后的张量在内存中不连续，`view` 无法不复制地改变形状
- [ ] 不报错，但各个头的输出错位交织在一起
- [ ] 不报错，但梯度无法回传
> `transpose` 只交换步长，不移动底层数据。`view` 要求新形状能用一组步长直接描述原内存，这里做不到，PyTorch 会直接抛 RuntimeError；`reshape` 在不连续时会自动复制出一份连续副本。
> 交织错乱发生在跳过 `transpose`、直接把 `(B, H, T, hd)` 当成 `(B, T, C)` 读的时候。`view` 和 `reshape` 都是可微操作，不会阻断梯度。
```

## 主流超参数与稳定补丁

一个 Transformer 的骨架由六个参数定型：`d_model`、`n_layer`、`n_head`、`d_ff`、词表大小与上下文长度。横向对照公开大模型的配置，行业选型高度一致：

1. 前馈宽度比（`d_ff / d_model`）：ReLU 或 GELU 取 `4`，SwiGLU 取 `8/3` 再向上取整到 64 或 256 的倍数，确保三矩阵与两矩阵计算量持平。例如 LLaMA 2 7B 宽度 4096，前馈宽度取 11008（约 2.69 倍）。
2. 多头切分（`n_head × d_head`）：乘积等于 `d_model`，单头维度 `d_head` 通常选 64 或 128。多头靠切分空间获得多种关注视角，不额外增加参数。
3. 宽深比（`d_model / n_layer`）：主流落在 100 到 200 之间。模型太深会拉长串行层数、拖慢并行效率，太宽则单层参数利用率下降；例如 GPT-3 175B 为 12288 维 96 层，LLaMA 2 7B 为 4096 维 32 层，比值都是 128。
4. 词表大小：单语模型常用 3 万到 5 万，多语言模型常用 10 万到 25 万，在压缩率与嵌入层开销之间取舍（细节见 [[01 · 分词|分词]]）。
5. 正则化设置：预训练通常关闭 dropout（设为 0），weight decay 多取 0.1。海量预训练数据大多只过一遍左右，很少过拟合；weight decay 主要配合学习率衰减，让训练末期的验证损失降得更稳。

模型尺寸继续放大后，训练过程容易突发损失尖峰，常见补丁都直指 Softmax 对输入尺度的敏感性：

1. 输出层加 z-loss：在最终输出层的 `log-sum-exp` 上加惩罚项，防止 logits 整体幅值一路漂大。
2. 注意力加 QK-Norm：在 `q` 和 `k` 进入点积前各自过一次归一化，直接按住注意力打分的增长上限。
3. Logits 软截断（Soft-capping）：用 `tanh` 把过大的打分平滑压回安全区间。

针对推理显存优化的 GQA 与 MLA、长上下文滑动窗口注意力，以及把前馈网络替换成稀疏专家的 MoE，见 [[03 · 注意力变体与 MoE|注意力变体与 MoE]]；针对长序列注意力被显存带宽卡住的核函数优化，见 [[06 · FlashAttention|FlashAttention]]。

```quiz
多选：某团队设计一个 `d_model = 4096` 的模型，下列哪些配置属于主流选择？
- [x] 32 个头，每个头 128 维
- [x] 使用 SwiGLU，`d_ff` 约为 11008
- [ ] 64 个头，每个头 128 维，把注意力参数翻倍以提高表达力
- [ ] 预训练时 dropout 设为 0.3 来防止过拟合
> 主流做法满足 `n_head × d_head = d_model`，4096 = 32 × 128。SwiGLU 的 `d_ff` 约为 8/3 倍再向上取整，LLaMA 2 7B 正是 11008。
> 64 × 128 = 8192 不等于 `d_model`，违背常规配置，多头本来也不靠翻倍参数来提表达力。预训练数据通常只过一遍，很少过拟合，dropout 多设为 0。
```

## 延伸阅读

- [Karpathy: Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)，以及 [nanoGPT](https://github.com/karpathy/nanoGPT)
- [Stanford CS336](https://stanford-cs336.github.io/) Lecture 3（架构与超参数）与 Assignment 1
- [Vaswani et al. 2017: Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Su et al. 2021: RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Shazeer 2020: GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Xiong et al. 2020: On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)

<details class="course-glossary">
<summary>术语速查</summary>

- `Self-Attention`：自注意力，让序列里每个词根据内容相关度动态加权汇总其他词的信息。
- `Causal Mask`：因果掩码，在 Softmax 前把未来位置的打分设为负无穷，确保模型只能看当前词及前文。
- `RoPE`：旋转位置编码，按词的位置把 Q 和 K 向量两两配对旋转不同角度，使点积只依赖相对距离。
- `SwiGLU`：带门控的前馈网络，用 SiLU 非线性支路与线性门控支路逐元素相乘，宽度常取 8/3 倍。
- `残差流`：贯穿所有层的直通加法主干 `x = x + f(x)`，让深层网络的梯度能无损传回底层。
- `Pre-Norm / Post-Norm`：归一化放在子层支路入口还是残差相加之后，现代深层模型普遍采用更易训练的 Pre-Norm。
- `RMSNorm`：均方根归一化，省去减均值与偏置项，只按均方根缩放激活以减少显存读写。
- `QK-Norm`：在 Q 与 K 做点积前分别施加归一化，防止超大模型训练中注意力打分爆炸。

</details>
