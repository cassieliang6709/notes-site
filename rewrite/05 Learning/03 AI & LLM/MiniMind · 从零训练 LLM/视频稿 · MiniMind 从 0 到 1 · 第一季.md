---
title: MiniMind 从 0 到 1
subtitle: 用 PyTorch 从零写一个 64M 的大模型
description: 从分词到生成，逐模块手写 64M 的 MiniMind 并与官方代码对齐
source: 同名讲解视频文稿；代码 jingyaogong/minimind @ f659b55（minimind-3，结构对齐 Qwen3），文中数值均来自对该 commit 官方代码的实际运行
updated: 2026-10-22
tags:
  - LLM
  - PyTorch
  - Transformer
  - 从零实现
---

# MiniMind 从 0 到 1：用 PyTorch 从零写一个 64M 的大模型

> **前置知识**：会 Python，了解线性代数中的向量与矩阵乘法；不要求学过 Transformer。PyTorch 基础可参考 [[05 Learning/03 AI & LLM/动手学深度学习v2 · 李沐/00 · P1-P29 要点|李沐 · P1–P29 要点]]。

> [!abstract] 要点
> - MiniMind 默认配置 63,912,192 个参数，结构对齐 Qwen3：vocab 6400、hidden 768、8 层、8 个 q 头 / 4 个 kv 头（GQA）、head_dim 96。
> - 前向链路：文字 → token → embedding `(B, T, 768)` → 8 个 Block → RMSNorm → lm_head `(B, T, 6400)` → 交叉熵 loss。随机初始化时 loss ≈ ln 6400 = 8.764。
> - Block = 两次 Pre-Norm 残差：`h = x + attn(norm(x))`，`out = h + mlp(norm(h))`；Attention 由 GQA（缓存减半）、QK-Norm（防止分数失控）、RoPE（相对位置）、因果 mask、KV cache 组成。
> - 前馈层 SwiGLU 占全模型 70% 的参数，中间维度 2432 = ceil(768·π / 64)·64。
> - 预训练学续写，SFT 只让 assistant 回答和结束符算 loss；生成时用温度、top-k、top-p 采样，KV cache 让每步只算新 token。

---

## 第一部分 全景：一段文字怎么变成下一个 token

MiniMind 是一个开源的小语言模型，默认配置有 63,912,192 个参数（约 6391 万，MiniMind-3 默认配置）。它的结构和 Qwen3 对齐，从分词、预训练、微调到生成，整条链路（Tokenizer → Pretrain → SFT → Generate）都是原生 PyTorch。本文从零把它写一遍，每个模块都和官方代码（如 `model_minimind.py`）对照，`torch.allclose` 输出一致才往下走。

大模型做的事：给它一段文字，它回答"下一个 token 最可能是什么"，然后一遍遍重复。

### 1.1 文字 → token

模型只能处理数字。第一步是分词，把文字切成小段，每一段叫一个 token。

- "大模型是怎么说话的"，九个字切成了七个 token：大 / 模型 / 是 / 怎么 / 说 / 话 / 的。
- token 不等于一个字。"模型"和"怎么"在语料里很常见，各自合成了一个 token。
- 分词器像一本 6400 个词条的字典，每个 token 都能查到一个编号（如"模型 → 1135"）。这七个 token 的编号是 565, 1135, 357, 4870, 1257, 1532, 296。
- 这些编号只是索引，4870 并不比 565 更重要，编号之间没有大小关系。
- 词表越小，模型的输入层和输出层越小（参数少），但同一句话会被切得越长（序列长）。MiniMind 选了 `vocab_size = 6400`；例如 "Hello world" 被切成 `[1602, 1707]`。
- 模型的输入就是这串整数，形状是 `(B, T)`：B 是一次处理几条句子，T 是每条有几个 token。代码上是 `ids = tok(text)["input_ids"]`，这里 `input_ids` 的形状是 `(1, 7)`。

**分词器是怎么得到的：BPE**

MiniMind 的分词器是自己训练的 byte-level BPE（Byte Pair Encoding），词表 6400（仓库里有 `train_tokenizer.py`，README 不建议重新训练，否则和已发布的权重对不上）。

- **为什么不按字或按词切**：按字切，序列太长；按词切，词表要几十万，而且遇到没见过的词就没法表示。BPE 折中：常见片段合成一个 token，罕见的拆成小块。
- **怎么训练**：从最小单位出发（byte-level 就是 UTF-8 的 256 个字节，任何文字都能表示，不会出现"未知字符"）。统计语料里所有相邻 token 对的出现次数，把最频繁的一对合并成新 token，加进词表；重复直到词表达到目标大小。合并的顺序记下来，就是分词规则。
- **怎么切新句子**：先拆成字节，再按训练时记下的合并顺序依次合并。

用一个四个词的小语料演示（词后是出现次数）：

```python
from collections import Counter
vocab = {('l','o','w'): 5, ('l','o','w','e','r'): 2,
         ('n','e','w','e','s','t'): 6, ('w','i','d','e','s','t'): 3}
for step in range(4):
    pairs = Counter()
    for w, n in vocab.items():
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += n                    # 相邻对按词频加权计数
    best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
    new = {}
    for w, n in vocab.items():                    # 把每个词里的 best 合并成一个 token
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and (w[i], w[i+1]) == best:
                out.append(w[i] + w[i+1]); i += 2
            else:
                out.append(w[i]); i += 1
        new[tuple(out)] = n
    vocab = new
    print(step + 1, best)
# 1 ('s', 't')    s 和 t 相邻 9 次（e s 也是 9 次，并列时按字典序取了一个）
# 2 ('e', 'st')
# 3 ('o', 'w')
# 4 ('l', 'ow')
# 最终：low / low e r / n e w est / w i d est
```

- "晒"这种不常见的字没被合并，会被拆成多个字节级 token（第七部分的"晒₁ / 晒₂"）。
- 词表里还预留了特殊 token：`<|endoftext|>`（编号 0，用作 pad）、`<|im_start|>`（1）、`<|im_end|>`（2），以及思考和工具调用用的标记。
- 坑：同一个词前面有没有空格、大小写不同，往往是不同的 token；数 token 数不能按字数估。

```quiz
单选：BPE 分词器训练时每一步做什么？
- [ ] 把语料里最长的词加进词表
- [x] 统计所有相邻 token 对的出现次数，把最频繁的一对合并成一个新 token
- [ ] 按字典把句子切成词，没见过的词标成未知
- [ ] 随机挑两个字符合并，直到词表达到目标大小
> 正确：BPE 从字节（或字符）出发，反复合并最高频的相邻对，合并顺序就是分词规则。
> 错项：BPE 看的是频率不是长度；byte-level BPE 从 256 个字节出发，任何文字都能表示，不存在未知词；合并是按频率贪心选的，不是随机的。
```

### 1.2 token → 向量

整数没法做矩阵乘法，所以下一步是查表，叫 embedding（代码里是 `embed_tokens`）。

- 表有 6400 行，每行 768 个小数。编号 565 就取出第 565 行，前几个数是 0.0033, 0.0298, -0.0056, 0.0233 ……
- 这些数一开始是随机初始化的，每一维代表什么不是人规定的，要靠训练学出来。
- 查表等价于"one-hot 向量乘矩阵"：编号 565 的 one-hot（长度 6400）乘 `(6400, 768)` 的表，正好取出第 565 行。所以 embedding 就是一个没有偏置的线性层，只是用索引代替了乘法，省掉 6399 个零。反向传播时，只有这句话里出现过的那几行会拿到梯度。
- 七个 token 查完表，形状从 `(1, 7)` 变成 `(1, 7, 768)`。
- 这些向量接着穿过 8 层 Transformer。每一层都让每个位置参考前文，更新自己的向量。
- 出来的形状还是 `(1, 7, 768)`。这 8 层（Block ×8）里有什么，第二到第六部分再讲，这里先当成一个盒子。

### 1.3 向量 → logits

最后一步叫 lm_head，把每个位置的 768 维向量变成 6400 个分数，输出是 `(1, 7, 6400)`。完整流程：

`(1, 7)` → Embedding → `(1, 7, 768)` → Block ×8 → `(1, 7, 768)` → lm_head → `(1, 7, 6400)`

- 这 6400 个分数对应词表里每一个 token，叫 logits。
- 每个位置的分数，都是在猜它后面那个 token：看到"大"猜"模型"，看到"大模型"猜"是"，看到"大模型是"猜"怎么"……
- 输入和答案错开一位，七个 token 能凑出六道题，一句话就能同时练六次（最后一个位置"的"的答案在句子外，不参与）。
- logits 还不是概率。过一次 softmax，6400 个分数才变成加起来等于 1 的概率。
- 现在权重是随机的，每个位置挑概率最高的 token，得到的是乱码：Each / 深入 / all / 慢 / 慢 / Each。
- 最后一个位置，最高的概率只有 0.00126，和平均分配的 1/6400 ≈ 0.00016 差得不多，top-5 几乎一样高。
- 用交叉熵衡量猜得有多差，得到 loss：`loss = −ln p(正确答案)`，正确答案的概率越低，loss 越大。现在是 8.77。
- 如果完全平均地瞎猜，每个答案的概率是 1/6400，loss 是 ln 6400 = 8.764。8.77 ≈ 8.764，说明刚初始化的模型就是在瞎猜。
- 训练做的事，就是调整参数，让正确答案的概率变高，把 loss 从 8.77 往下压。

```quiz
单选：刚随机初始化的 MiniMind，在一句话上的交叉熵 loss 是 8.77。这个数说明了什么？
- [ ] 模型已经学到了一些规律，因为 loss 是有限值
- [x] 它和 `ln 6400 = 8.764` 几乎相等，说明模型对 6400 个 token 基本是平均分配概率，在瞎猜
- [ ] loss 应该从 0 开始往上涨，8.77 说明代码有 bug
- [ ] 8.77 是 token 编号的平均误差，说明预测的编号离正确编号很远
> 正确：如果每个 token 的概率都是 1/6400，交叉熵就是 `-ln(1/6400) = ln 6400`。随机初始化时 loss 应该落在这附近，这也是检查代码链路的一个好办法。
> 错项：loss 有限不代表学到了东西；训练是把 loss 往下压，起点就是 ln(词表大小)；交叉熵看的是正确 token 的概率，token 编号只是索引，编号之间没有大小关系，不存在"编号误差"。
```

---

## 第二部分 RMSNorm 与 Pre-Norm 残差

向量要连续穿过 8 层，每层都在做矩阵乘法。数值会不会越算越大，或者越算越小？

### 2.1 RMSNorm

归一化的作用像调音量：把每个 token 的向量调回固定的大小，各维之间的比例不变。

RMSNorm 先求元素平方的均值，再开根号，得到均方根，用它去除每个元素：

$$\text{RMS}(x)=\sqrt{\text{mean}(x^2)+\varepsilon},\qquad y=\frac{x}{\text{RMS}(x)}\cdot w$$

- $\varepsilon$ 是一个很小的正数，防止向量全为 0 时除以 0。
- 拿 `x = [1, 2, 3, 4]` 试一下：平方是 1、4、9、16，均值 7.5，开根号得到 2.7386。
- 每个元素除以它，得到 `y = [0.3651, 0.7303, 1.0954, 1.4606]`，新向量的均方根是 1。
- 输入整体放大 10 倍，均方根也放大 10 倍，相除之后输出不变：`RMSNorm(10·x) == RMSNorm(x)` 为 True。
- 最后乘的 $w$ 是每一维一个可学习的系数（`nn.Parameter`，长度 768），初始全是 1，训练决定每一维放大多少。
- 原版 Transformer 用 LayerNorm，它还要先减去均值，同样的输入会变成 `[-1.34, -0.45, 0.45, 1.34]`；RMSNorm 的结果是 `[0.37, 0.73, 1.10, 1.46]`。
- RMSNorm 的论文发现，去掉 LayerNorm 公式里减均值（$-\mu$）和偏置（$+b$）这两步，效果基本不受影响，计算更省，Llama 和 Qwen 都用它。
- 代码只有几行（`class RMSNorm`）。要点是先 `x.float()` 转成 float32 再算，最后 `.type_as(x)` 转回去，因为训练用 bf16 时，平方再求均值容易损失精度。
- 和官方的 RMSNorm 对照，`torch.allclose(mine(x), official(x))` 为 True。

### 2.2 Pre-Norm 残差

如果一层直接输出 $f(x)$，原来的 $x$ 就被整个替换掉了。叠很多层，信号可能越传越弱，也可能失控。

残差连接把输出改成 $x + f(x)$：$x$ 分两路，一路原样直通，一路经过 $f$，在加号处汇合。$f$ 只需要学在 $x$ 上补充什么。

下面用三种方式各堆 32 层，看每层输出的标准差。权重是手工设定的随机矩阵（std = 1.5/√d，每层是线性 + SiLU），只用来观察数值。在第 1 / 8 / 16 / 32 层打点：

| 结构 | 第 1 层 | 第 8 层 | 第 16 层 | 第 32 层 |
|---|---|---|---|---|
| 直接堆叠（plain） | 0.875 | 0.449 | 0.141 | 0.00148 |
| 只加残差（residual） | 1.32 | 30.2 | 2760 | 1.84×10⁷ |
| Pre-Norm 残差 | 1.32 | 2.61 | 3.59 | 4.84 |

- 直接堆叠，标准差从 0.875 一路降到 0.0015，信号到后面几乎没了。
- 只加残差，问题反过来：每层都往 $x$ 上加一个越来越大的 $f(x)$，第 32 层涨到 1800 万。
- Pre-Norm 在每个子层入口放一个 RMSNorm，变成 $x + f(\text{Norm}(x))$，32 层只涨到 4.84。
- 主路上的 $x$ 不动，只把送进子层的那一份归一化，每层加回来的量就有了上限。
- 主路上只有加法，反向传播时梯度可以沿着它直接传回第一层。
- 原版 Transformer 把 Norm 放在相加之后，叫 Post-Norm：$\text{Norm}(x + f(x))$；现在的大模型基本都用 Pre-Norm：$x + f(\text{Norm}(x))$。
- MiniMind 的一个块就是两次这样的结构：先注意力，再前馈层，各自前面一个 RMSNorm。对应官方 `MiniMindBlock.forward`：`h = x + attn(norm1(x))`；`out = h + mlp(norm2(h))`。
- 残差流会随层数慢慢变大，所以 8 层之后、lm_head 之前，还要再做一次 RMSNorm（代码中的 `self.norm`）。

```quiz
多选：关于 RMSNorm 和 Pre-Norm 残差，下面哪些说法正确？
- [x] 输入整体放大 10 倍，RMSNorm 的输出不变
- [x] RMSNorm 和 LayerNorm 的区别之一是不减均值
- [ ] 只要加了残差连接，堆 32 层数值就一定稳定
- [x] Pre-Norm 只归一化送进子层的那一份，主路上的 x 原样保留
- [ ] `Norm(x + f(x))` 叫 Pre-Norm，是现在大模型的主流做法
> 正确：均方根随输入同比放大，相除后抵消；RMSNorm 去掉了减均值和偏置；Pre-Norm 是 `x + f(Norm(x))`，主路只有加法。
> 错项：表格里只加残差时，第 32 层标准差涨到 1.84×10⁷，并不稳定；`Norm(x + f(x))` 是原版 Transformer 的 Post-Norm，现在的大模型基本用 Pre-Norm。
```

---

## 第三部分 RoPE 旋转位置编码

"猫追狗"和"狗追猫"，用的是同样三个 token，意思相反。模型怎么分清？

### 3.1 为什么需要位置

注意力给每个 token 算三个向量：q 是"我要找什么"，k 是"我能被怎么找到"，v 是"被找到后交出的内容"。

q 和其他 token 的 k 做点积得到分数（$\text{score} = q\cdot k/\sqrt d$），softmax 之后再按分数把 v 加起来。写成矩阵是

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V$$

除以 $\sqrt d$ 是因为：q、k 各分量独立、方差为 1 时，$d$ 维点积的方差是 $d$；不缩放的话 $d=96$ 时分数的标准差约 9.8，softmax 会被推到饱和。公式里只有内容，没有"第几个位置"。

- 用三个 token 做实验：不加 mask 也不加位置编码，用同样的 E、Wq、Wk、Wv，先算"猫追狗"，再把顺序换成"狗追猫"。
- 换完顺序，每个 token 的输出只是跟着换了位置，数值一模一样：`o1[perm]` 和 `o2` 逐个对齐，`allclose` 为 True。
- 在这个实验里，注意力看到的只是一组内容，分不出谁追谁。
- 我们希望加进去的位置信息只和两个 token 的距离有关，不管它们在句子的哪一段，即位置带来的影响 $= g(m-n)$，$m$、$n$ 是两个 token 的位置。

### 3.2 旋转

先看二维。把位置 $m$ 的 q 旋转 $m\theta$ 度，位置 $n$ 的 k 旋转 $n\theta$ 度。

- 二维旋转矩阵 $R(\alpha)=\begin{pmatrix}\cos\alpha&-\sin\alpha\\ \sin\alpha&\cos\alpha\end{pmatrix}$，旋转后的分数是 $(R(m\theta)q)^\top(R(n\theta)k)=q^\top R(m\theta)^\top R(n\theta)\,k=q^\top R((n-m)\theta)\,k$。用到了 $R(\alpha)^\top=R(-\alpha)$ 和 $R(a)R(b)=R(a+b)$——结果里只剩差值 $n-m$。
- 旋转不改变长度，只改变方向。两个向量之间的夹角多出了 $(m-n)\theta$。
- 点积由长度和夹角决定：$\text{score} = |q||k|\cos(\text{原夹角} + (m-n)\theta)$。所以分数仍然取决于 q、k 的内容，位置带来的变化只和距离有关。
- 放在位置 5 和 2，点积是 1.0821；挪到 13 和 10，距离还是 3，点积还是 1.0821。
- 换成 5 和 4，距离变成 1，点积变成 1.0679。

真实的头是 96 维，拆成 48 对，每一对是一个二维平面，各转各的，转速不同：

- 第 $i$ 对的角速度是 $\theta_i = (10^6)^{-2i/96}$，$i = 0 \dots 47$，$i$ 越大转得越慢。
- 最快的一对像秒针，6.28 个 token 转一圈，能分辨相邻的词。
- 最慢的一对像时针，周期是 471 万（4.71×10⁶）个 token，用来感知很远的距离。
- 为什么要多种转速：只用一个 $\theta$ 的话，距离 $d$ 和 $d+2\pi/\theta$ 的角度相同，分不开；快慢不同的平面组合起来，像钟表的秒针、分针、时针，近处和远处的距离都能编码。
- 底数原版是 1 万，MiniMind 和 Qwen3 用 100 万（`rope_theta: 10000 → 1e6`），转得更慢，适合更长的上下文；MiniMind 的 `max_position_embeddings = 32768`。

### 3.3 MiniMind 的 RoPE 代码

- 角度只和位置、维度有关，和输入无关，所以模型初始化时一次算好，存成 cos 和 sin 两张表。代码是 `precompute_freqs_cis`，核心是 `torch.outer(t, freqs)`；两张表各 `(32768, 96)`。
- RoPE 论文里是相邻两维配成一对，MiniMind 把第 $i$ 维和第 $i+48$ 维配成一对（第 0 维配第 48 维，第 1 维配第 49 维……）。
- 这样所有平面的旋转可以一次算完：`x·cos + rotate_half(x)·sin`，其中 `rotate_half` 把后一半取负放到前面。
- 两种配对只差维度的排列，从头训练时，q、k 的投影矩阵会适应任意一种。
- 和官方的 `precompute_freqs_cis`、`apply_rotary_pos_emb` 对照，结果一致（`freqs_match` 和 `allclose_official` 都为 True）。
- 96 维也一样满足相对位置性质：5 和 2、13 和 10 的分数都是 5.7614，5 和 4 是 1.0017。
- 回到"猫追狗"：q、k 加上 RoPE 之后重做上面的对比，换顺序的输出不再相等（`allclose` 为 False）。
- RoPE 只告诉模型谁和谁隔多远（猫、狗之间距离 2），谁是主语、谁是宾语，还要靠训练学出来。
- RoPE 只转 q 和 k，不转 v：位置只用来决定看谁，取回来的内容不需要带位置。对应代码 `apply_rotary_pos_emb(xq, xk, cos, sin)`。

```quiz
单选：在 3.2 的二维例子里，同样的 q、k 放在位置 5 和 2，点积是 1.0821；放在 5 和 4，点积是 1.0679。如果把它们放在位置 7 和 4，点积是多少？
- [x] 1.0821
- [ ] 1.0679
- [ ] 无法确定，位置变了点积就会变
- [ ] 0，因为距离超过了旋转周期
> 正确：RoPE 把 q 转 `m*θ`、k 转 `n*θ`，两者夹角只多出 `(m-n)*θ`。7 和 4 的距离是 3，和 5、2 一样，所以点积相同。
> 错项：1.0679 对应的是距离 1；RoPE 的设计目标正是"位置的影响只和距离有关"，和绝对位置无关；旋转是周期性的，不会让点积变成 0。
```

---

## 第四部分 MiniMind 的 Attention

### 4.1 GQA 回顾

MiniMind 有 8 个 q 头，k 和 v 只有 4 个头，每两个 q 头共用一组 k、v，这叫 GQA（Grouped-Query Attention，分组查询注意力）。它介于 MHA（每个 q 头一组 kv）和 MQA（所有 q 头共用一组 kv）之间：省缓存，又比 MQA 掉点少。原理的完整推导见 [[05 Learning/03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA 笔记]]。

- 落到代码上，q 的投影是 768 到 768，k 和 v 只要 768 到 384：`q_proj = Linear(768, 768)`；`k_proj = Linear(768, 384)`；`v_proj = Linear(768, 384)`。
- 算注意力之前，`repeat_kv` 把 4 组 k、v 各复制一份，凑成 8 组，和 q 一一对上：`(1, T, 4, 96)` → `repeat_kv` → `(1, T, 8, 96)`，复制出的两份完全相同。
- 复制只发生在计算时，缓存里只放 4 组。每个 token 每层的缓存从 1536 个数（MHA）降到 768 个（GQA）。

### 4.2 QK-Norm

q 和 k 投影完、加 RoPE 之前，MiniMind 对每个头再做一次 RMSNorm。这是 Qwen3 的做法，叫 QK-Norm。流程是 `q_proj → q_norm → RoPE`；`k_proj → k_norm → RoPE`。

训练中投影权重会变大，q、k 跟着变大，点积涨得更快。用随机权重试一下：

| q、k 投影放大倍数 | 最大分数 | 最大概率 | 加 QK-Norm 后最大分数 | 加 QK-Norm 后最大概率 |
|---|---|---|---|---|
| ×1 | 3.2 | 0.257 | 2.86 | 0.262 |
| ×4 | 50.8 | 0.931 | 2.86 | 0.262 |
| ×16 | 812.1 | 0.999 | 2.86 | 0.262 |

- 不加 QK-Norm 时，softmax 被推成几乎只看一个 token，注意力分布从平缓变成一根尖柱。
- softmax 饱和以后梯度很小，训练容易不稳定。
- 加上 QK-Norm，不管放大多少倍，最大分数都停在 2.86，最大概率都是 0.26。
- 代价很小：`self.q_norm = RMSNorm(head_dim)`、`self.k_norm = RMSNorm(head_dim)`，各只有 96 个参数，所有头共用。

### 4.3 因果 mask 与 SDPA

训练时整句话一起送进模型，位置 t 却只能看见自己和前面的 token，否则就是偷看答案。

- 做法是在 softmax 之前，把分数矩阵的右上角（对角线以上）全部设成 $-\infty$。
- $-\infty$ 经过 softmax 变成 0，每一行只在左下角分配注意力。以 4×4 为例，softmax 后第一行是 `[1.0, 0, 0, 0]`，第二行是 `[0.44, 0.56, 0, 0]`……
- 改动最后一个 token：不加 mask，前面所有位置的输出都变了（True）；加了 mask，前面一个都不变（False）。
- 这几行手写代码，PyTorch 有现成的 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`，结果一致（`allclose` 为 True）。
- 在 GPU 上它会自动用 FlashAttention 这类融合实现，MiniMind 训练时走的就是这条路（官方代码中的 `if self.flash ...` 分支）。融合实现分块计算、不把 `T × T` 的分数矩阵写回显存，结果和手写版一致，内部原理见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention]]。

### 4.4 KV cache

生成时每一步只多一个新 token。前面 token 的 k、v 上一步已经算过，而且不会再变。

- 所以把它们存起来，新 token 只算自己的 q、k、v，再和缓存拼在一起：`k = torch.cat([past_k, k], dim=1)`；`v = torch.cat([past_v, v], dim=1)`。这就是 KV cache。
- 验证一下：六个 token 一起算，和先算五个、再带着缓存算第六个，第六个位置的输出一致（`allclose` 为 True）。
- 代价是显存：每个 token 存 8 层，bf16 下 12 KB，3.2 万个 token 就是 12 KB × 32768 = 384 MB。
- 这些拼起来，就是 MiniMind 的 `class Attention`，和官方实现对照，输出一致（`allclose_official` 为 True）。

```quiz
单选：MiniMind 用 GQA 时每个 token 的 KV cache 是 12 KB（8 层、4 个 kv 头、head_dim 96、bf16）。如果改成普通 MHA，k、v 也用 8 个头，每个 token 的 KV cache 是多少？
- [ ] 6 KB
- [ ] 12 KB，KV 头数只影响计算，不影响缓存
- [x] 24 KB
- [ ] 48 KB
> 正确：每层每 token 存 `2 × 8 × 96 = 1536` 个数，8 层、每个数 2 字节，共 `1536 × 8 × 2 = 24576` 字节，即 24 KB，是 GQA 的两倍。
> 错项：缓存大小和 KV 头数成正比，头数翻倍缓存就翻倍；`repeat_kv` 的复制只发生在计算时，缓存里只放 4 组，所以 GQA 才是 12 KB。48 KB 是又多乘了一个 2，比如把 bf16 当成 4 字节。
```

---

## 第五部分 SwiGLU 前馈层

注意力让 token 之间交换信息。交换完，每个 token 还要各自过一个前馈层（FFN）。

### 5.1 前馈层与 SiLU

- 前馈层对每个位置单独计算，不看其他 token：先把 768 维升到更高维，过一个非线性函数，再降回 768（768 → 2432 → 768）。
- 一个块里，前馈层有 5,603,328 个参数（约 560 万），是注意力（1,769,664）的 3 倍多。
- 中间那个非线性函数不能少。没有它，升维再降维只是两个矩阵相乘，$W_2(W_1x) = (W_2W_1)x$，合起来还是一个线性变换。
- 原版 Transformer 用 ReLU，负数全部变成 0。MiniMind 用 SiLU，等于 $x\cdot\text{sigmoid}(x)$。
- SiLU 在正数这边接近 $x$：`silu(4) = 3.93`、`silu(1) = 0.73`；负数这边慢慢趋于 0：`silu(-1) = -0.27`、`silu(-4) = -0.07`，最低只到 -0.28 左右。
- 它处处光滑，0 附近也有梯度，切线连续变化，不像 ReLU 在 0 处有一个折角。

### 5.2 SwiGLU

SwiGLU 有三个矩阵：gate、up、down。$x$ 分成两路：`gate_proj` 之后过 SiLU，`up_proj` 不过；两者逐元素相乘，再用 `down_proj` 降回去：

$$\text{FFN}(x)=W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x\big)$$

名字的来历：GLU（Gated Linear Unit）是"一路线性 × 另一路过门函数"，门函数用 sigmoid 叫 GLU，用 Swish（即 SiLU）就叫 SwiGLU。和"升维 → 激活 → 降维"相比，它多了一路逐元素乘法，表达的是"这一维放行多少由输入自己决定"。

- gate 这一路像一排旋钮（2432 个），根据输入决定 up 的每一维放行多少。
- 随便给一组随机输入，就有 13.6% 的门值接近 0（$|g| < 0.05$），对应的维度几乎被关掉。
- Shazeer 2020 年的论文 *GLU Variants Improve Transformer* 比较了多种门控前馈层，SwiGLU 的效果比 ReLU 版好，Llama 和 Qwen 都沿用了它。

中间维度怎么定：

- 多了一个矩阵，中间维度要相应调小。经典前馈层是 4 倍，768 → 3072 → 768，两个矩阵共 4,718,592 个参数（约 472 万）。
- 三个矩阵要保持同样的参数量，中间维度取 8/3 倍，也就是 2048，参数同样是 4,718,592。
- MiniMind 取的是 768 × π = 2412.7，再向上取到 64 的倍数，得到 2432，约 3.17 倍。代码：`math.ceil(hidden_size * math.pi / 64) * 64` → 2432。
- 取 64 的倍数是为了让矩阵形状对 GPU 更友好。这样前馈层是 5,603,328 个参数，比 8/3 的取法（4,718,592）多了 19%。
- 代码只有三行，核心是 `down_proj(silu(gate_proj(x)) * up_proj(x))`，和官方的 `FeedForward` 对照，输出一致。

```quiz
单选：经典前馈层的中间维度是 4 倍（768 → 3072），而 SwiGLU 常取约 8/3 倍（2048）。为什么要调小？
- [ ] 因为 SiLU 比 ReLU 计算量大，要靠缩小维度来补偿
- [x] SwiGLU 有 gate、up、down 三个矩阵，经典 FFN 只有两个；取 8/3 倍时三个矩阵的总参数量和 4 倍的两矩阵 FFN 相同
- [ ] 中间维度越小效果越好，8/3 是实验得出的最优值
- [ ] 为了让中间维度成为 64 的倍数
> 正确：`2 × 768 × 3072 = 3 × 768 × 2048 = 4,718,592`，多一个矩阵就把中间维度调小，保持参数量不变。
> 错项：调小维度和激活函数的计算量无关；不是"越小越好"，MiniMind 实际取了更大的 2432（约 3.17 倍）；64 的倍数是 MiniMind 在 `768 × π` 基础上再取整的原因，与 8/3 的来源无关。
```

---

## 第六部分 组装成完整模型

把 RMSNorm、RoPE、注意力和前馈层拼成一个能直接加载官方权重的模型。

### 6.1 拼装

- 一个 Block：先 RMSNorm 再注意力，加回残差；再 RMSNorm 再前馈层，再加回残差。`class Block` 的 forward 就两行：`h = x + attn(norm(x))`；`h + mlp(norm(h))`。
- 整个模型：embedding 查表，穿过 8 个 Block，再过一个 RMSNorm，最后接 lm_head——就是第一部分的完整流程图，这次每个方框里都有代码。
- RoPE 的 cos、sin 表在初始化时算好，存成 buffer：`register_buffer("freqs_cos", cos, persistent=False)`。它不是参数，不参与训练，也不存进权重文件。
- 前向时按位置切出要用的那几行；有 KV cache 时，从已经缓存的长度往后切（起点 `start = 已缓存长度`）。
- 变量名都和官方一致，比如 `q_proj`、`gate_proj`、`input_layernorm`，这样官方权重可以直接加载。
- loss 就是第一部分说的错开一位：位置 t 的 logits 对位置 t+1 的答案，label 是 -100 的位置跳过：`cross_entropy(logits[:, :-1], labels[:, 1:], ignore_index=-100)`。

### 6.2 参数在哪

- 数一下参数：`sum(p.numel() for p in model.parameters())` → 63,912,192，和官方说的约 64M 对得上。
- embedding 占 4,915,200（约 491 万），是 6400 × 768。
- lm_head 也是 6400 × 768，但它和 embedding 共用同一块权重（`self.model.embed_tokens.weight = self.lm_head.weight`），不另外占参数。
- 不共享的话，总数会变成 68,827,392（约 6883 万），多出接近 8%。
- 为什么能共享（weight tying）：embedding 把 token 映射成向量，lm_head 用同一组向量和隐状态做点积打分，"向量越像，越可能是下一个 token"，两件事用的是同一套 token 表示。小模型里词表矩阵占比大，共享能省下可观的参数；大模型（如 Llama）里占比小，常常不共享。
- 剩下约 5900 万在 8 个 Block 里，每块约 737 万：注意力 1,769,664，前馈层 5,603,328，两个 RMSNorm 只有 1,536 个。
- 整个模型 70.1% 的参数在前馈层，注意力占 22.2%，embedding 占 7.7%。
- 用 bf16 存，模型是 121.9 MB（约 122 MB）。

### 6.3 和官方对齐

- 用我们的代码建一个模型，把它的 91 个权重张量加载进官方的 `MiniMindForCausalLM`，用 strict 模式，一个不多一个不少：`official.load_state_dict(mine.state_dict(), strict=True)`。
- 输入第一部分那句话，两边的 logits 最大只差 3.6×10⁻⁶（`max_abs_diff = 3.6e-06`），是浮点误差，`logits_allclose` 为 True。
- loss 也一样，都是 9.2557。
- 从这里开始，训练和生成都用我们自己写的模型。

---

## 第七部分 Pretrain 预训练

随机初始化的模型 loss 是 ln 6400，等于瞎猜。预训练让它读大量文本，学会接着往下写。README 给的预训练数据是 `pretrain_t2t_mini.jsonl`（1.2GB）和完整版 `pretrain_t2t.jsonl`（10GB）。

### 7.1 数据与 labels

- 预训练数据就是一条条纯文本（jsonl 文件，每行形如 `{"text": "..."}`），没有问题和答案，目标只有预测下一个 token。
- 每段文本前面加开始符 `<|im_start|>`，后面加结束符 `<|im_end|>`，模型由此学会一段话在哪里结束。
- "猫喜欢晒太阳。"连同首尾变成 8 个 token：`<|im_start|>` / 猫 / 喜欢 / 晒₁ / 晒₂ / 太阳 / 。 / `<|im_end|>`。"晒"不常见，被拆成了两个字节级的 token。
- 一个 batch 里的句子要一样长，短的用 pad 补齐（这里在后面补 4 个 `<|endoftext|>`，编号 0）。
- labels 是输入复制一份，再把 pad 的位置改成 -100。交叉熵遇到 -100 直接跳过，补齐的部分不算 loss：
  - `input_ids = [1, 3583, 3045, 622, 276, 3433, 302, 2, 0, 0, 0, 0]`
  - `labels` 相同，只是末尾四个变成 -100。
- 错开一位不在数据里做，放到模型算 loss 时再做（即上一部分的 `cross_entropy(logits[:, :-1], labels[:, 1:])`）。

### 7.2 训练循环

一次更新分四步：forward 算 loss → backward 求梯度 → clip 裁剪梯度 → optimizer step 更新参数。

- backward 只把梯度写进每个参数的 `.grad`，真正修改参数的是 `optimizer.step()`。
- 更新完要清空梯度（`optimizer.zero_grad(set_to_none=True)`），不然下一次 backward 会累加到旧梯度上。
- 梯度累积正是利用这一点：连续 8 个 batch 只 backward 不更新，梯度加在一起，第 8 个之后再更新一次。
- 每个 batch 的 loss 先除以 8（`loss = loss / accumulation_steps`），加起来就是平均值。
- 官方默认 batch 32、累积 8 步、每条 340 个 token，一次更新最多看 32 × 8 × 340 = 87,040 个 token。
- 梯度裁剪把梯度的总范数限制在 1 以内（`clip_grad_norm_(params, 1.0)`），防止某一步特别大，把参数推得太远。做法：把所有参数的梯度拼成一个大向量 $g$，若 $\lVert g\rVert_2>c$，就整体乘以 $c/\lVert g\rVert_2$。方向不变，只缩长度。
- 优化器用 AdamW，学习率从 5×10⁻⁴ 开始，按余弦曲线降到它的十分之一：5.0e-4 → 4.3e-4 → 2.8e-4 → 1.2e-4 → 5.0e-5（代码中的 `get_lr`）。这几个点对应 $\text{lr}_t=\text{lr}\cdot\big(0.1+0.45\,(1+\cos(\pi t/T))\big)$ 在 $t/T=0,\tfrac14,\tfrac12,\tfrac34,1$ 处的值：开头大步走，结尾小步精调。
- AdamW 的机制：对每个参数维护梯度的指数滑动平均 $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ 和梯度平方的滑动平均 $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$，做偏差修正 $\hat m_t=m_t/(1-\beta_1^t)$、$\hat v_t=v_t/(1-\beta_2^t)$ 后更新 $\theta\leftarrow\theta-\eta\big(\hat m_t/(\sqrt{\hat v_t}+\epsilon)+\lambda\theta\big)$。除以 $\sqrt{\hat v_t}$ 让每个参数的步长自适应（梯度一直很大的维度步子变小）；"W"指权重衰减 $\lambda\theta$ 直接加在更新上，而不是加进梯度后再被 $\sqrt{\hat v_t}$ 缩放。
- 训练用 bf16 混合精度（`torch.cuda.amp.autocast(dtype=torch.bfloat16)`），矩阵乘法用 16 位算，更快，激活值也更省显存。bf16 和 fp32 一样有 8 位指数，数值范围相同，只是尾数精度低（7 位），所以不像 fp16 那样容易上溢 / 下溢，一般不需要 loss scaling；精度敏感的步骤（如 RMSNorm 里的平方求均值）仍转回 float32 算。

### 7.3 跑一遍

- 在笔记本 CPU 上跑一个缩小版：hidden 128、2 层，1,262,272 个参数（约 126 万），数据是手写的 8 句话（猫喜欢晒太阳… / 狗喜欢在公园里跑步… / 北京是中国的首都… 等）。
- 训练 200 步。训练 loss：7.288 → 1.104 → 0.214 → 0.213 → 0.213，即第 1 步 7.29，第 10 步 1.10，第 50 步降到 0.21。
- 给它开头"猫喜欢"，它接出"晒太阳，也喜欢睡觉"；给"北京"，它接出"是中国的首都"。
- 再看一句没训练过的话："小鸟喜欢在树上唱歌"（heldout）。它的 loss 是 8.225 → 6.867 → 10.93 → 11.32 → 11.44：先降到 6.87，然后一路升到 11.44。
- 训练集越学越好，没见过的句子越来越差，这是过拟合：只有 8 句话，它就背了下来。"小鸟喜欢"的生成结果是乱码。
- 所以训练 loss 下降只能说明代码链路是通的，不能说明学会了语言。能不能泛化，要看没参与训练的数据。
- 真实的预训练语料多得多，模型背不下来，只能去学语言里的规律。

```quiz
多选：关于 MiniMind 的预训练循环和缩小版实验，下面哪些说法正确？
- [x] 梯度累积 8 步时，每个 batch 的 loss 先除以 8，8 次 backward 的梯度加起来就是平均梯度
- [ ] `loss.backward()` 会直接修改参数，`optimizer.step()` 只是记录日志
- [x] pad 位置的 label 设成 -100，交叉熵会跳过它们，补齐的部分不算 loss
- [ ] 训练 loss 从 7.29 降到 0.21，说明模型已经学会了中文
- [x] 没训练过的句子 loss 先降后升到 11.44，是过拟合的信号
> 正确：梯度累积利用了"梯度默认累加"；-100 是 `ignore_index`；heldout loss 上升说明模型在背训练集。
> 错项：backward 只把梯度写进 `.grad`，真正修改参数的是 `optimizer.step()`；只有 8 句话，训练 loss 下降只能说明代码链路是通的，模型其实是背下了这 8 句。
```

---

## 第八部分 SFT 指令微调

预训练完的模型只会续写。问它"猫喜欢做什么？"，上一部分的小模型接了一句"早上喝一杯水对身体好。"。SFT（Supervised Fine-Tuning，监督微调）用问答数据教它回答。README 给的数据是 `sft_t2t_mini.jsonl`（1.6GB）和 `sft_t2t.jsonl`（14GB）。

### 8.1 聊天模板

- 模型只能读一串 token，所以对话要先拼成一段带标记的文本，这个格式叫 chat template。
- 每条消息用 `<|im_start|>` 开头，接着写角色 user 或 assistant，换行写内容，最后用 `<|im_end|>` 结束。例如（⏎ 表示换行）：`<|im_start|>user⏎猫喜欢做什么？<|im_end|>⏎<|im_start|>assistant⏎猫喜欢晒太阳和睡觉。<|im_end|>⏎`
- 这个格式和 Qwen 的一样，模板写在 `tokenizer_config.json` 里，用 `tok.apply_chat_template(conv, tokenize=False)` 生成。
- 生成时（`add_generation_prompt=True`），模板只拼到 `<|im_start|>assistant⏎`，后面空着，留给模型往下写。
- MiniMind 的模板还会在回答前放一对空的 think 标签（`<think>⏎⏎</think>`）。训练时官方以 80% 的概率去掉它（代码 `post_processing_chat`），这里先全部去掉。

### 8.2 只让回答算 loss

- 用户的问题不需要模型学着说，要学的是回答。
- 所以 SFT 的 labels 先全部设成 -100，再找到每一段 `<|im_start|>assistant⏎`，把后面直到 `<|im_end|>⏎` 的 token 打开。代码 `sft_labels` 中，起始序列 `bos_seq = [1, 1388, 570, 811, 234]`，结束序列 `eos_seq = [2, 234]`。
- 这个例子一共 28 个 token，前 16 个的 label 是 -100，只有后 12 个参与 loss：回答的 10 个，加上结尾的 `<|im_end|>` 和换行。
- 结束符也要学，模型才知道答完就停。
- 我们写的 `sft_labels` 和官方的 `generate_labels` 逐位一致（`labels_match_official` 为 True）。
- loss 函数和预训练完全一样，变的只是 labels。
- 官方 SFT 从预训练权重开始（`from_weight = pretrain`），学习率 1×10⁻⁵，比预训练的 5×10⁻⁴ 小 50 倍。

### 8.3 跑一遍

- 接着上一部分的小模型，用 4 组问答训练 100 步，loss 从 2.844 降到 0.004。
- 再问"猫喜欢做什么？"，它回答"猫喜欢晒太阳和睡觉。"，后面输出 `<|im_end|>`，停了下来。
- 训练过的 4 个问题都答对了。
- 换一个没见过的问题："狗喜欢做什么？"，它还是回答"猫喜欢晒太阳和睡觉。"。
- 它学会了"问、答、停"的格式，内容却是背下来的。真实的 SFT 要靠大量不同的对话，才能学会通用的回答方式。

```quiz
单选：做 SFT 时，如果把每段回答末尾 `<|im_end|>` 的 label 也设成 -100（只让回答正文算 loss），最可能出现什么问题？
- [ ] 模型会开始复述用户的问题
- [x] 模型学不会在答完时输出结束符，回答停不下来，一直写到长度上限
- [ ] loss 会变成负数
- [ ] 没有影响，生成时遇到 `max_new_tokens` 自然会停
> 正确：结束符也要学，模型才知道答完就停。正文的 SFT labels 特意把结尾的 `<|im_end|>` 和换行也打开了。
> 错项：用户问题本来就是 -100，不影响这一点；-100 只是被跳过，loss 不会变成负数；靠 `max_new_tokens` 截断只是兜底，回答会带着大量多余内容，这正是"停不下来"的表现。
```

---

## 第九部分 Generate 生成

前面每次生成，都是挑分数最高的 token。这样同一个问题永远只有同一个回答。

### 9.1 解码循环

- 生成是一个循环：前向一次，取最后一个位置的 logits（`logits[-1]`），选出一个 token，接到输入后面，再前向一次。
- 选到结束符 `<|im_end|>`（`next == eos`），或者长度到了上限（`max_new_tokens`），就停下来。
- 只用最后一个位置，因为只有它在预测还没出现的 token。
- 每次都选分数最高的（`next = logits[-1].argmax()`），叫贪心解码。结果稳定，但没有变化，也容易重复。
- 官方 generate 默认用采样：按概率随机抽一个 token，`torch.multinomial(torch.softmax(logits, -1), 1)`。

### 9.2 温度、top-k、top-p

举个例子，"今天天气"后面有 6 个候选词，分数手工设定（真实模型靠训练）：很好 3.0 / 不错 2.6 / 晴朗 2.2 / 很热 1.2 / 下雨 0.6 / 糟糕 0.0。

温度 $T$ 的做法是先把 logits 除以 $T$，再做 softmax：$p = \text{softmax}(\text{logits}/T)$。

| 温度 | 很好 | 不错 | 晴朗 | 很热 | 下雨 | 糟糕 |
|---|---|---|---|---|---|---|
| T = 0.5 | 0.59 | 0.27 | 0.12 | 0.02 | 0.01 | 0.00 |
| T = 1 | 0.41 | 0.28 | 0.19 | 0.07 | 0.04 | 0.02 |
| T = 2 | 0.29 | 0.24 | 0.20 | 0.12 | 0.09 | 0.07 |

- $T = 1$，"很好"的概率是 0.41。$T = 0.5$，分数差距被放大，"很好"涨到 0.59。
- $T = 2$，差距缩小，"很好"降到 0.29，排最后的"糟糕"也有 0.065。
- 各抽 10 次：$T = 0.5$ 时一半是"很好"（很好 ×5、不错 ×3、晴朗 ×2）；$T = 2$ 时，"很热"也被抽到了（不错 ×5、很好 ×2、晴朗 ×2、很热 ×1）。
- top-k 只保留分数最高的 k 个。k = 3 时，剩下三个重新归一化，变成 0.47、0.32、0.21。
- top-p 把概率从高到低累加，加到超过 p 就停，只在这些 token 里抽。
- p 取 0.85：$T = 0.5$ 时只剩 2 个候选，$T = 1$ 时 3 个，$T = 2$ 时 5 个。分布越平，留下的候选越多。
- MiniMind 默认温度 0.85、top-k 50、top-p 0.85，三个一起用：`generate(temperature=0.85, top_k=50, top_p=0.85)`。

### 9.3 KV cache 提速

- 不带缓存，每生成一个 token，都要把整句话从头算一遍。
- 提示有 8 个 token，再生成 128 个，不带缓存一共要算 9,152 个位置，带缓存只要 135 个。
- 在 CPU 上用 64M 的模型实测，生成 128 个 token，从 17.6 秒降到 5.29 秒，快了 3.3 倍。
- 两种方式生成的 token 完全一样（`same_output` 为 True），缓存只省计算，不改结果。
- 不带缓存时，要算的位置数随长度平方增长（$n^2$）；带缓存只随长度线性增长（$n$），句子越长差距越大。

```quiz
多选：关于生成时的采样与 KV cache，下面哪些说法正确？
- [x] 温度 T < 1 会放大分数差距，让分布更尖；T > 1 让分布更平
- [x] p 固定为 0.85 时，分布越平，top-p 留下的候选越多（例子里 T=0.5 剩 2 个，T=2 剩 5 个）
- [ ] 贪心解码每次选概率最高的 token，所以同一个问题会得到多样的回答
- [x] 开不开 KV cache，生成的 token 完全一样，缓存只省计算
- [ ] 提示 8 个 token、再生成 128 个时，带 KV cache 和不带要算的位置数差不多
> 正确：温度改变分布的尖锐程度；top-p 按累计概率截断，分布越平需要越多 token 才能凑够 0.85；KV cache 只是复用已算过的 k、v。
> 错项：贪心解码结果是确定的，同一问题永远同一个回答；不带缓存要算 `8 + 9 + ... + 135 = 9152` 个位置，带缓存只要 135 个，差距随长度平方拉大。
```

---

## 延伸 MoE、LoRA、DPO、GRPO

MiniMind 仓库在 SFT 之后还有 LoRA（`train_lora.py`）、DPO（`train_dpo.py`）、PPO / GRPO（`train_ppo.py`、`train_grpo.py`）、白盒蒸馏（`train_distillation.py`）等脚本，以及 MoE 版本的模型。这些不在第一季的手写范围内，下面只讲机制；MiniMind 的具体数字只写 README 里明确给出的。更多资源见 [[05 Learning/03 AI & LLM/LLM 训练全链路学习清单 · 林恩推荐|LLM 训练全链路资源导读]]。

### MoE 混合专家

- **是什么**：把一个前馈层换成 $N$ 个并列的前馈层（专家）加一个路由器。每个 token 只送进其中 $k$ 个专家。
- **为什么**：参数量（容量）可以涨 $N$ 倍，而每个 token 的计算量只按 $k$ 个专家算。README 里 minimind-3-moe 是 4 个专家、top-1 路由，总参数 198M、每个 token 激活约 64M（写作 198M-A64M），和稠密版 64M 的计算量相当。
- **怎么工作**：路由器是一个线性层，给每个专家打分 $s=W_rx$，softmax 得到 $p$；取最大的 $k$ 个，输出 $\sum_{i\in\text{topk}}p_i\,E_i(x)$。
- **坑**：
  - 路由会"偏科"：少数专家被选得越来越多、越学越好，其余专家闲置。常见对策是加负载均衡辅助损失（例如 Switch Transformer 用 $N\sum_i f_iP_i$，$f_i$ 是分到专家 $i$ 的 token 比例，$P_i$ 是路由给它的平均概率，均匀时最小）。
  - 省的是计算，不是显存：推理时所有专家的权重都要加载。

### LoRA 低秩适配

- **是什么**：冻结原权重 $W$（$d_{out}\times d_{in}$），只训练两个小矩阵 $B$（$d_{out}\times r$）和 $A$（$r\times d_{in}$），前向变成 $Wx+\frac{\alpha}{r}BAx$，$r\ll d$。
- **为什么**：微调带来的权重变化 $\Delta W$ 通常可以用低秩矩阵很好地近似。只训 $A$、$B$，可训练参数和优化器状态都大幅减少，一份基座可以挂多个任务各自的 LoRA。
- **怎么工作**：$B$ 初始化为 0，所以训练开始时 $BA=0$，模型和原模型完全一样；训完可以把 $\frac{\alpha}{r}BA$ 加回 $W$，推理没有额外开销（MiniMind 用 `scripts/convert_model.py` 合并）。
- **例子**：768 × 768 的投影矩阵有 589,824 个参数；$r=8$ 时 $A$、$B$ 共 $2\times768\times8=12{,}288$ 个，约 2.1%。

```python
import torch, torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)          # 原权重冻结
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # 置 0：初始等于原模型
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

base = nn.Linear(768, 768, bias=False)
m = LoRALinear(base)
x = torch.randn(2, 768)
torch.allclose(m(x), base(x))                                       # True
sum(p.numel() for p in m.parameters() if p.requires_grad)          # 12288
```

- **坑**：$A$、$B$ 不能都初始化为 0（梯度互相依赖，都会一直是 0）；$r$ 太小表达不了任务需要的变化。

```quiz
单选：LoRA 把 `B` 初始化为 0、`A` 随机初始化。这样做的主要目的是什么？
- [ ] 让 A 和 B 的梯度都为 0，训练更稳定
- [x] 训练开始时 `BA = 0`，模型输出和原模型完全一样，从原模型出发微调
- [ ] 让 LoRA 的参数量变成 0
- [ ] 让训练完的 LoRA 不能合并回原权重
> 正确：`B = 0` 保证一开始增量为 0；A 随机，所以 B 的梯度不为 0，训练能启动。
> 错项：若 A、B 都为 0，两者的梯度都为 0，永远训不动；参数量由 r 决定，和初始值无关；合并是 `W + scale * B @ A`，和初始化无关。
```

### DPO 直接偏好优化

- **是什么**：用"同一个问题的好回答 $y_w$ / 差回答 $y_l$"数据直接优化模型，不训练奖励模型、不跑强化学习。MiniMind 的数据是 `dpo.jsonl`（README：约 53MB，采样自 DPO-En-Zh-20k）。
- **为什么**：RLHF（先训奖励模型，再用 PPO 优化）流程长、不稳定。DPO 论文证明，在"奖励最大化 + 不偏离参考模型太远（KL 约束）"的目标下，最优策略和奖励之间有闭式关系，于是可以直接在偏好对上写出一个分类式的损失。
- **怎么工作**：参考模型 $\pi_{\text{ref}}$ 是冻结的 SFT 模型，$\pi_\theta$ 从它初始化：

$$\mathcal L=-\log\sigma\Big(\beta\big[(\log\pi_\theta(y_w|x)-\log\pi_{\text{ref}}(y_w|x))-(\log\pi_\theta(y_l|x)-\log\pi_{\text{ref}}(y_l|x))\big]\Big)$$

  即让好回答相对参考模型的对数概率涨得比差回答多。$\beta$ 控制能偏离参考模型多远（README 没给 MiniMind 的取值）。$\log\pi(y|x)$ 是回答部分每个 token 对数概率之和，和 SFT 一样只算回答。

```python
import torch.nn.functional as F

def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    # 参数都是"回答部分 token 对数概率之和"
    margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()
# 刚开始 pi == ref，margin = 0，loss = ln 2 ≈ 0.693；
# 好回答相对涨 2、差回答相对跌 2（margin = 4，beta = 0.1）时 loss ≈ 0.513
```

- **坑**：loss 下降可能只是差回答的概率被压得更低，好回答的概率并没有涨；$\beta$ 太小时模型可能偏离参考模型太远。

```quiz
单选：DPO 训练第一步，策略模型 `π_θ` 和参考模型 `π_ref` 完全相同。此时 DPO loss 是多少？
- [ ] 0
- [x] `ln 2`，约 0.693
- [ ] 无穷大
- [ ] 取决于 β 的取值
> 正确：两者相同时 margin 为 0，`-log σ(0) = -log 0.5 = ln 2`，与 β 无关。
> 错项：loss 为 0 需要 margin 趋于正无穷；σ(0) = 0.5 不会让 log 发散；β 乘的是 0，所以不影响初始值。
```

### GRPO 组相对策略优化

- **是什么**：一种强化学习后训练方法。对每个问题采样一组 $G$ 个回答，用奖励打分，用组内相对好坏当作优势（advantage）更新模型。
- **为什么**：PPO 需要一个和策略同样大的价值网络来估计基线；GRPO 用同一问题下其他回答的平均奖励当基线，省掉价值网络。
- **怎么工作**：
  1. 对问题 $x$ 采样 $y_1\dots y_G$，得到奖励 $r_1\dots r_G$（来自奖励模型或规则，如答案是否正确）。
  2. 优势 $A_i=(r_i-\text{mean}(r))/\text{std}(r)$。例：4 个回答奖励 `[1, 0, 0, 1]`，优势约 `[0.87, -0.87, -0.87, 0.87]`（用无偏标准差）。
  3. 和 PPO 一样，用新旧策略概率比 $\rho=\pi_\theta/\pi_{\text{old}}$ 乘优势，并把 $\rho$ 裁剪在 $[1-\epsilon,1+\epsilon]$ 内防止一步走太远，同时加对参考模型的 KL 惩罚。
- MiniMind 的 PPO / GRPO 用 `rlaif.jsonl` 数据，README 写明 PPO 的奖励模型是 InternLM2-1.8B-Reward；组大小、学习率等 README 没给。
- **坑**：一组回答奖励全相同（全对或全错）时 std 为 0、优势全为 0，这个问题对更新没有贡献；所以题目难度要和模型水平匹配。

```quiz
多选：关于 MoE、LoRA、DPO、GRPO，下面哪些说法正确？
- [x] minimind-3-moe 总参数 198M，但每个 token 只激活约 64M，计算量和稠密版相当
- [ ] MoE 只激活部分专家，所以推理时只需要把被选中的专家加载进显存
- [x] DPO 不需要单独训练奖励模型，直接在好/坏回答对上优化
- [x] GRPO 用同一问题下一组回答的平均奖励当基线，不需要价值网络
- [ ] LoRA 训练完后必须一直保留 A、B 两个矩阵单独计算，无法合并进原权重
> 正确：这三条分别是 MoE 的"总参数 vs 激活参数"、DPO 的免奖励模型、GRPO 的组内基线。
> 错项：每个 token 选中的专家不同，所有专家都要常驻显存；LoRA 的增量 `scale * B @ A` 和 W 同形，可以直接加回 W，推理零额外开销。
```

