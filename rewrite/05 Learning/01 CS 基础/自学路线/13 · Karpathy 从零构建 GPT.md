---
title: Karpathy · 从零构建 GPT（nanoGPT / llm.c）
description: Karpathy 系列精要：bigram 与 MLP 语言模型、micrograd、自注意力、GPT 结构、训练采样、tokenizer
type: 动手资源（非课程）
instructor: Andrej Karpathy
video: https://www.youtube.com/watch?v=kCc8FmEb1nY
nanogpt: https://github.com/karpathy/nanoGPT
llmc: https://github.com/karpathy/llm.c
blog: https://lilianweng.github.io/
stage: 五、机器学习与深度学习
updated: 2026-10-22
up: "[[00 路线总览]]"
tags:
  - LLM
  - 自学路线
---

# Karpathy · 从零构建 GPT

> **前置知识**：反向传播（[[11 · Stanford CS231n 深度学习视觉]] 的手写网络作业，或更快的 micrograd）；Python 与 PyTorch 基础。相关实践：[[05 Learning/03 AI & LLM/MiniMind · 从零训练 LLM/00 · MiniMind 学习地图|MiniMind 学习地图]]、[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|CS336 完整课程笔记]]。

> [!abstract] 要点
> - 语言模型就是「给定前文，输出下一个 token 的概率分布」；从 bigram（只看前一个字符）到 GPT，变化的只是「怎么汇总前文」。
> - 自注意力是「按内容加权的历史平均」：因果掩码保证只看过去，softmax 让每行权重和为 1。
> - GPT 块 = `x + Attn(LN(x))` 再 `x + MLP(LN(x))`；Pre-LN 让残差主干保持直通，深层才训练得稳。
> - 自己从零写一个 10M 参数的字符级 GPT，在莎士比亚文本上训练，看着它从乱码学会写台词，这个直觉是读论文换不来的。
> - 分词器决定模型看到的单位，很多「LLM 不会数字母、不会算术」的问题来自分词。

| 项目 | 内容 |
|---|---|
| 作者 | Andrej Karpathy（前 OpenAI 研究员、前 Tesla AI 总监） |
| 主线视频 | [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)（约 2 小时，边看边写约 1–2 天）｜ 配套代码 [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) |
| 系列其他视频 | micrograd（自动微分）、makemore（bigram → MLP 语言模型）、tokenizer（BPE）、Let's reproduce GPT-2 (124M) |
| 代码库 | [nanoGPT](https://github.com/karpathy/nanoGPT)（精简的训练库）、[llm.c](https://github.com/karpathy/llm.c)（纯 C/CUDA 训练，建议学完 [[07 · CMU 15-213 CSAPP 计算机系统]] 再读） |
| 建议路径 | micrograd（半天）→ ng-video-lecture（1–2 天）→ annotated-transformer（对照论文）→ nanoGPT；与 [[12 · Stanford CS224n NLP]] 并行 |

## 1. micrograd：100 行的自动微分

**是什么**：一个标量版的自动微分引擎。每个数包成 `Value` 对象，记录数值、梯度、由哪些节点经过什么运算得到。

**为什么先学它**：PyTorch 的 `loss.backward()` 做的就是这件事的张量版。Karpathy 讲得快，默认观众知道梯度怎么流。

**怎么工作**：

- **Value 节点**：封装标量 `data`、梯度 `grad`、运算符 `_op` 和前向依赖的子节点 `_prev`。
- 每种运算在创建结果节点时，定义它的 `_backward()`：把结果的梯度按局部导数分给输入。
- 调用 `backward()` 时先对计算图做**拓扑排序**，再逆序调用每个节点的 `_backward()`，保证处理一个节点时，所有依赖它的节点已经把梯度传完。

```python
class Value:
    def __init__(self, data, _children=()):
        self.data, self.grad = data, 0.0
        self._backward = lambda: None
        self._prev = set(_children)

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def _backward():
            # 用 += 是因为同一个节点可能流向多个下游，各路梯度要相加
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, seen = [], set()
        def build(v):
            if v not in seen:
                seen.add(v); [build(c) for c in v._prev]; topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):   # 逆拓扑序：下游先算完，再轮到上游
            v._backward()
```

**例子**：`a = Value(3.0)`，`y = a * a`，`y.backward()` 之后 `a.grad = 6.0`：两条路径各贡献 3，相加得 6，正好是 `d(a²)/da = 2a`。

**常见坑**：因为梯度是累加的，每个训练步开始前必须把梯度清零（PyTorch 里是 `optimizer.zero_grad()`），否则会把上一步的梯度叠上去。

```quiz
单选：micrograd 里乘法节点的反向传播写成 `a.grad += b.data * y.grad`，为什么用 `+=` 而不是 `=`？
- [x] 同一个节点可能被多个运算用到，来自每条路径的梯度都要加起来
- [ ] 为了让梯度在多个训练步之间自动累积成动量
- [ ] `+=` 比 `=` 运行更快
- [ ] 两者结果一样，只是写法习惯
> 多元链式法则：如果 `a` 同时流向多个下游节点（例如 `y = a * a`，或 `a` 同时参与两个表达式），总梯度是每条路径贡献之和。用 `=` 会让后算的路径覆盖先算的。
> 动量是优化器的事，和计算单次梯度无关；也正因为 `+=` 会累积，每个训练步开始前要把梯度清零。两种写法速度没有区别，而且结果只在节点被用一次时才相同。
```

## 2. Bigram 与 MLP 语言模型

**语言模型是什么**：给定前面的 token，输出下一个 token 的概率分布。训练目标是让真实下一个 token 的负对数概率（交叉熵）尽量小。

**Bigram**：只看前一个字符预测下一个。最简单的实现是一张 `vocab × vocab` 的表，第 i 行就是「前一个字符是 i 时，下一个字符的 logits」：

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # 一张 vocab×vocab 的表：查第 i 行就得到「上一个字符是 i」时下一个字符的 logits
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                   # (B, T, vocab)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss
```

**例子**：视频用的 tiny shakespeare 约 100 万个字符，去重后 65 个字符。随机初始化时预测接近均匀分布，初始损失应约为 `ln 65 ≈ 4.17`；bigram 训练后约 2.5，生成的文本有单词的样子，但没有意义。

**MLP 语言模型（makemore，参照 Bengio 2003）**：把前 3 个字符各查一个嵌入向量（如 10 维），拼成 30 维，经过一个隐藏层，输出下一个字符的 logits。它能利用更长的上下文，但上下文长度固定，而且每个位置用不同的权重处理，不同位置之间没有共享。

**常见坑**：bigram 生成时只用最后一个 token，GPT 却能看整个窗口，但两者生成循环的写法一样，这正是视频从 bigram 起步的原因：外层的训练和采样代码之后不用改，只替换模型。

```quiz
单选：一个词表大小为 1000 的语言模型，随机初始化后第一步的交叉熵损失约为 9.5。这说明什么？
- [ ] 模型已经学到了东西，损失很低
- [ ] 一切正常，初始损失就应该是 9.5
- [x] 初始化有问题：均匀分布的损失应约为 `ln 1000 ≈ 6.9`，9.5 说明模型一开始就很自信地猜错
- [ ] 词表太大，应该先减小词表
> 初始时模型对所有 token 应该没有偏好，正确 token 的概率约 `1/1000`，损失约 `ln 1000 ≈ 6.9`。明显更高说明初始 logits 数值太大，分布很尖，把概率集中到了错误的 token 上。常见做法是把输出层权重初始化得更小。
> 9.5 比随机猜还差，不可能是学到了东西。初始损失由词表大小决定，与词表是否「太大」无关，减小词表只是改变了基准值。
```

## 3. 自注意力：按内容加权的历史平均

**是什么**：序列中每个位置根据内容，从它之前的所有位置收集信息，加权求和。

**为什么**：bigram 只看前一个 token；最朴素的改进是「对之前所有 token 的向量取平均」。视频里用一个数学技巧实现：下三角矩阵按行归一化后乘以输入，第 t 行就是前 t 个向量的平均。

```python
T = 4
wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
# wei = [[1,0,0,0],[0.5,0.5,0,0],[0.33,0.33,0.33,0],[0.25,0.25,0.25,0.25]]
# out = wei @ x：第 t 行是 x[0..t] 的平均，且不包含未来
```

均匀平均对所有过去一视同仁。自注意力把权重变成**依赖内容**的：每个 token 发出 query（我在找什么）和 key（我有什么），两者点积高的位置分到更大权重；实际传递的是 value。

**怎么工作（一个注意力头）**：

```python
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 掩码不是参数，用 buffer 存，跟着模型一起搬到 GPU
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)        # (B, T, hs)
        wei = q @ k.transpose(-2, -1) * k.size(-1) ** -0.5          # (B, T, T)，缩放防 softmax 饱和
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # 未来位置打上 -inf
        wei = F.softmax(wei, dim=-1)
        return wei @ v
```

**多头**：并行跑 n 个头（每个 `head_size = n_embd / n`），输出拼接后再过一个线性层。不同头可以关注不同的关系。

**常见坑**：

- 掩码要填 `-inf` 而不是 0：softmax 之后 `exp(-inf) = 0`，而 `exp(0) = 1` 会让未来位置仍分到权重。
- 注意力本身不知道位置，要另加位置嵌入（视频里是一张可学习的 `block_size × n_embd` 表，加到 token 嵌入上）。
- 编码器（如 BERT）不加因果掩码，所有位置互相可见；只有自回归生成的解码器需要它。

```quiz
多选：序列长度 `T = 4` 的 causal self-attention 里，`masked_fill` 和 `softmax` 之后得到 `wei` 矩阵。哪些说法成立？
- [x] 第 0 行是 `[1, 0, 0, 0]`
- [x] 每一行的元素之和都是 1
- [x] 对角线以上（上三角）的元素全是 0
- [ ] 第 3 行只有对角线元素非零
- [ ] 每一列的元素之和都是 1
> 第 0 个 token 只能看到自己，唯一未被遮住的分数经过 softmax 后就是 1。`softmax` 沿 `dim=-1` 也就是每一行做归一化，所以每行和为 1。上三角位置被填成 `-inf`，`exp(-inf) = 0`。
> 第 3 行是最后一个 token，它能看到全部 4 个位置，通常 4 个元素都非零。归一化是按行而不是按列做的，列和没有约束。
```

## 4. GPT 结构

**是什么**：token 嵌入 + 位置嵌入 → 堆叠 N 个 Block → 最终 LayerNorm → 线性层输出词表 logits。

**一个 Block**：

```python
class Block(nn.Module):
    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # 多头自注意力：token 之间交流
        x = x + self.ffwd(self.ln2(x))   # MLP（Linear → ReLU/GELU → Linear，中间 4 倍宽）：每个 token 自己加工
        return x
```

**为什么这样设计**：

- **注意力 + MLP 交替**：注意力负责在位置之间搬运信息，MLP 负责在每个位置上计算。
- **残差连接**：`x + f(x)` 让梯度沿主干直接传回浅层；初始化时各子层贡献很小，网络近似恒等映射，容易训练。
- **LayerNorm**：对每个 token 的特征维度做标准化，稳定数值范围。

**Pre-LN vs Post-LN**：

- **Post-LN（原始 Transformer）**：$x_{l+1} = \text{LN}(x_l + \text{SubLayer}(x_l))$。LayerNorm 在残差相加之后，梯度每过一层都要穿过 LN，层数加深后浅层梯度衰减严重，容易训练崩溃，依赖学习率 warmup。
- **Pre-LN（nanoGPT / GPT-2 之后 / LLaMA）**：$x_{l+1} = x_l + \text{SubLayer}(\text{LN}(x_l))$。LN 放在子层输入端，残差主干上没有任何 LN，梯度可以直通回输入。代价是需要在最后加一个 LayerNorm。

**例子：视频最终模型的规模**。`n_embd = 384`、`n_head = 6`、`n_layer = 6`、`block_size = 256`、`dropout = 0.2`。每个 Block 的参数约 `12 × n_embd²`（注意力 Q/K/V/输出投影 4 个 `d×d`，MLP 两个 `d×4d`）：`12 × 384² ≈ 177 万`，6 层约 1062 万，加上嵌入和输出层共约 1080 万参数，在一块 GPU 上训练约十几分钟，验证损失约 1.48。

**常见坑**：参数量主要在 Block 里，随 `n_embd` 平方增长；把宽度翻倍，参数约变为 4 倍。LLaMA 等现代模型把 LayerNorm 换成 RMSNorm、位置嵌入换成 RoPE、MLP 换成 SwiGLU，整体骨架不变。

```quiz
单选：一个 GPT 有 12 层，`n_embd = 768`。按每层约 `12 × n_embd^2` 估算，Block 部分大约有多少参数？
- [ ] 约 700 万
- [ ] 约 1100 万
- [x] 约 8500 万
- [ ] 约 10 亿
> 每层 `12 × 768^2 ≈ 708 万`，12 层约 8490 万。再加上约 3900 万的 token 嵌入（`50257 × 768`），就是 GPT-2 small 的 1.24 亿参数。
> 700 万是单层的量，忘了乘层数。1100 万对应的是视频里 384 维、6 层的小模型。10 亿高估了一个数量级。
```

## 5. 训练与采样

**数据**：把整个文本编码成一个长整数序列，前 90% 训练、后 10% 验证。每个训练样本是随机位置截取的 `block_size + 1` 个 token：输入是前 `block_size` 个，目标是错开一位的后 `block_size` 个。一个长度为 T 的样本同时提供 T 个训练信号（看到 1 个预测第 2 个、看到 2 个预测第 3 个……）。

```python
def get_batch(data, block_size, batch_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])   # 目标就是输入右移一位
    return x, y
```

**训练循环**：前向得到损失 → `optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()`，优化器用 AdamW，学习率约 `3e-4`。每隔几百步在训练集和验证集上各取多个 batch 求平均损失，单个 batch 的损失噪声太大。验证损失开始上升而训练损失继续下降，就是过拟合，可以加 dropout 或提前停。

**采样**：

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, block_size, temperature=1.0):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]                 # 位置嵌入只有 block_size 个，超出就裁掉最早的
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature         # 只要最后一个位置的预测
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)  # 按概率采样，不是取最大
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
```

**观察训练过程**：训练前生成的是随机字符；损失降到 2.5 左右（bigram 水平）开始出现像单词的片段；降到 1.5 左右能写出有角色名、换行格式、像莎士比亚的台词，但语义不通。在训练前、中、后各生成一段文本对比，最能看出模型学到了什么。

**常见坑**：温度越低输出越保守、越重复，越高越随机、越容易出现乱拼的词；温度为 0 等价于贪心解码。忘了 `model.eval()` 会让 dropout 在采样时继续起作用。

## 6. Tokenizer：BPE 的细节

**是什么**：把文本切成 token 编号的程序，独立于模型单独训练。视频主线用字符级（65 个 token），GPT-2 用字节级 BPE，词表 50257。

**怎么工作（字节级 BPE，minbpe 实现）**：

1. 文本先编码成 UTF-8 字节，初始词表就是 256 个字节，任何文本都能表示，不会出现未知字符。
2. 统计相邻 token 对的出现次数，把最频繁的一对合并成新 token（编号从 256 往上）。
3. 重复直到词表达到目标大小，记录下合并顺序；编码新文本时按同样顺序应用合并。

GPT-2 在 BPE 前还用正则表达式把文本预切分成单词、数字、标点、空格等片段，合并不跨片段，避免出现「dog.」「dog!」各占一个 token。

**例子**：英文常见词通常是一个 token（且带前导空格，` the` 和 `the` 是不同 token）；一个汉字的 UTF-8 编码是 3 个字节，在以英文为主训练的分词器里，一个汉字可能占 1–3 个 token。

**为什么重要**：

- 模型看不到字符，只看到 token 编号。问「strawberry 里有几个 r」，模型看到的是几个子词块，不是 10 个字母。
- 数字被切成不规则的块（`1234` 可能是 `12` + `34`），算术更难。
- 序列长度、上下文窗口能装多少内容、API 计费都按 token 算。

**常见坑**：训练时和推理时用的分词器必须完全一致；在 RAG 应用里，切分文档的边界和 embedding 模型的分词方式会影响检索质量。

```quiz
单选：字节级 BPE 的初始词表为什么是 256 个 token？
- [x] 它从 UTF-8 字节出发，一个字节有 256 种取值，任何文本都能被表示
- [ ] 英文字母大小写加数字和标点正好是 256 个
- [ ] 256 是 GPU 计算最快的词表大小
- [ ] GPT-2 规定最多合并 256 次
> 所有文本都能编码成字节序列，从 256 个字节起步就保证不会遇到未知符号，汉字、表情符号也只是几个字节的组合。之后的合并在此基础上新增 token。
> 字母加数字和标点不到 100 个，也覆盖不了其他语言。词表大小和 GPU 效率有关（常对齐到 64 的倍数），但不是初始为 256 的原因。GPT-2 合并了约 5 万次，最终词表 50257。
```

## 7. 进阶：复现 GPT-2 (124M)

build-nanogpt 视频在主线基础上加入真实训练用到的工程技巧：

| 技巧 | 作用 |
|---|---|
| 权重绑定（输入嵌入和输出层共享矩阵） | 省掉约 3900 万参数，两者语义相近 |
| 混合精度（bf16）、`torch.compile`、FlashAttention | 提高吞吐，减少显存读写 |
| 学习率线性 warmup + 余弦衰减 | 训练初期稳定，后期收敛 |
| 梯度累积 | 显存放不下大 batch 时，多个小 batch 的梯度累加后再更新一次 |
| 梯度裁剪（范数 1.0） | 防止偶发的大梯度破坏训练 |
| 多卡数据并行（DDP） | 每卡算一部分 batch，梯度求平均 |

这些也是读 nanoGPT 和 llm.c 时要对照理解的部分；llm.c 用 C/CUDA 手写了这些步骤，适合学完系统课后作为「系统 + AI」交叉的练习。

## 动手步骤

1. 看 [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)，边看边写，从 bigram → 自注意力 → 多头 → 前馈 → 残差 + LayerNorm → 完整 GPT。
2. 在莎士比亚文本上训练，记录训练 / 验证损失曲线。
3. 训练前、中、后各生成一段文本对比。
4. 跑一遍 [nanoGPT](https://github.com/karpathy/nanoGPT)，理解它和手写版的差别。
5. 可选：换成自己的数据集重训；做消融实验，分别去掉残差、多头、位置嵌入，看损失和生成质量怎么变。

## 经典论文清单

配合 [lil'log](https://lilianweng.github.io/) 当综述读。建议先手写完 GPT 再读，反过来容易看不出重点。

- **Attention Is All You Need**：Transformer 原始论文
- **BERT**：双向编码器、掩码预训练
- **GPT 系列**（GPT-1 / 2 / 3）：自回归路线与 scaling
- **LLaMA**：开源模型的工程选择（RMSNorm、RoPE、SwiGLU）
- **MoE**（混合专家）：每个 token 只激活部分专家，参数多而计算少
- **长上下文**：位置编码外推、注意力优化

## 社区资源

视频和仓库的配对容易搞混：

| 视频 | 配套仓库 | ★ | 说明 |
|---|---|---|---|
| [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)（主线） | [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture) | 4,897 | 视频里一行行敲出来的代码 |
| Let's reproduce GPT-2 (124M) | [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) | 5,407 | 进阶版，做完主线再来 |
| — | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | 61,897 | 精简的训练库（2025-11 仍更新），手写完之后对照看 |

| 仓库 | ★ | 更新 | 说明 |
|---|---|---|---|
| [karpathy/micrograd](https://github.com/karpathy/micrograd) | 17,004 | 2026-08-03 | 100 行自动微分引擎，没做过 CS231n 反向传播作业时用它补最快 |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | 10,669 | 2024-07 | BPE 分词最小实现 |
| [harvardnlp/annotated-transformer](https://github.com/harvardnlp/annotated-transformer) | 7,419 | — | 逐行注释版 Transformer 论文（[中文版](https://github.com/mcxiaoxiao/annotated-transformer-Chinese) 101★） |

## 自测题

> [!question]- 手写 GPT 的核心模块架构是什么？为什么现代大模型普遍采用 Pre-LN 而不是原始 Transformer 的 Post-LN？
> 手写 GPT 核心包括：Token 与 Positional Embeddings 叠加 ➔ 堆叠 $N$ 个 Block（包含 Causal Masked Attention 与 MLP）➔ 终态 LayerNorm ➔ Linear Head 输出词表 Logits。原始 Post-LN 将 LayerNorm 放在残差加和之后，随着层数增加，梯度在经过多次 LN 导数反向传播时会被不断削弱，导致深层网络极难收敛且极不稳定；Pre-LN 将 LayerNorm 放在 SubLayer 的输入端，保持了残差主干道 (Residual Stream) 的纯净与直连，使得梯度能无衰减地畅通传递，因此现代 LLM 普遍采用 Pre-LN 结构。

> [!question]- Causal mask 是怎么实现的？为什么要把未来位置设为 $-\infty$ 而不是 0？
> 用下三角全 1 矩阵 `torch.tril` 标记允许看到的位置，再用 `masked_fill` 把上三角（未来位置）的注意力分数设为 $-\infty$。因为之后要过 Softmax，$e^{-\infty} = 0$，这些位置的注意力权重才会恰好为 0；如果设成 0，$e^0 = 1$，未来位置仍会分到权重。

> [!question]- micrograd 反向传播时为什么要先做拓扑排序？
> 每个节点的 `_backward()` 要用到它输出的梯度。按拓扑序的逆序调用，能保证处理某个节点时，所有依赖它的上游节点已经把梯度累加完毕。

> [!question]- Karpathy 的 "Let's build GPT" 视频配套的是哪个仓库？
> `karpathy/ng-video-lecture`。`build-nanogpt` 对应的是另一个复现 GPT-2 (124M) 的进阶视频；`nanoGPT` 是精简的生产级训练库。

> [!question]- 生成时为什么要把输入裁剪到最后 `block_size` 个 token？
> 位置嵌入表只有 `block_size` 行，超过这个长度的位置没有对应的嵌入，前向会越界报错；模型训练时也从没见过更长的上下文。

参考：Karpathy 的 [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) 视频与 [nanoGPT](https://github.com/karpathy/nanoGPT) 仓库。
