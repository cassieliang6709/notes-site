---
title: 网络变深了为什么训不动，残差和归一化怎么救场？
aliases: [训练深度网络与 CNN]
description: 从信号消失与爆炸到初始化、归一化、残差跳连、优化器与卷积网络
tags: [机器学习, 初始化, BatchNorm, ResNet, Adam, CNN]
source: Stanford CS231n, 李沐《动手学深度学习》, He et al. 2015/2016, Ioffe & Szegedy 2015, Kingma & Ba 2014
updated: 2026-12-21
---

TL;DR：网络叠到几十层后，信号每过一层都要乘一次权重，几十次连乘下来不是缩成零就是炸成天文数字，靠初始化、归一化和残差跳连稳住每层的数值和梯度，深网络才训得动。

1. 初始权重不能随便填，要按每层输入宽度成比例缩小，让信号刚进网络时不放大也不衰减；配合把负数直接清零的线性整流激活函数使用时，方差还要多乘一倍来补回被清零的一半，这叫 Kaiming 初始化。
2. 训练开始后前面层的输出分布会不断漂移，把每层激活强行拉回均值为零、方差为一的做法叫归一化。按同一批样本的每个特征列算统计量叫 BatchNorm，适合图像；让每条样本在自己的全部特征里自算统计量叫 LayerNorm，适合变长文本。
3. 数值稳住之后，把普通网络堆到五十层以上，连训练误差都会反超二十层，因为一叠非线性层很难学会原样传递输入。改成让每层只学输入和目标之间的差值，再把原输入直接加到输出上，这叫残差连接；反向求导时多出一个恒为一的支路，梯度可以绕过权重矩阵直达第一层。
4. 损失曲面在不同参数方向上陡缓相差悬殊，按历史梯度大小给每个参数单独调步长的算法叫 Adam，比全局固定步长收敛快得多。面对几十万像素的图片，让小窗口模板在全图滑动并共用同一组权重，这叫卷积，能把单层参数从千亿级压到千级。

> 前置：[[01 · 从线性回归到神经网络|从线性回归到神经网络]]

## 初始化与激活函数

[[01 · 从线性回归到神经网络|从线性回归到神经网络]] 里，一个三层小网络 200 步就学会了 XOR。2010 年前后，研究者把同样的全连接层直接叠到几十层，训练往往陷入两种极端：损失纹丝不动，或者刚走一步就炸成 `nan`。

信号从第一层传到最后一层，每过一层都要乘一次权重矩阵，问题出在几十次连乘上。拿 1000 条 512 维的随机输入穿过 10 层 512×512 线性层加激活，看第 10 层输出的标准差变化：

```python
import torch
torch.manual_seed(0)
x0 = torch.randn(1000, 512)
for name, scale in [("std=0.01", lambda n: 0.01), ("std=1", lambda n: 1.0),
                    ("Xavier 1/sqrt(n)", lambda n: n ** -0.5), ("Kaiming sqrt(2/n)", lambda n: (2 / n) ** 0.5)]:
    for act in ("tanh", "relu"):
        x = x0
        for _ in range(10):
            W = torch.randn(512, 512) * scale(512)
            x = x @ W
            x = torch.tanh(x) if act == "tanh" else torch.relu(x)
        print(f"{name:18s} {act:4s} layer10 std {x.std():.2e}")
```

```text
std=0.01           tanh layer10 std 3.34e-07
std=0.01           relu layer10 std 8.58e-09
std=1              tanh layer10 std 9.82e-01
std=1              relu layer10 std 7.56e+11
Xavier 1/sqrt(n)   tanh layer10 std 2.29e-01
Xavier 1/sqrt(n)   relu layer10 std 2.26e-02
Kaiming sqrt(2/n)  tanh layer10 std 5.53e-01
Kaiming sqrt(2/n)  relu layer10 std 7.55e-01
```

四种初始尺度给出三种截然不同的结局：

1. 权重太小（`std=0.01`）：每层都在缩小信号，10 层之后标准差掉到 $10^{-7}$ 到 $10^{-9}$，几乎归零。
2. 权重太大（`std=1`）：ReLU 网络的输出炸到 $7.56 \times 10^{11}$；tanh 网络表面上标准差是 `0.98`，实际所有激活都顶死在 ±1，导数 $1 - \tanh^2 \approx 0$，梯度同样传不回去。
3. 按宽度缩放（Xavier 与 Kaiming）：把每层方差维持在 1 左右，10 层之后信号依然清晰可见。

背后的算术只有一行。线性层的单个输出 $y_j = \sum_{i=1}^{n} W_{ji} x_i$ 是 $n$ 项之和；如果 $x_i$ 方差为 1、$W_{ji}$ 方差为 $\sigma^2$ 且彼此独立，那么 $\mathrm{Var}(y_j) = n\sigma^2$。穿过 10 层，方差就会乘上 $(n\sigma^2)^{10}$。

1. 2010 年 Glorot 与 Bengio 提出 **Xavier 初始化**：令 $\sigma^2 = 1/n$ 抵消宽度放大（原文兼顾前向与反向，取 $2 / (n_{\text{in}} + n_{\text{out}})$），适合线性或 tanh 类对称激活。
2. 2015 年何恺明等人提出 **Kaiming（He）初始化**：ReLU 把一半负输入直接清零，每层方差多掉一半，必须把权重方差补到 $\sigma^2 = 2/n$。上面输出里 ReLU 配 Kaiming 在第 10 层还能守住 `0.75`，换成 Xavier 就跌到 `0.02`，正好是连续减半 10 次的结果。

反向传播要把梯度乘上同样一串雅可比矩阵，是前向放缩的镜像。`nn.Linear` 默认使用 Kaiming 均匀分布变体，平时无需手调，但自己写自定义层或更换激活函数时必须留意初始尺度。

激活函数的演化沿着同一条矛盾推进：

1. Sigmoid：导数最大值只有 `0.25`，10 层连乘衰减到 $10^{-6}$，输出还不以 0 为中心。
2. Tanh：输出对称于 0，但数值大时两端照样饱和，导数趋近于 0。
3. ReLU：正半轴导数恒为 1，梯度不衰减、计算也便宜，成了深度网络的默认选择；缺点是学习率过大时，神经元输入可能恒落负半轴，从此输出永为 0、再也收不到梯度（称作死 ReLU）。
4. LeakyReLU、GELU 与 SiLU：在负半轴保留小斜率来避免彻底熄火，现代 Transformer 普遍采用 GELU 或 SiLU。

```quiz
单选：一个 ReLU 网络每层宽度 1024，权重用 `std = 1/sqrt(1024)` 初始化，共 30 层。前向时激活的尺度大致会怎样？
- [ ] 基本不变，因为 `std = 1/sqrt(n)` 正好保持方差
- [x] 每层大约缩小一半方差，30 层后接近消失
- [ ] 每层方差翻倍，30 层后爆炸
- [ ] 取决于输入数据，无法判断
> `1/n` 的方差能保持线性层方差，但 ReLU 把一半输入置零，每层方差再乘 1/2，30 层就是 2 的 -30 次方量级。所以 ReLU 要用 Kaiming 的 `2/n`。
> 「基本不变」忽略了 ReLU；「翻倍」是方差设成 `4/n` 才会出现的情况；输入尺度只影响起点，不改变逐层缩放的倍数。
```

## 归一化与分布稳定

好的初始化只在训练第 0 步管用。参数一旦开始更新，浅层输出分布跟着漂移，深层必须反复追着前面层的变化调整权重。2015 年 Ioffe 与 Szegedy 提出 **BatchNorm（批归一化）**：既然希望每层输入均值 0、方差 1，干脆在层间显式算出来拉回去。

面对一批激活 $x \in \mathbb{R}^{B \times C}$，BatchNorm 对每一列特征 $c$ 跨全部样本求均值 $\mu_c$ 和方差 $\sigma_c^2$，归一化后再乘可学习缩放 $\gamma_c$、加偏移 $\beta_c$：

$$\hat{x}_{bc} = \frac{x_{bc} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}},\qquad y_{bc} = \gamma_c\,\hat{x}_{bc} + \beta_c$$

$\gamma_c$ 和 $\beta_c$ 保留了把归一化撤回的能力，避免硬性拉伸削弱网络表达力。2016 年 Ba、Kiros 与 Hinton 提出 **LayerNorm（层归一化）**，只换了一个统计方向：让每条样本在自己的全部特征内部求均值与方差。

![BatchNorm 沿批次归一化 vs LayerNorm 沿单样本特征归一化对照图](../assets/ml02-bn-vs-ln.svg)

手写这两种归一化并和 PyTorch 内置层核对结果：

```python
import torch
torch.manual_seed(0)
x = torch.randn(8, 4) * 5 + 3
bn = torch.nn.BatchNorm1d(4); ln = torch.nn.LayerNorm(4)
mine_bn = (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + 1e-5)
mine_ln = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, unbiased=False, keepdim=True) + 1e-5)
print("BN diff", (bn(x) - mine_bn).abs().max().item() < 1e-5, " LN diff", (ln(x) - mine_ln).abs().max().item() < 1e-5)
print("BN per-column mean", mine_bn.mean(0).abs().max().item() < 1e-6, " LN per-row mean", mine_ln.mean(1).abs().max().item() < 1e-6)
print("running_mean after 1 batch:", [round(v, 3) for v in bn.running_mean.tolist()])
bn.eval(); one = x[:1]
print("eval mode works on batch of 1:", tuple(bn(one).shape))
```

```text
BN diff True  LN diff True
BN per-column mean True  LN per-row mean True
running_mean after 1 batch: [0.397, 0.129, 0.419, 0.269]
eval mode works on batch of 1: (1, 4)
```

BatchNorm 跨样本算统计量，带来两个工程约束：

1. 训练与推理分离：线上推理时可能只有 1 条样本，算不出批均值，所以训练期间额外维护滑动平均 `running_mean` 与 `running_var`（默认动量 `0.1`，跑 1 批后 `running_mean` 约为该批均值的 1/10）。部署前必须调 `model.eval()` 切换到滑动统计量，否则同一张图的预测结果会随同批拼进来的其他图片一起波动。
2. 小批退化：batch 太小时均值和方差的估计噪声大，收敛精度下降。

LayerNorm 让每条样本独立自算，batch 为 1 照常工作，训练与推理逻辑一致，也天然适配长度不一的文本序列。因此图像 CNN 多用 BatchNorm，RNN 与 Transformer 多用 LayerNorm；现代大模型进一步精简为不减均值、只除均方根的 RMSNorm，并前置到子层输入端（pre-norm），细节见 [[02 · Transformer 架构|Transformer 架构]]。

BatchNorm 为什么管用，原论文归因于降低「内部协变量偏移」，后续研究（Santurkar 等 2018）指出更核心的作用是把损失曲面拉得更平滑，让网络撑得住更大的学习率。

```quiz
多选：关于 BatchNorm 和 LayerNorm，哪些说法正确？
- [x] BatchNorm 在推理时使用训练期间累积的滑动平均统计量
- [x] LayerNorm 的输出不依赖同一 batch 里的其他样本
- [ ] BatchNorm 和 LayerNorm 都在 batch 维上求均值，只是 `eps` 不同
- [ ] 有了 `gamma` 和 `beta`，归一化就没有任何作用了，因为网络可以学回原分布
> BatchNorm 对每个特征跨 batch 求统计量，推理时改用 running 统计量；LayerNorm 对每个样本跨特征求统计量，与其他样本无关。
> 两者的区别在于归一化的方向不同，不是 `eps`。`gamma`/`beta` 只是保留了撤回的可能，归一化本身仍然改变了优化的几何，让训练更稳定。
```

## 残差跳连与深度退化

Kaiming 初始化加上 BatchNorm，已经能把 20 层的网络稳稳训收敛。但 2015 年何恺明团队把普通 CNN 叠到 56 层时撞上了一个反直觉现象：56 层网络的**训练误差**比 20 层还高。

这跟过拟合无关——过拟合是训练误差低、测试误差高，这里连训练集自己都拟合不好。按逻辑说，把多出来的 36 层设成原样输出的恒等映射，56 层至少该和 20 层一样强；真正卡住的是优化器，让一叠卷积加非线性从零学出恒等映射出奇地困难。

ResNet 改写了一层计算：把输入直接加到模块输出上，让模块只学目标和输入之间的差值（残差）：

$$h_{l+1} = h_l + F(h_l)$$

想变回恒等映射，只需把残差支路 $F(h_l)$ 的权重推向 0，对优化器容易得多。反向传播时局部导数变成 $\partial h_{l+1} / \partial h_l = I + \partial F / \partial h_l$，那个单位矩阵 $I$ 修出一条绕过所有权重矩阵的高速通道，让梯度从损失函数直达第 1 层。

![深层网络梯度消失 vs 残差跳连（x + F(x)）梯度直通示意图](../assets/ml02-resnet-skip.svg)

用 5 层、20 层、50 层网络实测第 1 层权重的梯度范数，对比普通堆叠、纯残差与块内前置归一化（Pre-Norm）三种结构：

```python
import torch, torch.nn as nn
torch.manual_seed(0)
def grad_norm_first(depth, residual, norm):
    layers = nn.ModuleList([nn.Linear(64, 64) for _ in range(depth)])
    norms = nn.ModuleList([nn.LayerNorm(64) for _ in range(depth)])
    for l in layers: nn.init.normal_(l.weight, std=64 ** -0.5); nn.init.zeros_(l.bias)
    x = torch.randn(32, 64)
    h = x
    for l, n in zip(layers, norms):
        f = torch.tanh(l(n(h) if norm else h))
        h = h + f if residual else f
    h.pow(2).mean().backward()
    return layers[0].weight.grad.norm().item()
for depth in (5, 20, 50):
    print(f"depth {depth:2d}  plain {grad_norm_first(depth, False, False):.2e}  "
          f"residual {grad_norm_first(depth, True, False):.2e}  residual+LN {grad_norm_first(depth, True, True):.2e}")
```

```text
depth  5  plain 5.50e-02  residual 9.49e-01  residual+LN 7.15e-01
depth 20  plain 2.61e-02  residual 6.25e+00  residual+LN 2.30e+00
depth 50  plain 1.12e-02  residual 4.98e+01  residual+LN 5.39e+00
```

三列数字把分工说得一清二楚：

1. 普通网络（`plain`）：深度拉到 50 层，第 1 层梯度一路掉到 `1.12e-02`。
2. 纯残差（`residual`）：梯度不再消失，但每层都在往主干 $h$ 上累加新项，数值随深度越滚越大，50 层时梯度涨到 `49.8`。
3. 残差加块内归一化（`residual+LN`，即 $h + F(\mathrm{LN}(h))$）：每个残差块拿到的输入尺度固定，50 层梯度被压回 `5.39`。

→ 残差主干配块内归一化，构成了从 ResNet 到 GPT 几乎所有深层网络的通用骨架。

ResNet 落到工程上还有三处常用结构设计：

1. 基本块：两个 3×3 卷积串联，用于 ResNet-18 和 ResNet-34。
2. 瓶颈块（Bottleneck）：ResNet-50 起先用 1×1 卷积降通道数、中间跑 3×3 卷积、再用 1×1 升回原通道数，大幅削减计算量。
3. 捷径投影：下采样导致输入输出通道数或高宽不一致时，在跳连分支上加一个 1×1 卷积调整形状，让两条支路能直接逐元素相加。

```quiz
单选：ResNet 论文里 56 层普通网络的**训练误差**高于 20 层。这说明什么？
- [ ] 56 层网络过拟合了，应该加正则化
- [x] 问题在优化：更深的普通网络更难被梯度下降训好
- [ ] 56 层网络的表达能力比 20 层弱
- [ ] 数据集太小，撑不起 56 层
> 过拟合表现为训练误差低、测试误差高，这里训练误差本身就更高，说明是优化困难而不是泛化问题。
> 表达能力上深网络至少能模拟浅网络（多余层取恒等），不会更弱；数据量不足同样会表现为过拟合，而不是训练误差更高。残差连接正是针对这个优化问题。
```

## 优化器演进：SGD 到 Adam

通道畅通之后，更新步幅成了下一个瓶颈。真实损失曲面在不同参数方向上的陡缓程度往往相差几十上百倍，全网共用同一个学习率会左右为难。

构造一个 $y$ 方向曲率是 $x$ 方向 50 倍的狭长峡谷 $f(x, y) = \frac{1}{2}(x^2 + 50y^2)$，实测三种优化器跑 100 步的结果：

```python
import numpy as np
# f = 0.5*(x^2 + 50 y^2): 条件数 50 的峡谷
grad = lambda p: np.array([p[0], 50 * p[1]])
f = lambda p: 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)
def run(opt, steps=100, lr=0.035):
    p = np.array([10.0, 1.0]); v = np.zeros(2); m = np.zeros(2); s = np.zeros(2)
    for t in range(1, steps + 1):
        g = grad(p)
        if opt == "sgd": p = p - lr * g
        elif opt == "momentum": v = 0.9 * v + g; p = p - 0.035 * v
        elif opt == "adam":
            m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g * g
            mh = m / (1 - 0.9 ** t); sh = s / (1 - 0.999 ** t)
            p = p - 0.5 * mh / (np.sqrt(sh) + 1e-8)
    return f(p), p
for o in ("sgd", "momentum", "adam"):
    val, p = run(o); print(f"{o:8s} f={val:.2e}  x={p[0]:+.3f} y={p[1]:+.4f}")
print(f"sgd lr=0.041: f={run('sgd', lr=0.041)[0]:.2e}")
```

```text
sgd      f=4.02e-02  x=+0.284 y=+0.0000
momentum f=1.45e-03  x=+0.045 y=+0.0042
adam     f=1.36e-03  x=-0.042 y=-0.0043
sgd lr=0.041: f=4.32e+05
```

三种方法沿着不同思路破解峡谷地形：

1. SGD：学习率上限被最陡的 $y$ 方向锁死（稳定条件 $\eta < 2 / 50 = 0.04$）。取 `0.041` 立刻发散到 $4.32 \times 10^5$；降到 `0.035` 后 $y$ 迅速归零，但平缓的 $x$ 方向每步只能挪 3.5%，100 步后仍停在 `0.284`。
2. Momentum（动量，Polyak 1964）：维护速度 $v \leftarrow \beta v + g$，参数沿 $v$ 前进。陡峭的 $y$ 方向梯度来回变号，累加时互相抵消；平缓的 $x$ 方向梯度持续同号，有效步长放大到约 $1 / (1 - \beta) = 10$ 倍，同样学习率下 $x$ 收敛到 `0.045`。
3. Adam（Kingma & Ba 2014）：给每个参数独立定步长。它同时维护梯度的滑动平均 $m$（一阶矩，类似动量）和梯度平方的滑动平均 $s$（二阶矩），每次按 $m / \sqrt{s}$ 更新；陡方向 $\sqrt{s}$ 大、步长自动压小，缓方向步长自动放大，各方向实际迈步幅度贴近学习率本身。因为 $m, s$ 从 0 起步前期偏小，需要除以 $1 - \beta^t$ 做偏差修正，默认超参为 $\beta_1 = 0.9,\ \beta_2 = 0.999$。

Adam 对超参数宽容，是大多数任务的默认起点；图像分类里精调过的 SGD 加动量有时泛化略好。大模型训练普遍采用 **AdamW**，把权重衰减从梯度中拆出单独执行，具体公式与显存开销（每个参数额外存 $m, s$ 两份状态）见 [[07 · 并行训练|并行训练]]。

学习率全程固定同样容易吃亏。工程上通常在开头几百到几千步做线性预热（warmup），避免 Adam 初期二阶矩 $s$ 估计不稳把参数带飞，随后按余弦或分段曲线衰减。遇到训练原地踏步或发散，先把学习率缩小 3 到 10 倍，往往就能恢复正常。

```quiz
单选：在上面的峡谷函数里，为什么 SGD 不能简单地把学习率调大来加快 `x` 方向的收敛？
- [ ] 因为 `x` 方向的梯度为 0
- [x] 因为学习率必须小于 `2/50`，否则曲率大的 `y` 方向会发散
- [ ] 因为 SGD 的噪声太大
- [ ] 因为学习率越大，`x` 方向反而越慢
> 单一学习率对所有方向都一样，稳定性由最陡的方向决定；`y` 方向曲率 50，学习率超过 0.04 就在 `y` 上来回放大直到发散，正文 `lr=0.041` 已跑出 `4e5`。
> `x` 方向梯度不为 0，只是小；这个例子里梯度是精确的，没有随机噪声；在稳定范围内学习率越大 `x` 越快，问题恰恰是不能更大。
```

## 图像先验与卷积操作

把一张 224×224×3 的彩色图片拉平成 150,528 维向量喂给全连接层，马上会撞上两道墙：

1. 参数量失控：就算只映射出同等规模的一层输出，权重数量也会冲到 $10^{11}$ 级别，显存和标注数据都撑不住。
2. 空间结构丢失：全连接把所有像素当成无序列表，把整张图的像素顺序随机打乱，全连接层的学习难度毫无变化，但图像里原本的邻接关系已经荡然无存。

卷积把两条关于自然图像的先验直接写进了网络结构：

1. 局部性：一个像素的语义主要由紧挨着它的局部邻域决定，所以每个输出只看 3×3 这样的小窗口。
2. 平移不变性：猫耳朵出现在左上角还是右下角，辨认规则完全相同，所以全图所有位置共享同一组权重。

一个卷积核就是在图像上滑动的小模板，每停在一个窗口做一次点积；准备多个卷积核就能产出多个输出通道，每个通道是一张特征图。手写 `conv2d` 并与 `F.conv2d` 核对结果，顺便算一遍参数量差距和最大池化输出：

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
x = torch.randn(1, 3, 5, 5); w = torch.randn(2, 3, 3, 3)
def conv2d(x, w, stride=1, pad=0):
    x = F.pad(x, (pad,) * 4)
    N, C, H, W = x.shape; O, _, k, _ = w.shape
    Ho, Wo = (H - k) // stride + 1, (W - k) // stride + 1
    out = torch.zeros(N, O, Ho, Wo)
    for i in range(Ho):
        for j in range(Wo):
            patch = x[:, :, i*stride:i*stride+k, j*stride:j*stride+k]
            # 每个输出像素 = 所有输入通道上同一个 kxk 窗口与卷积核的点积
            out[:, :, i, j] = torch.einsum('nchw,ochw->no', patch, w)
    return out
for s, p in [(1, 0), (1, 1), (2, 1)]:
    mine = conv2d(x, w, s, p); ref = F.conv2d(x, w, stride=s, padding=p)
    print(f"stride {s} pad {p}: shape {tuple(mine.shape)}  max diff {(mine-ref).abs().max():.1e}")
print("Conv2d(3,64,3) params:", sum(p.numel() for p in torch.nn.Conv2d(3, 64, 3).parameters()))
print("dense equivalent weights:", 3*224*224 * 64*222*222)
print("maxpool:", F.max_pool2d(torch.arange(16.).view(1,1,4,4), 2).view(-1).tolist())
```

```text
stride 1 pad 0: shape (1, 2, 3, 3)  max diff 9.5e-07
stride 1 pad 1: shape (1, 2, 5, 5)  max diff 9.5e-07
stride 2 pad 1: shape (1, 2, 3, 3)  max diff 9.5e-07
Conv2d(3,64,3) params: 1792
dense equivalent weights: 474791804928
maxpool: [5.0, 7.0, 13.0, 15.0]
```

输出高宽遵循 $H_{\text{out}} = \lfloor (H + 2p - k) / s \rfloor + 1$。对 5×5 输入和 3×3 卷积核：不填充输出 3×3；外圈填 1 圈保持 5×5（称作 same 卷积）；步长设 2 下采样到 3×3。

卷积核的形状是 `(C_out, C_in, k, k)`，每个输出通道都会扫过全部输入通道。3 到 64 通道的 3×3 卷积只用 $64 \times 3 \times 9 + 64 = 1792$ 个参数，等价全连接需要约 $4.7 \times 10^{11}$ 个权重，近三亿倍的差距全来自局部连接与权重共享。

**池化（Pooling）**把小窗口浓缩成 1 个数，最大池化直接取窗口里的最大值（4×4 的 0 到 15 经 2×2 池化得到 `[5, 7, 13, 15]`）。它没有可学参数，用来降低分辨率并容忍小幅平移；现代架构也常直接用步长 2 的卷积替代池化。

把多层卷积叠起来，**感受野**逐层放大：两层 3×3 卷积的输出像素能看到原图 5×5 区域，三层就能看到 7×7。VGG 发现三层 3×3 与单层 7×7 视野相同，参数量却更少（按单对输入输出通道算是 $3 \times 9 = 27$ 对 $49$），还多出两次非线性变换。特征可视化反复印证了同一层级规律：浅层学边缘与颜色，中层学纹理与部件，深层组合成完整物体。

```quiz
单选：输入 `(N, 64, 32, 32)`，经过 `nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)`，输出形状和该层参数量分别是？
- [ ] `(N, 128, 32, 32)`，参数 `128*3*3 + 128`
- [x] `(N, 128, 16, 16)`，参数 `128*64*3*3 + 128`
- [ ] `(N, 128, 15, 15)`，参数 `128*64*3*3 + 128`
- [ ] `(N, 64, 16, 16)`，参数 `64*3*3`
> 尺寸 `(32 + 2 - 3) // 2 + 1 = 16`；每个输出通道的核覆盖全部 64 个输入通道，所以权重是 `128*64*3*3`，再加 128 个偏置。
> 忘了步长会得到 32；不加 padding 才会得到 15；输出通道数由 `out_channels=128` 决定，不是 64；参数只算 `128*3*3` 是忽略了输入通道。
```

## 经典 CNN 演进与数据增强

从 1998 年到 2015 年，五个里程碑架构一步步把视觉网络从 5 层推到上百层：

1. LeNet（1998，5 层）：确立卷积加池化加全连接的基本骨架，成功用于银行支票手写数字识别。
2. AlexNet（2012，8 层）：引入 ReLU、Dropout 与 GPU 并行训练，将 ImageNet top-5 错误率从约 26% 压到约 16%。
3. VGG（2014，16/19 层）：全部改用规整的 3×3 小卷积堆叠，证明增加深度能持续提点。
4. GoogLeNet（2014，22 层）：提出 Inception 块，在同一层并行多种尺寸卷积，并用 1×1 卷积先降维控制算力。
5. ResNet（2015，50–152 层）：结合残差跳连与 BatchNorm，彻底打通百层以上网络的训练。

AlexNet 成为分水岭，核心在于 ImageNet 一百多万张标注图、GPU 并行算力与 ReLU/Dropout 训练技巧同时到位。ResNet 解决深度退化后，研究重心转向算力效率：MobileNet 用深度可分离卷积拆解计算，EfficientNet 联合缩放宽度、深度与分辨率；随后 ViT 把图片切成小块当作 token 送进 Transformer，在大数据量下追平甚至超过 CNN，见 [[12 · 多模态|多模态]]。

模型越深越容易记住训练集而泛化变差，人工标注又昂贵，工程上常用两条路省数据：

1. 数据增强（Data Augmentation）：训练时对原图做随机裁剪、水平翻转、颜色抖动和小角度旋转，低成本扩充样本，把「这些变换不改变类别」的先验直接写进数据。变换必须保住标签：识别猫狗可以水平翻转，识别数字把 6 旋转 180° 就成了 9。验证和测试阶段只用原图或固定中心裁剪。
2. 迁移学习（Transfer Learning）：取 ImageNet 上预训练好的主干，换掉最后的分类层，在自己的小数据集上微调。浅层学到的边缘和纹理对几乎所有视觉任务都通用，不必从零重学；先大规模预训练、再小规模微调的路线后来被 NLP 与大模型完整继承。

```quiz
单选：给一个手写数字识别任务做数据增强，下面哪个操作最可能**伤害**模型？
- [ ] 随机平移 2 个像素
- [ ] 随机旋转 ±10 度
- [x] 随机水平翻转
- [ ] 轻微的亮度和对比度变化
> 数字不具备左右对称性，翻转后 2、3、7 等会变成不是数字的形状，甚至和其他类混淆，等于给模型喂了错误标签。
> 小幅平移、小角度旋转、亮度变化都是书写和拍照中真实存在的变化，不改变数字的身份，属于合理的增强。
```

## 延伸阅读

- [CS231n 课程笔记：CNN、训练技巧与优化](https://cs231n.github.io/)
- [Karpathy: Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Ioffe & Szegedy, Batch Normalization](https://arxiv.org/abs/1502.03167)
- [Kingma & Ba, Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [《动手学深度学习》现代卷积神经网络章节](https://zh.d2l.ai/)

<details class="course-glossary">
<summary>术语速查</summary>

- `Xavier 初始化`：按输入输出宽度取方差 `2 / (n_in + n_out)` 初始化权重，防止对称激活网络逐层放大或缩小信号。
- `Kaiming 初始化`：针对 ReLU 将负半轴清零的特性，把权重方差设为 `2 / n`，在深层网络中维持前向与反向尺度稳定。
- `死 ReLU`：学习率过大等原因导致神经元输入恒为负、输出恒为 0，从此再无梯度更新。
- `BatchNorm`：对同一批次内的每个特征列跨样本做零均值、单位方差归一化，推理时改用训练期累积的滑动平均统计量。
- `LayerNorm`：对单条样本的全部特征做归一化，与批大小无关，训练和推理行为完全一致。
- `残差连接`：把层输出改写成 `h + F(h)`，让模块只学残差并给反向传播提供直达浅层的恒等梯度通道。
- `Adam`：同时维护梯度一阶矩与二阶矩的滑动平均，并做偏差修正，为每个参数自适应分配更新步长。
- `感受野`：深层特征图上单个像素所能覆盖到的原始输入图像区域大小。
- `迁移学习`：复用大规模数据集上预训练好的主干权重，仅替换顶层并在目标小数据集上微调。

</details>
