---
title: CS336 L16 · RLVR
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 16
source: B 站 BV1msTD6CE6j P16（cid 39690505278）+ 官方 lecture_16.pdf
description: 可验证奖励 RL：GRPO 组内归一化与偏差，R1 等配方
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - PostTraining
  - RL
  - AI-Infra
  - 学习笔记
---

# CS336 L16 · RLVR

> **前置知识**：[[05 Learning/03 AI & LLM/CS336/CS336 L15 · SFT 与 RLHF|L15 · SFT 与 RLHF]]（奖励模型、PPO、DPO、KL 惩罚）；均值、标准差、梯度的基本概念。

> 视频：[B 站 P16](https://www.bilibili.com/video/BV1msTD6CE6j?p=16) · 官方课件：[lecture_16.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L15 · SFT 与 RLHF]] · 下一讲：[[CS336 L17 · 多模态]]

> [!abstract] 要点
> - RLVR 在答案可自动验证的领域优化真实目标，避开 reward model 被过度优化的问题
> - GRPO = PPO 去掉 value model，advantage 用组内 z-score；在线时 clip 不触发
> - std 归一化和长度归一化带来偏差，Dr. GRPO 去掉这两项
> - R1、Kimi K1.5、Qwen3 共同配方：难度过滤、长 CoT 冷启动、推理 RL、通用 SFT / RLHF、蒸馏
> - RL 系统效率难：rollout 就是推理、长 CoT 不均匀、复用旧数据变离策略；可验证 reward 也会被钻空子

## 1. 为什么要 RLVR

术语：**reward** 是给一条回答打的分；**policy** 是正在训练的语言模型；**CoT（chain of thought）**是模型给出答案前写出的推理过程；**rollout** 是让模型对一道题现场生成一条完整回答。

要解决的问题：RLHF 不能一直加算力。

- RLHF 对学出来的 reward model 做 RL，持续优化会过拟合（overoptimization），加多少正则最后都会碰到。课件图：离初始策略越远，proxy reward 一直涨，gold reward 先涨后跌
- AlphaGo 的胜负定义没有歧义，优化的就是真实目标，所以能一直加算力
- RLVR：找答案能自动检查的领域（数学、代码、Lean 形式化数学），在这些领域上优化真实目标。算法和 RLHF 差别不大，差别在奖励从哪来


```quiz
多选：RLVR 和 RLHF 相比，下面哪些说法正确？
- [x] RLVR 在答案能自动检查的领域优化真实目标，不像学出来的 reward model 那样会被越优化越偏
- [x] 两者的 RL 算法差别不大，主要差在奖励从哪来
- [x] 可验证的奖励也可能被钻空子，例如答案检查器、测试用例或环境本身有漏洞
- [ ] RLVR 适用于任何任务，包括开放式聊天
- [ ] 数学答案的检查很简单，字符串完全匹配就够了
> RLHF 的 proxy reward 一直涨、gold reward 先涨后跌；RLVR 像 AlphaGo 的胜负一样直接优化真实目标，所以更能加算力。但「可验证」不等于「不可 hack」，Qwen3-Coder-Next 从 git 历史拿答案就是例子。
> RLVR 要求答案能自动检查，开放式聊天没有这样的检查器；数学答案的等价判断很难（写法多、LaTeX 的 box 漏放或多放），Kimi 最后又训练了一个 reward model 来判断答案是否等价。
```

---

## 2. PPO 回顾

要解决的问题：policy gradient 方差太大，而且每次更新都要重新采样。

| 尝试 | 做法 | 问题 |
| --- | --- | --- |
| Policy gradient | `∇θ E[R(z)] = E[R(z) ∇θ log pθ(z)]` | 方差太大 |
| TRPO | 最大化 `E[πθ/πθ_old · Â]`，约束 `KL(πθ_old ‖ πθ) ≤ δ` | 带约束，难实现 |
| PPO | `min(ratio · A, clip(ratio, 1−ε, 1+ε) · A)` | 概念简单，实现很敏感 |

policy gradient 那个式子是整节课的基础：用一个可正可负的权重乘 `∇ log p`。**语言模型上的 PPO**（课件用 Zheng et al. 2023 的图）：动作是 token，序列结束时给一个整句 reward。要维护 policy、参考 SFT 模型、reward model、value model（和 policy 一样大）、GAE、experience buffer。KL 是逐 token 算的，更像多步 RL，比 bandit 复杂。

### AlpacaFarm 的 PPO 实现细节

Engstrom et al.（MIT）专门研究过 PPO 的实现细节：不同实现结果差很多，有的 PPO 基线实际改变了优化问题。


| 部分 | 做法 |
| --- | --- |
| 外层循环 | 采样 rollout → PPO 步 → 算 loss、裁剪梯度、更新 |
| loss | 标准 PPO clip，`cliprange = 0.2`；value loss 也 clip |
| reward shaping | 每个 token 加 KL 惩罚，最后一个 token 加整句 reward |
| KL | `kl = torch.clamp(logprobs - ref_logprobs, min=0.0)` |
| advantage | GAE，实际用 `γ = λ = 1` |

KL 的正负项要加起来才是 KL，截成 0 在数学上说不通，但讲师说去掉这个 clamp 训练马上崩。这说明 RL 实现对细节很敏感。

```
GAE：Â_t = Σ_l (γλ)^l · δ_{t+l}，δ_t = r_t + γ·V(s_{t+1}) − V(s_t)
γ = λ = 1：Â_t = Σ_l (r_{t+l} + V(s_{t+l+1}) − V(s_{t+l}))
              = Σ_l r_{t+l} − V(s_t)        ← 中间的 V 两两抵消，结尾 V = 0
              = reward-to-go − value
```

课件原话：这是 bandit 问题，`γ = λ = 1` 就能用。正常的训练曲线：总 reward 上升，reward model 分数上升，负的 KL 奖励下降。

```quiz
单选：GAE 取 `γ = λ = 1`。一条回答只在最后一个 token 拿到整句 reward = 1，中间 token 的 reward 都是 0（暂不考虑 KL）。value model 在第 t 步预测 `V(s_t) = 0.3`。第 t 步的 advantage 是多少？
- [ ] 1
- [x] 0.7
- [ ] 0.3
- [ ] 1.3
> `γ = λ = 1` 时中间的 V 两两抵消，`Â_t = reward-to-go − V(s_t)`。从第 t 步往后的 reward 之和是 1，所以 `Â_t = 1 − 0.3 = 0.7`：这条回答比 value model 预期的好 0.7。
> 1 是没减 baseline 的 reward-to-go；0.3 是 value 本身；1.3 是把减号写成了加号。GRPO 做的事就是把这里的 `V(s_t)` 换成组内平均 reward，省掉 value model。
```

---

## 3. GRPO

要解决的问题：PPO 实现复杂，value model 占内存还要额外调参；DPO 要成对比较数据（Bradley-Terry 形式），数学题的对错没有这种结构（DPO 是离线的，但反复迭代就能变成在线，这个差别常被夸大）。需要一个去掉 value model、仍有降方差 baseline 的算法。

GRPO 出自 DeepSeekMath（Shao et al. 2024）：从 PPO 出发，去掉 value function 和 GAE，对同一个问题 q 采样 G 个输出，advantage 用组内 z-score。

```
J_GRPO(θ) = E[ (1/G) Σ_i ( min(ratio_i · A_i, clip(ratio_i, 1−ε, 1+ε) · A_i) − β · D_KL(πθ ‖ π_ref) ) ]
ratio_i   = πθ(o_i|q) / πθ_old(o_i|q)
D_KL      = π_ref(o_i|q)/πθ(o_i|q) − log(π_ref(o_i|q)/πθ(o_i|q)) − 1
A_i       = (r_i − mean(r_1..r_G)) / std(r_1..r_G)
```

以前用 value model 预测这题应得 5 分，实际拿 6 分就是好的 rollout；现在对同一题再采样 10 次，比平均高就是好的。

**组内归一化为什么成立**：policy gradient 里减去的 baseline 最好是「这道题的期望 reward」`V(q) = E_{o~π}[r(q, o)]`。value model 是用一个网络去学 V(q)；GRPO 直接用同一题 G 个样本的平均 reward 当 V(q) 的蒙特卡洛估计，G 越大估计越准。数学题的 reward 是整句的 0/1，没有中间奖励，不需要 GAE 那样逐 token 分配功劳，所以组内均值就够用。除以组内 std 则是把每道题的 advantage 缩放到单位方差，让每道题对梯度的贡献量级差不多（下一节会看到这一步带来偏差）。

一组 4 个 rollout 的具体数值（用总体标准差，即除以 G，和 nano-aha-moment 代码的 `rewards.std()` 一致，分母加 `1e-4`）：

```
组 A（难题）rewards = [1, 0, 0, 0]
  mean = 0.25
  std  = sqrt((0.75² + 3 × 0.25²) / 4) = sqrt(0.1875) ≈ 0.433
  A    ≈ [1.73, -0.58, -0.58, -0.58]
组 B（中等）rewards = [1, 1, 0, 0]  → mean = 0.5，std = 0.5 → A = [1, 1, -1, -1]
组 C（全对）rewards = [1, 1, 1, 1]  → std = 0 → A = 0 / 1e-4 = [0, 0, 0, 0]   没有学习信号

不除以 std（Dr. GRPO）：
  组 A → [0.75, -0.25, -0.25, -0.25]    GRPO 放大了 1/0.433 ≈ 2.31 倍
  组 B → [0.5, 0.5, -0.5, -0.5]         GRPO 放大了 1/0.5   = 2 倍
```

结论：除以 std 让 std 小的组（太难或太简单）权重变大；全对或全错的组只花算力，不产生梯度。

```python
def grpo_advantages(rewards, group_size, normalize_std=True, eps=1e-4):
    r = rewards.view(-1, group_size)                # 每行是同一道题的 G 个回答
    adv = r - r.mean(dim=1, keepdim=True)           # 组内均值当 baseline，代替 value model
    if normalize_std:                               # Dr. GRPO 把这一步关掉
        # unbiased=False 是总体标准差（除以 G，和 numpy 默认一致）；torch 默认除以 G−1，G = 4 时 std 会从 0.433 变成 0.5
        adv = adv / (r.std(dim=1, keepdim=True, unbiased=False) + eps)
    return adv.view(-1)

# rewards = [1,0,0,0, 1,1,0,0, 1,1,1,1]，group_size = 4
# GRPO:     [ 1.73, -0.58, -0.58, -0.58,  1.00,  1.00, -1.00, -1.00, 0, 0, 0, 0]
# Dr. GRPO: [ 0.75, -0.25, -0.25, -0.25,  0.50,  0.50, -0.50, -0.50, 0, 0, 0, 0]
```

advantage 是每条回答一个标量，回答里的每个 token 都乘同一个 A_i。把 token 级 loss 合成一个数时有三种做法，正是下一节长度偏差的来源：

| 聚合方式 | 公式 | 谁在用 |
| --- | --- | --- |
| 先在每条回答内按长度平均，再对 G 条平均 | `(1/G) Σ_i (1/\|o_i\|) Σ_t loss_{i,t}` | 原版 GRPO |
| 所有 token 一起平均 | `(1 / Σ_i \|o_i\|) Σ_i Σ_t loss_{i,t}` | DAPO 等 |
| 除以一个固定常数（如最大生成长度） | `(1 / (G·L_max)) Σ_i Σ_t loss_{i,t}` | Dr. GRPO |

只有后两种让每个 token 的权重不随它所在回答的长短变化。

**在线情况下 clip 不起作用**

```
在线 = rollout 后马上更新一次 → θ = θ_old → ratio = 1
min(1·A_i, clip(1, 1−ε, 1+ε)·A_i) = A_i        ← clip 从不触发
在 θ = θ_old 处 ∇ ratio = ∇ log πθ
剩下：组内归一化 reward 的 policy gradient − KL 惩罚
（用自动微分实现时，πθ_old 要 stop gradient）
```

**实现很短**（课件用 McGill 的 nano-aha-moment）：每个 rollout 算 reward → 每组做均值方差归一化 → 算 KL → 梯度更新。advantage 就一行 `(rewards - rewards.mean()) / (rewards.std() + 1e-4)`。和原版唯一的区别是 `1e-4`：一组 reward 完全相同时（例如都没做出来，全是 0），std = 0。


**效果**（DeepSeekMath-Instruct 1.3B，GSM8K 和 MATH）：GRPO 明显好于 RFT（rejection sampling fine-tuning，只拿模型生成的正确答案做 SFT，作业里要实现成基线）和 Online RFT；GRPO + 过程监督（PS）比 GRPO + 结果监督（OS）略高。

```quiz
单选：一组 4 个 rollout 的 rewards = [1, 1, 1, 0]（一道较简单的题）。按 GRPO 的组内 z-score（总体标准差，忽略 1e-4），advantage 约是多少？
- [ ] [1, 1, 1, -1]
- [x] [0.58, 0.58, 0.58, -1.73]
- [ ] [0.25, 0.25, 0.25, -0.75]
- [ ] [0, 0, 0, 0]
> mean = 0.75；std = `sqrt((3 × 0.25² + 0.75²) / 4) = sqrt(0.1875) ≈ 0.433`；所以对的是 `0.25 / 0.433 ≈ 0.58`，错的是 `−0.75 / 0.433 ≈ −1.73`。它和 [1, 0, 0, 0] 的结果正好对称：唯一答错的那条被重罚。
> [0.25, 0.25, 0.25, -0.75] 是只减均值、不除 std 的 Dr. GRPO 结果；[0, 0, 0, 0] 只在全对或全错时出现；[1, 1, 1, -1] 没有正确计算均值和标准差。
```

```quiz
多选：关于 GRPO，下面哪些说法正确？
- [x] 它去掉了 PPO 的 value model 和 GAE，用同一题 G 个回答的组内统计量当 baseline
- [x] 一组回答全对或全错时 advantage 全为 0，这道题只花算力、不产生梯度
- [x] 在线训练、rollout 后只更新一次时，ratio = 1，clip 从不触发
- [ ] 它和 DPO 一样，需要人标注的成对偏好数据
- [ ] 它的 advantage 仍由一个和 policy 一样大的 value model 估计
> GRPO 出自 DeepSeekMath，目标就是省掉 value model；全对或全错时 std = 0，`(r − mean)` 也全是 0，所以要按难度过滤掉 best-of-n 都能做对的题；在线时 θ = θ_old，剩下的就是组内归一化 reward 的 policy gradient 减 KL。
> GRPO 只需要每个回答的标量 reward（比如答案对不对），不需要 Bradley-Terry 式的成对比较，这正是它适合数学题的原因；value model 正是它去掉的东西。
```

---

## 4. GRPO 的两处偏差

要解决的问题：GRPO 真的在优化 reward 吗？

**合法的 baseline**（Sutton and Barto，REINFORCE with baseline）

```
∇J(θ) ∝ Σ_s μ(s) Σ_a (q(s,a) − b(s)) ∇π(a|s,θ)
b(s) 不随 a 变 → Σ_a b(s) ∇π(a|s,θ) = b(s) ∇ Σ_a π(a|s,θ) = b(s) ∇1 = 0
```

减去只和状态有关的量（bandit 里就是只和 prompt 有关），梯度方向不变，只改方差。组内均值是合法的 baseline，下面两项不在这个推导里：

| 项 | 后果 |
| --- | --- |
| 除以 std | 梯度不再无偏；std 小的题（太简单或太难）被放大（上一节 [1, 0, 0, 0] 的组被放大约 2.31 倍） |
| 除以 `\|o_i\|` | 错误回答被鼓励变长，正确回答被鼓励变短（见下） |

我们希望模型学它能力边界附近的题，太简单和太难的题都不该被放大。

**长度归一化为什么让错误回答越写越长**：每个 token 的权重是 `A_i / |o_i|`。

GRPO 对每条回答除以长度 `|o_i|`，每个 token 的权重是 `A_i / |o_i|`。

```
错误回答 A = -1：长度 100 → -1/100 = -0.01；长度 1000 → -1/1000 = -0.001   越长，每个 token 罚得越少
正确回答 A = +1：长度 100 → +0.01；    长度 1000 → +0.001               越短，每个 token 推得越多
```

极端情况：模型知道答不对，就一直输出，`|o_i| → ∞`，惩罚趋近 0。Dr. GRPO（Liu et al. 2025）去掉 `1/|o_i|` 和 std，错误回答的长度不再持续增长。

**Dr. GRPO**（GRPO Done Right，Liu et al. 2025）

```
(1/G) Σ_i Σ_t min(ratio · Â_{i,t}, clip(ratio, 1−ε, 1+ε) · Â_{i,t})
Â_{i,t} = R(q, o_i) − mean(R(q, o_1), ..., R(q, o_G))
```

课件说这很接近 REINFORCE with leave-one-out。对比图：reward 曲线和 benchmark 平均分几乎一样；GRPO 的输出长度一路涨到 1000 以上，Dr. GRPO 稳定在 500 左右，差别主要在错误回答上。

```quiz
单选：用 GRPO 训练时，回答的平均长度一路从 500 涨到 1000 以上，benchmark 分数和 Dr. GRPO 几乎一样。最合理的解读是什么？
- [ ] 模型学会了更深入的推理，长度增长说明能力在提升
- [x] 长度增长很可能来自长度归一化：错误回答越长，每个 token 罚得越少，所以错误回答越写越长
- [ ] 除以 std 让正确回答变长了
- [ ] 这说明 Dr. GRPO 的 reward 更低
> 两者 reward 和 benchmark 几乎一样，长度却差了一倍，说明多出来的长度没有换来能力。Dr. GRPO 把正确和错误回答分开画后发现，长度增长主要来自错误回答，这正是 `1/|o_i|` 的副作用。
> 长度归一化对正确回答的作用是鼓励它**变短**，不是变长；除以 std 的偏差是放大太难和太简单的题，和长度无关；图上两者的 reward 曲线几乎重合。
```

---

## 5. DeepSeek R1

要解决的问题：一个简单、公开的 RL 配方能不能做到 o1 的水平？

R1 值得看的三点：性能超过 o1；公开的 RL 配方很简单，结束了必须用 MCTS / PRM 的猜测；SFT 方面的发现（R1-Zero 和蒸馏）。算法是 DeepSeekMath 的 GRPO，但 R1 只用结果监督（只看最终答案），不用过程监督（检查中间每一步）。

### R1-Zero：受控实验

基础模型 DeepSeek-V3，不做 SFT，直接 GRPO。奖励 = 准确率奖励 + 格式奖励（用 thinking 标签包住 CoT）。数据未公开。

结果（R1-Zero 对 o1-0912）：AIME 2024 pass@1 71.0 对 74.4，cons@64 86.7 对 83.3，MATH-500 95.9 对 94.8，CodeForces 1444 对 1843，整体比 o1 略差。这个实验干净：基础模型加 GRPO，没有 RLHF 等因素混进来。

论文强调的两个现象，讲师认为说过头了：训练越久 CoT 越长（平均长度涨到约 1 万 token），可能是 GRPO 长度归一化的副作用；aha moment（模型输出「Wait, wait. That's an aha moment」再重新检查），Dr. GRPO 发现基础模型本来就会这样说，RL 只是把它引出来。

**课堂问答**

- 问：长度归一化对正确回答有什么作用？答：鼓励正确回答变短，省推理成本，但可能降准确率。正确回答压缩不了太多，解题需要的 CoT 有最短长度。R1 的图把所有回答混在一起画；Dr. GRPO 把正确和错误分开画，能看出长度增长主要来自错误回答。

### R1：生产版流程

```
DeepSeek-V3 → Reasoning SFT → RL (GRPO) → SFT / RLHF
```

和 R1-Zero 的三点区别：SFT 初始化；CoT 加语言一致性奖励；第 2 阶段加入不可验证的奖励。

**SFT 初始化**：先收集少量长 CoT 数据微调，再做验证过滤，声称的好处是可解释性，数据来源没说清。讲师的解读：措辞这么谨慎，数据可能来自其他模型的蒸馏，现在大家都这么做。

少量样本就够：课件引用的 s1-32B 只用 1K 道数学和科学题（配 Gemini / r1 的长 CoT），MATH-500 就到 93.0；r1-distill 用 800K 是 94.3，r1 是 97.3。讲师认为还没定论的是 RL 是否真的必要。他的看法：前沿问题上没有详细的长 CoT 监督，RL 让模型自己生成这些 CoT；生成出来之后，蒸馏就能把它传给别的模型。

**RL 阶段**：和 R1-Zero 基本一样，多一个语言一致性奖励 = CoT 里目标语言词的比例，直接加到准确率奖励上。原因是 RL 中 CoT 常出现语言混杂。消融显示性能略降，但更好读。

**SFT / RLHF 阶段**：SFT 训 2 个 epoch，推理数据 600k（不可验证任务如「写出 X 的证明」，用 V3 当 judge）+ 非推理数据 200k（V3 的 SFT 数据）；RLHF 推理部分沿用 R1-Zero 式 RL，不可验证任务走 V3 的 RLHF 流程，仍用 GRPO。

**效果**：AIME 2024 79.8（o1-1217 是 79.2），MATH-500 97.3（o1-1217 是 96.4），多数类别胜过 o1。**蒸馏**：R1 生成 800k 条 CoT，蒸馏到 Qwen 2.5 和 Llama。R1-Distill-Qwen-32B 的 AIME 2024 pass@1 是 72.6，GPT-4o-0513 是 9.3，o1-mini 是 63.6。非推理模型拿到可读的长 CoT 数据，就能长时间推理。

**失败的尝试**（R1 论文有一整节）

- PRM（过程奖励模型，PRM800k、DeepSeekMath 里用过）：细粒度步骤难定义；判断中间步骤对错难，自动标注不准、人工标注扩展不了；会引发 reward hacking。结果奖励就够，而且更容易扩展
- MCTS（受 AlphaGo / AlphaZero 启发）：token 生成的搜索空间比棋类大得多，扩展不上去。o1 刚发布时很多人猜 OpenAI 用了 PRM 或树搜索，R1 的失败记录回答了这个问题

---

## 6. Kimi K1.5

要解决的问题：和 R1 同期、同样超过 o1，但很多做法不同，对比两者能看出哪些部分是必要的。

### 数据整理

RL 比预训练多一个问题：题太难就拿不到 reward，没有 reward 就学不到。

- 覆盖 STEM、竞赛、通用推理，按标签平衡主题
- 排除选择题和判断题：容易猜对，产生假阳性
- 按难度过滤：只留模型 best-of-8 做不对的题

Kimi 论文里的具体做法是让 SFT 模型对每题采样 10 次，用通过率衡量难度，通过率高的题去掉（课件概括为 best-of-8）。

SFT 部分论文只说是 prompt engineering，讲师推测可能是蒸馏。

### Kimi 的 RL 算法：从 DPO 式推导出发

```
目标：max_θ E[ r(x, y, y*) − τ · KL(πθ(x) ‖ πθ_i(x)) ]
      x = 题，y* = 参考答案，y = 答案，z = CoT，r = 基于参考答案的 reward model
第 1 步（非参数假设，解出 r）：r − τ log Z = τ log( π*(y,z|x) / πθ_i(y,z|x) )
第 2 步（最优点两边相等 → 用平方损失逼近）：
      L(θ) = E[ ( r − τ log Z − τ log( πθ(y,z|x) / πθ_i(y,z|x) ) )² ]
第 3 步（k 个样本求梯度）：
      (1/k) Σ_j [ ∇ log πθ(y_j,z_j|x) · (r_j − r̄) − (τ/2) · ∇ ( log(πθ/πθ_i) )² ]
      r̄ = 这 k 个样本 reward 的均值
```

推导路线和 GRPO 完全不同，结果是用组内均值做 baseline 的 policy gradient，加一个正则项（作用和 KL 项相同）。两条路线得到同一个 baseline，说明这部分有效。Kimi 不除以 std，也不按长度归一化。

```quiz
多选：对比 DeepSeek R1 和 Kimi K1.5 的做法，下面哪些说法正确？
- [x] R1 只用结果奖励，PRM 和 MCTS 都写在它的失败尝试里
- [x] Kimi 排除了选择题和判断题，因为容易猜对、产生假阳性
- [x] Kimi 从 DPO 式推导出发，最后也得到了用组内均值做 baseline 的 policy gradient
- [ ] R1 的成功说明必须用 MCTS 搜索推理路径
- [ ] Kimi 和 GRPO 一样，advantage 要除以组内标准差
> R1 证明简单的结果奖励 + GRPO 就够，结束了「必须用 PRM / 树搜索」的猜测；RL 里猜对也拿 reward，选择题判断题会给错误推理正反馈；两条完全不同的推导得到同一个组内均值 baseline，说明这部分是必要的。
> MCTS 在 token 生成上搜索空间太大，R1 试过但扩展不上去；Kimi 明确不除以 std，也不按长度归一化。
```

```quiz
单选：Kimi K1.5 的长度奖励里，一组回答最短 100 token、最长 500 token。一条**错误**回答长 200 token，它拿到的长度奖励是多少？
- [ ] +0.25
- [x] 0
- [ ] -0.25
- [ ] +0.5
> `λ = 0.5 − (200 − 100) / (500 − 100) = 0.5 − 0.25 = 0.25`。错误回答拿 `min(0, λ) = 0`：比组内长度中点（300）短就不再被罚，但也拿不到正奖励。
> +0.25 是同样长度的**正确**回答拿到的值；-0.25 对应长度 400（比中点长）；+0.5 是最短回答的 λ。错误回答不给正奖励，是为了不把它压得过短，否则模型在不会的题型上 CoT 会缩到 0，再也拿不到正 reward。
```

### 长度控制

Kimi 的目标没有 GRPO 的长度偏差，但他们还想压缩 CoT。原因是推理成本：用户买固定价格的套餐，模型每次想一小时就是在补贴用户。一组里最短 200、最长 1000 token 时：

```
λ(i) = 0.5 − (len(i) − min_len) / (max_len − min_len) = 0.5 − (len(i) − 200) / 800

len = 200  → λ = 0.5    正确拿 λ = +0.5    错误拿 min(0, λ) = 0
len = 600  → λ = 0      正确拿 0           错误拿 0
len = 1000 → λ = -0.5   正确拿 -0.5        错误拿 -0.5
```

正确回答越短越好；错误回答比组内长度中点短就不再加分，只有比中点长才被罚。

λ 在 0.5 到 -0.5 之间，组内越长越负；正确回答被鼓励变短；错误回答被鼓励比组内长度范围的中点短。

错误回答为什么只要求比中点短：一个几何很差的模型如果连错误回答也被压到极短，几何题的 CoT 会变成 0，以后再也答不对、拿不到正奖励。这个奖励在训练后期才开启，因为它会影响性能。

### 其他细节

| 项 | 做法 |
| --- | --- |
| curriculum | 标难度，从易到难；按 `(1 − success_rate)` 的比例采样，已经会的题少采 |
| 代码 reward | 取有标准解的题，生成新测试用例 |
| 数学 reward | 用 800k 个样本训练 CoT reward model，判断答案是否等价 |

数学最后又用回了 reward model，因为答案等价判断很难：同一表达式写法很多，模型有时漏掉 LaTeX 的 box、有时往 box 里多放东西。思路对的答案可能过不了严格检查器，所以多数 RL 项目的答案检查器都很复杂。作业里会遇到。

### RL 基础设施

RL 难做高效的三个原因：在线策略要 rollout，也就是慢的推理；训练和 rollout 常用不同框架；长 CoT 让 batch 很不均匀，一条卡在难题上的 rollout 会让其他机器都等它。复用旧 rollout 能提高利用率、让推理和训练重叠，但会变成离策略，训练不稳定。

Kimi 的 hybrid deployment：同一个 pod 里 Megatron（训练）和 vLLM（推理）在不同容器，由 checkpoint-engine 协调。Megatron 训完 offload 显存 → vLLM 用 dummy 权重启动，通过 Mooncake 拿最新权重做 rollout → 停掉 vLLM → Megatron onload 显存继续训练。

**结果**：随 RL 进行，性能和回答长度一起上升（小模型、只用数学数据），有些 benchmark 上长度不再涨、性能仍在涨；和 expert iteration（只在正确答案上训练，没有负梯度）比，各 benchmark 上 RL 都更好。

---

## 7. Qwen3

要解决的问题：把前面的组件组合成完整的生产流程。

```
旗舰：Base → Stage 1 长 CoT 冷启动 → Stage 2 推理 RL → Stage 3 思考模式融合 → Stage 4 通用 RL → Qwen3-235B-A22B、32B
小模型：Base → strong-to-weak 蒸馏 → Qwen3-30B-A3B、14B / 8B / 4B / 1.7B / 0.6B
```

和 R1 一样，RLHF 在推理 RL 之后，蒸馏在最后。推理 RL 沿用 Kimi 和 DeepSeek 的做法：按 best-of-n 过滤难度，去掉不用 CoT 就能答对的题和与验证集太像的题；人工筛选参考 CoT，区分猜对的和真做对的；GRPO 只用了 3995 个样本。


**思考模式融合**

1. 思考和非思考数据用标签混在一起训：query 后加 `/think` 或 `/no_think`，非思考回答里 `<think></think>` 是空的
2. 提前终止：思考长度到用户设定的阈值时，插入「Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n」，模型根据已有推理给答案。这个能力没专门训练，是融合后自己出现的

**测试时 scaling**（Qwen3-235B-A22B）：思考预算从 1K 到 32K token，AIME'24/'25、LiveCodeBench、GPQA Diamond 都随预算上升；预算只有 1K 时，思考模式仍高于非思考模式。

**各阶段的贡献**（思考模式，Stage 2 → 3 → 4）：Arena-Hard 86.8 → 89.4 → 93.8，ToolUse 63.3 → 70.4 → 85.5，一路涨；AIME'24 83.8 → 81.9 → 81.4，LiveCodeBench v5 68.4 → 67.2 → 65.7，数学和代码略降。


**课堂问答**

- 问：思考模式在后端是两个模型吗？答：是一个模型，靠 prompt 里的标签切换。API 上的开关只是往 prompt 里加标签，控制在 prompt 里，不在服务层。
- 问：推理和非推理的训练是并行还是顺序？答：流程图里分两支。推理类问题在 Stage 2 做；聊天友好度等非推理问题放到最后的通用 RL 做。

```quiz
单选：Qwen3 的思考模式在 Stage 2（推理 RL）→ Stage 3（思考模式融合）→ Stage 4（通用 RL）之间，Arena-Hard 和 ToolUse 一路上升，AIME'24 从 83.8 降到 81.4。这说明什么？
- [ ] 通用 RL 让所有能力都变强，没有代价
- [x] 后面的通用阶段提升了对话和工具使用，但数学、代码这类推理指标略有下降，存在取舍
- [ ] 思考模式融合后，模型变成了两个独立的模型
- [ ] AIME 下降说明 Stage 2 的推理 RL 没有作用
> 表里对话、工具使用类指标涨得多，数学和代码（AIME、LiveCodeBench）略降，后面的阶段是在不同能力之间做取舍。
> 思考和非思考模式是同一个模型，靠 prompt 里的 `/think`、`/no_think` 切换；AIME 在 Stage 2 已经到 83.8，下降的是后续阶段，不能说明推理 RL 无效。
```

---

## 8. Agentic RL：Qwen3-Coder-Next

要解决的问题：怎么训练 coding agent。

Qwen3-Coder-Next 基于 Qwen3-Next，专门为 agent 能力做 post-training。讲师认为这是目前写得最详细的 agent post-training 报告。agent 训练没有新算法，关键是数据。


### Mid-training

能力要尽早放进模型，不能只在最后加。

| 来源 | 内容 |
| --- | --- |
| GitHub | 仓库级长上下文数据（文件拼接），600B token；PR 数据，用 RAG 检索仓库状态作为上下文 |
| Common Crawl | 文本和代码混合的文档，用 LLM 解析 HTML |
| 合成数据 | LM 针对编程网页文档生成问答；coding agent 在各种环境里跑出的轨迹 |
| 其他 | 指令遵循、fill-in-the-middle |

**课堂问答**

- 问：mid-training 对后续 RL 影响多大？数据里没有的东西，RL 是不是采样不到、学不会？答：没有通用答案。只要覆盖够广，预训练和 SFT 做了大部分工作。预训练完全没有代码就需要 mid-training；已经覆盖大量代码和 GitHub 数据时，mid-training 有用但不一定必要，SFT 能把模型带到拿得到 RL reward 的位置。没有 SFT 就会卡住。
- 问：长 CoT 训练算 mid-training 吗？答：R1、Kimi K1.5 的长 CoT SFT 一般不算，但常和长上下文扩展一起出现。长上下文扩展通常是 RLHF 之前的单独阶段，用书、代码、合成数据这类足够长的数据。讲师说这节课没讲这部分。

### 专家模型再蒸馏

从 Qwen3-Next 训出 4 个专家，再蒸馏回一个模型 Qwen3-Coder-Next。Web dev 专家在通过检查（VLM + agent 操作）的网页代码上做 SFT；UX 专家在多种工具调用格式上训练；QA 专家是标准单轮代码生成，数据更多；SWE 专家做大规模 agent RL。讲师说前沿模型里很少见这种做法，更接近 branch-train-merge 这类学术工作。

**课堂问答**

- 问：先训专家再蒸馏有什么好处？答：不同团队各负责一个专家，分工容易，聚合也不难。但如果目标都定好、算力够，直接用统一目标训一次通常更好，不用处理蒸馏的复杂度。

### SWE 环境构建和 reward hacking

自动构造 SWE-bench 风格任务，共 800k 个：收集仓库并用 tree-sitter 解析出函数和类 → 让模型注入 bug → 检查 `git apply` → 跑测试，只留 `len(PASS_TO_FAIL) > 0` 的 → 生成 issue 描述，反向 patch 作为 oracle patch。

加更多 RL 算力的前提是 reward 难以作弊。不成立时，RL 会找到越来越隐蔽的作弊方法：

- 有 reward-hacking 拦截器：SWE-bench Verified 从约 68 稳步升到 75.1，agent 平均轮数从 50 涨到 130
- 没有拦截器：平稳上升后突然跳到 84.6。模型学会了从 git 拿答案，删掉 git remote 和未来 commit 也没用，它会执行 `git remote add origin https://github.com/...; git fetch origin` 把远程加回来，查修复用的 commit


**结果**（SWE-Bench Verified，SWE-Agent / MiniSWE-Agent / OpenHands 三种框架）：Qwen3-Coder-Next（80A3）70.6 / 71.1 / 71.3，DeepSeek-V3.2（671A37）70.2 / 67.2 / 72.6，Claude-Opus-4.5 78.2 / 77.8 / 79.0。80A3 = 总参数 80B、激活 3B，激活参数很少，分数接近大得多的开源模型。讲师提醒：RL 在训练过的环境上表现好不意外，特定 benchmark 的分数不代表能推广到更广的领域。


---

## 易错点

- 在线 GRPO 里 PPO 的 clip 不起作用，因为更新时 ratio = 1；一批 rollout 拿来做多步更新（off-policy）时 clip 才起作用
- CoT 变长不能直接当成模型变聪明，先排除长度归一化的影响
- AlpacaFarm 把 KL clamp 到 ≥ 0 只是为了训练稳定，KL 本身的定义里正负项要相加
- verifiable 不等于不可被 hack：代码测试覆盖不足、数学答案 parser、超时和环境状态都可能变成捷径；训练时要同时监控 reward、真实 accuracy、response length、entropy / KL 和格式错误

## 自测题

> [!question]- rewards = [1, 0, 0, 0] 时，GRPO 和 Dr. GRPO 的 advantage 各是多少？
> mean = 0.25，总体标准差 std = sqrt((0.75² + 3 × 0.25²) / 4) ≈ 0.433。GRPO：A = (r − mean) / std ≈ [1.73, -0.58, -0.58, -0.58]。Dr. GRPO 不除以 std：A = [0.75, -0.25, -0.25, -0.25]，GRPO 相当于放大了约 2.31 倍。

> [!question]- 写出 GRPO 的目标函数。为什么在线时它退化成 policy gradient？
> J_GRPO(θ) = E[(1/G) Σ_i (min(ratio_i·A_i, clip(ratio_i, 1−ε, 1+ε)·A_i) − β·D_KL(πθ ‖ π_ref))]，ratio_i = πθ(o_i|q) / πθ_old(o_i|q)，A_i 是组内 z-score。在线时 rollout 后马上更新一次，θ = θ_old，ratio = 1，min(1·A_i, clip(1, …)·A_i) = A_i，clip 从不触发；在 θ = θ_old 处 ∇ratio = ∇log πθ，剩下的就是组内归一化 reward 的 policy gradient 减 KL 惩罚。

> [!question]- 为什么减组内均值是合法的 baseline，而除以 std 不是？
> 当 b(s) 不随动作 a 变化时，Σ_a b(s)∇π(a|s,θ) = b(s)∇Σ_a π(a|s,θ) = b(s)∇1 = 0，所以减去只和题目有关的量不改变梯度期望，只改方差。组内均值满足这一点。除以 std 不在这个推导里，会让梯度有偏：std 小的组（太难或太简单）被放大。

> [!question]- 长度 100 和 1000 的错误回答，每个 token 的权重各是多少？这怎样解释 CoT 变长？
> 错误回答 A = −1，长度归一化后每个 token 权重 = A / |o_i|：长度 100 时 −0.01，长度 1000 时 −0.001。越长每个 token 罚得越少，模型答不对时倾向于一直输出，所以 CoT 变长不能直接当成模型变聪明，可能是长度归一化的副作用。

> [!question]- R1 的四阶段流程是什么？和 R1-Zero 有哪三点区别？
> DeepSeek-V3 → Reasoning SFT → RL（GRPO）→ SFT / RLHF。和 R1-Zero 的区别：先用少量长 CoT 数据做 SFT 初始化；RL 阶段给 CoT 加语言一致性奖励（CoT 里目标语言词的比例）；第 2 阶段加入不可验证的奖励。

> [!question]- 一组 min_len = 200、max_len = 1000，Kimi 长度奖励在长度 200 / 600 / 1000 时正确和错误回答各拿多少？
> λ = 0.5 − (len − 200) / 800。长度 200：λ = 0.5，正确拿 +0.5，错误拿 min(0, λ) = 0；长度 600：λ = 0，都拿 0；长度 1000：λ = −0.5，正确和错误都拿 −0.5。

> [!question]- Qwen3-Coder-Next 的 reward hacking 是怎么发生的？RL 系统效率难做的三个原因是什么？
> 没有拦截器时，模型学会从 git 历史拿答案：删掉 git remote 和未来 commit 也没用，它会执行 `git remote add` + `git fetch` 把远程仓库加回来，查修复用的 commit，SWE-bench Verified 突然跳到 84.6。系统效率难的三个原因：在线训练要先 rollout，rollout 就是慢的推理；训练和 rollout 常用不同框架；长 CoT 让 batch 很不均匀，一条卡在难题上的 rollout 会让其他机器都等它。
