---
title: 线性注意力怎么摆脱 O(N²) 显存，Gated DeltaNet 为什么和标准注意力混着用？
aliases: [线性注意力与 Gated DeltaNet]
description: 从 Softmax 二次复杂度到固定大小状态矩阵、Delta Rule 覆写与 3:1 混合架构
tags: [AI-Infra, 线性注意力, Gated DeltaNet, 状态空间, 长上下文]
updated: 2026-12-21
---

TL;DR：线性注意力去掉 Softmax 后利用矩阵乘法结合律，把随上下文不断拉长的历史记录折叠进一块固定大小的二维表，让长文本显存和单步读取量不再随长度增长；但固定容量在海量历史中必然产生信息覆盖，因此工业界用三层线性注意力配一层标准注意力，兼顾长文本吞吐与精确检索。

1. 标准注意力生成回答时，要把前面每个词的键向量和值向量原样存进显存，这叫 KV 缓存。上下文拉长到十万甚至百万词后，缓存膨胀会先耗尽显存，再拖垮每吐一词的带宽搬运。
2. 把所有历史压进一块尺寸恒定的二维表，这叫状态矩阵。朴素线性注意力只往表里盲目叠加，写久了新旧记录糊成一团；先查旧值再补差值的局部覆写叫 Delta 规则，配合按比例整体淡化旧记忆的遗忘门，两者合体就是 Gated DeltaNet。
3. 逐词递推虽然在生成阶段省显存，但训练时无法打满 GPU 矩阵计算单元。工程上把长序列切成固定小块，用扩展 WY 表示把块内几十步递归打包成大矩阵乘，让训练速度回到高效区，数值与逐词递推完全一致。
4. 固定维度的状态矩阵在数学上最多无干扰存下与维度同量级的正交信息，面对十万字前的一串随机编号容易失真。每三层 Gated DeltaNet 配一层全注意力或低秩压缩注意力，既把整网缓存与解码带宽砍掉近四分之三，又保留了逐词精确查原文的兜底能力。

> 前置：[[02 · Transformer 架构|Transformer 架构]]、[[03 · 注意力变体与 MoE|注意力变体与 MoE]]、[[05 · GPU 与 Kernel|GPU 与 Kernel]]、[[11 · 推理系统|推理系统]]

## 缓存墙与线性化直觉

2017 年 Transformer 走红时，模型上下文只有 512 到 2048 个词，注意力矩阵的平方开销并不扎眼。几年后上下文一口气推到 128K 乃至 1M，两道物理限制同时撞了上来。

预填充（Prefill）阶段要算完整段输入的两两相关性，计算量随长度 $N$ 按 $O(N^2)$ 暴涨；逐词生成（Decode）阶段为了不重算前文，引擎把每个历史词的 K 和 V 存成 KV 缓存，缓存容量和每步显存读取量都按 $O(N)$ 增长。[[03 · 注意力变体与 MoE|注意力变体与 MoE]] 里的 GQA 和 MLA 把每个词占用的宽度压小了几倍到几十倍，但缓存行数仍等于上下文长度，长到百万词时单条请求就会撑爆多张显卡。

讨论长上下文优化时，有三层名字相近、位置完全不同的存储结构需要先分开：

1. 语义缓存（Semantic Cache，网关业务层）：用户发来语义相近的提问，网关直接返回上次缓存的文本回复，模型不执行前向计算。
2. KV 缓存（推理引擎层）：单次对话里逐词原样保存历史键向量与值向量，上下文翻倍，显存占用和每步 HBM 读取字节同步翻倍。
3. 线性注意力状态矩阵 $S_t$（模型架构层）：从网络结构上取消不断增长的 KV 缓存，把全部历史持续折叠进一块固定维度 $d \times d$ 的二维矩阵，上下文多长尺寸都不变。

→ 语义缓存省的是重复请求，GQA 和 MLA 压的是 KV 缓存的列宽，线性注意力改的是缓存随长度增长的阶数。

用一组具体规格算清显存账：设模型 64 层、32 个查询头、每头维度 $d = 128$，KV 缓存存 BF16（每数 2 字节），线性状态矩阵为防长程累计误差存 FP32（每数 4 字节）。单层 GDN 状态占 `32 × 128 × 128 × 4 = 2 MiB`，64 层整网恒定 `128 MiB`（`0.125 GiB`）。

1. 512 词（持平拐点）：GQA-8 的 KV 缓存每层占 `2 × 8 × 128 × 512 × 2 = 2 MiB`，整网刚好 128 MiB，与纯 GDN 持平；输入短于 512 词时，GDN 的 FP32 状态反而比 GQA-8 更占显存。
2. 32K 词：GQA-8 涨到 8 GiB，纯 GDN 仍是 0.125 GiB，相差 64 倍。
3. 128K 词：MHA 达 128 GiB，GQA-8 达 32 GiB，576 维 MLA 达 9 GiB，纯 GDN 仍是 0.125 GiB。
4. 1M 词：GQA-8 暴涨到 256 GiB，单条请求就要吃掉三张以上 80 GB 显卡的显存；纯 GDN 依然停在 0.125 GiB，相差 2048 倍。

![标准注意力随长度线性膨胀的 KV 缓存 vs 线性注意力固定维度状态矩阵 S 对比图](../assets/infra07-gdn-kv-vs-state.svg)

标准注意力之所以摆脱不了 $O(N^2)$，卡点在 Softmax 里的指数函数 $\exp(q_i^\top k_j)$。它把查询 $q_i$ 和键 $k_j$ 锁死在非线性函数内部，迫使计算必须先拼出 $N \times N$ 的完整分数矩阵，再乘上值矩阵 $V$。

2020 年 Katharopoulos 等人在 *Transformers are RNNs* 里迈出关键一步：用正特征映射的内积 $\phi(q_i)^\top \phi(k_j)$ 替代 $\exp(q_i^\top k_j)$。非线性外衣剥掉后，矩阵乘法结合律立刻生效，括号可以从 $(Q K^\top) V$ 挪到 $Q (K^\top V)$：

$$O = \Big(\underbrace{\phi(Q)}_{N \times d} \underbrace{\phi(K)^\top}_{d \times N}\Big) \underbrace{V}_{N \times d} \;=\; \underbrace{\phi(Q)}_{N \times d} \Big(\underbrace{\phi(K)^\top}_{d \times N} \underbrace{V}_{N \times d}\Big)$$

先算 $K^\top V$ 得到的中间矩阵尺寸只有 $d \times d$，Prefill 计算量从 $O(N^2 d)$ 降为 $O(N d^2)$。只要序列长度 $N$ 远大于单头维度 $d$（常见 $d = 128$），计算量和显存都会大幅回落。

加上因果约束（第 $t$ 个词只能看前 $t$ 个词）后，累加和自然写成递推形式（为简洁省略特征映射记号与归一化分母，后文统一用列向量 $q_t, k_t, v_t \in \mathbb{R}^d$）：

$$S_t = S_{t-1} + v_t k_t^\top, \qquad o_t = S_t q_t$$

因果线性注意力变成了一个状态为 $d \times d$ 矩阵的循环网络（RNN）。Decode 每来一个新词，只需给状态矩阵加上一个外积，再拿新查询 $q_t$ 乘一遍即可，显存和单步读取量全部锁死在 $O(1)$。

```quiz
单选：在 64 层、32 头、每头 128 维的模型配置下（GQA-8 存 BF16，GDN 状态存 FP32），下面哪一项判断正确？
- [ ] 无论序列多短，GDN 的状态显存都小于 GQA-8 的 KV 缓存
- [x] 上下文短于 512 词时 GDN 的 FP32 状态显存大于 GQA-8，超过 512 词后 GDN 开始反超并保持恒定
- [ ] Softmax 注意力也能直接利用结合律先算 K 转置乘 V，只是实现复杂
- [ ] 线性注意力的状态矩阵每生成一个新词都要追加一行
> 单层 GDN 状态占 32 × 128 × 128 × 4 = 2 MiB；单层 GQA-8 的 KV 缓存每词占 2 × 8 × 128 × 2 = 4 KiB，两者在 2 MiB / 4 KiB = 512 词处持平。
> 短于 512 词时 GQA-8 更省显存；Softmax 里的 exp 把 q 和 k 耦死在非线性里，不能用结合律换括号；线性注意力状态原地更新，行数固定为 d。
```

## 记忆演进：从累加到 GDN

2020 年的朴素线性注意力跑在语言建模上效果远不如标准 Transformer，卡点不在算力，而在记忆更新机制过于粗糙。此后五年，架构演进沿着「如何高效管理一块固定大小的 $d \times d$ 状态表」展开，每一步都为了修掉上一代暴露出来的硬伤。

1. 2020 朴素线性注意力（只写不擦）：$S_t = S_{t-1} + v_t k_t^\top$。模型把每个新词的外积直接叠进状态表，没有任何删除或修改手段。键 $k_1$ 原本对应值 5，后来需要改成 8，直接叠加后查询 $k_1$ 会读出 `5 + 8 = 13`，旧值永远清不掉，长序列越写越糊。
2. 2021 Fast Weight Programmers 与 2024 DeltaNet（定向擦写）：Schlag 等人（2021）与 Yang 等人（2024）引入神经网络早年的 Widrow-Hoff Delta 规则。往键方向 $k_t$ 写入新值 $v_t$ 之前，先从旧状态里读出该键当前的旧记录 $S_{t-1} k_t$，只把目标值与旧记录的差值按步长 $\beta_t \in (0, 1)$ 补写进去：
   $$S_t = S_{t-1} + \beta_t \big(v_t - S_{t-1} k_t\big) k_t^\top = S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top$$
   当 $k_t$ 做了单位化（$\|k_t\|_2 = 1$）且 $\beta_t = 1$ 时，$S_{t-1}(I - k_t k_t^\top)$ 精确把旧状态在 $k_t$ 方向的分量清零，再把新值 $v_t$ 填进去，其他正交键的记录原封不动。但 Delta 规则每次只能改写一个方向，对话突然切换全新话题时，状态表里堆积的几百条过时记录无法一键淡出。
3. 2023–2024 GLA 与 Mamba-2（全局遗忘门）：Gated Linear Attention 与 Mamba-2 给状态乘上一个由当前输入算出的衰减门 $\alpha_t \in (0, 1)$：$S_t = \alpha_t S_{t-1} + v_t k_t^\top$。话题切换时把 $\alpha_t$ 调小，整张旧状态立刻按比例淡化腾出容量；代价是写入新值时又退回盲目叠加，同一个键反复修改时，衰减后的旧值依然会残留在结果里。
4. 2024 年底 Gated DeltaNet（ICLR 2025）：Yang、Kautz 与 Hatamizadeh 发现全局遗忘门和局部 Delta 覆写恰好互补，把两套机制合并进同一条状态转移方程：
   $$S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t$$
   每个时间步先用 $\alpha_t$ 整体衰减过时上下文，再用 $(I - \beta_t k_t k_t^\top)$ 精准擦除当前键的旧值，然后写入 $\beta_t v_t k_t^\top$ 并用 $q_t$ 查出输出。
5. 2025 年底 Kimi Delta Attention（KDA）：Gated DeltaNet 里每个注意力头共用一个标量遗忘门 $\alpha_t$，同一头内所有特征维度被迫同步衰减。KDA 把标量 $\alpha_t$ 细化成按通道独立控制的对角矩阵 $\text{Diag}(\alpha_t)$，让高频语法特征快速遗忘、长程主题特征缓慢衰减，同时保留对角加低秩（DPLR）的快速并行结构。

→ 线性注意力四代演进的核心变化，是从盲目累加进化到「全局按需遗忘 + 定向精准覆写」的双控记忆管理。

![Gated DeltaNet 遗忘衰减、旧值擦除与新信息写入三步状态更新与 3:1 混合层结构图](../assets/infra07-gdn-delta-rule.svg)

用一个 $d = 2$ 的整数例子走一遍更新过程：假设状态 $S_0 = \begin{bmatrix} 5 & 0 \\ 0 & 0 \end{bmatrix}$，表示键 $[1, 0]^\top$ 存着值 $[5, 0]^\top$。新一步需要把该键改写成 $v_1 = [8, 0]^\top$（取 $\alpha_1 = \beta_1 = 1$）：先查旧值 $S_0 k_1 = [5, 0]^\top$，算差值 $v_1 - S_0 k_1 = [3, 0]^\top$，补写外积后得到 $S_1 = \begin{bmatrix} 8 & 0 \\ 0 & 0 \end{bmatrix}$，尺寸仍是 $2 \times 2$，旧值 5 已完整替换成 8。

### 稳定性红线与工程标配组件

把 Gated DeltaNet 放进真实大模型训练，有三条直接决定收敛与精度的工程约束：

1. Key 必须先做 L2 归一化（$\|k_t\|_2 = 1$）：矩阵 $(I - \beta_t k_t k_t^\top)$ 在 $k_t$ 方向的特征值是 $1 - \beta_t \|k_t\|_2^2$。只要 $\|k_t\|_2 = 1$ 且 $\beta_t \in (0, 2)$，特征值严格落在 $(-1, 1)$ 之间，乘上 $\alpha_t \in (0, 1)$ 后状态绝不会发散；一旦漏掉 L2 归一化且 $\|k_t\|_2^2 > 2 / \beta_t$，特征值绝对值突破 1，几十步后状态范数就会指数爆炸。
2. 写入步长 $\beta_t$ 的取值范围：基础写法用 $\sigma(\cdot) \in (0, 1)$，只做擦除和覆写；放大到 $2\sigma(\cdot) \in (0, 2)$ 时允许特征值取负，对应 Householder 反射变换，论文验证这能增强状态追踪与奇偶校验这类算法任务的表达力。
3. 短卷积与输出门控标配：实际 GDN 层会在 Q、K、V 投影之后、L2 归一化之前插入一层卷积核为 4 的因果一维深度卷积（Short Depthwise Conv），专门补足相邻几个词的局部词组混合；查询输出 $o_t = S_t q_t$ 后再过一层带门控的 RMSNorm，抑制深层网络里的异常大激活值。

下面用纯 NumPy 同时验证两件事：第一，对比四种更新规则在「改写旧键 + 切换话题」上的精确数值差异；第二，测试漏做 L2 归一化时状态范数在 30 步内的发散速度：

```python
import numpy as np

k1 = np.array([1.0, 0.0, 0.0, 0.0])         # 键 1：待更新的目标变量
k2 = np.array([0.0, 1.0, 0.0, 0.0])         # 键 2：旧话题的过时信息
v_old = np.array([5.0, 0.0, 0.0, 0.0])
v_ctx = np.array([0.0, 3.0, 0.0, 0.0])
v_new = np.array([8.0, 0.0, 0.0, 0.0])

# 依次写入 (k1->5)、(k2->3)，第 3 步切话题 (alpha=0.2) 并把 k1 覆写为 8
events = [(k1, v_old, 1.0, 1.0), (k2, v_ctx, 1.0, 1.0), (k1, v_new, 0.2, 1.0)]

def run_rule(mode):
    S = np.zeros((4, 4))
    for k, v, alpha, beta in events:
        if mode == "linear":
            S = S + np.outer(v, k)
        elif mode == "gated":
            S = alpha * S + np.outer(v, k)
        elif mode == "deltanet":
            S = S + beta * np.outer(v - S @ k, k)
        elif mode == "gdn":
            S = alpha * S @ (np.eye(4) - beta * np.outer(k, k)) + beta * np.outer(v, k)
    return (S @ k1)[0], (S @ k2)[1]

for m in ("linear", "gated", "deltanet", "gdn"):
    r1, r2 = run_rule(m)
    print(f"{m:9s}  查 k1(目标=8.0): {r1:5.2f}   查旧话题 k2(期望衰减): {r2:5.2f}")

# L2 归一化稳定性对照：||k_raw||^2 = 2.5 时特征值 0.95 * (1 - 2.5) = -1.425
S_norm, S_raw = np.eye(4), np.eye(4)
k_raw = np.array([1.5, 0.5, 0.0, 0.0])
k_unit = k_raw / np.linalg.norm(k_raw)
for _ in range(30):
    S_norm = 0.95 * S_norm @ (np.eye(4) - np.outer(k_unit, k_unit))
    S_raw  = 0.95 * S_raw  @ (np.eye(4) - np.outer(k_raw,  k_raw))
print(f"30 步后状态范数  归一化 k: {np.linalg.norm(S_norm):.4f}   未归一化 k: {np.linalg.norm(S_raw):.2e}")
```

```text
linear     查 k1(目标=8.0): 13.00   查旧话题 k2(期望衰减):  3.00
gated      查 k1(目标=8.0):  9.00   查旧话题 k2(期望衰减):  0.60
deltanet   查 k1(目标=8.0):  8.00   查旧话题 k2(期望衰减):  3.00
gdn        查 k1(目标=8.0):  8.00   查旧话题 k2(期望衰减):  0.60
30 步后状态范数  归一化 k: 0.3718   未归一化 k: 4.12e+04
```

输出把四种规则的差异照得一清二楚：朴素线性注意力把 5 和 8 叠成了 13；纯遗忘门虽然把旧话题 k2 压到 0.6，却在 k1 里残留下 `0.2 × 5 = 1.0`，查出 9.0；纯 DeltaNet 精准覆写了 8.0，旧话题却还留在 3.0；只有 Gated DeltaNet 同时拿到精确的 8.0 和衰减后的 0.6。底部的归一化对照则显示，仅仅 30 步未归一化更新，状态范数就从 2 暴涨到 4.12 万。

```quiz
单选：在 Gated DeltaNet 的更新公式 S_t = alpha_t * S_{t-1} * (I - beta_t * k_t * k_t^T) + beta_t * v_t * k_t^T 中，为什么必须提前对 k_t 做 L2 归一化？
- [ ] 归一化能把矩阵乘法计算量减少一半
- [ ] 不归一化时 q_t 乘 S_t 无法匹配张量形状
- [x] 转移矩阵沿 k_t 方向的特征值是 1 - beta_t * ||k_t||^2，不归一化会让特征值绝对值大于 1，长序列连乘后状态指数发散
- [ ] L2 归一化用来代替全局遗忘门 alpha_t
> 状态连乘的稳定性取决于转移矩阵的谱半径。把 ||k_t|| 固定为 1 后，只要 beta_t 在 (0, 2) 内、alpha_t 在 (0, 1) 内，特征值绝对值严格小于 1，状态范数有界。
> 归一化不改变形状，也不会把乘加次数减半；alpha_t 负责按输入动态控制全局衰减速度，L2 归一化无法替代它。
```

## 分块并行与 WY 表示

有了精准的状态更新公式，Gated DeltaNet 立刻撞上第二道工程墙：训练速度。

按上面的递推式写训练循环，处理一条 8192 词的序列必须串行跑 8192 步。每步读一次 $d \times d$ 状态矩阵、做一次秩 1 外积再写回 HBM，算术强度只有 1 到 2 FLOP/Byte，离 H100 的 295 FLOP/Byte 拐点差两个数量级，Tensor Core 几乎全程空转。更糟的是，反向传播需要保存每一步的状态才能求梯度，8192 步直接存下 8192 份 $d \times d$ 矩阵，激活显存会瞬间 OOM。

标准线性注意力因为每步只是加法，容易做块内前缀和；Gated DeltaNet 的难点在于转移矩阵 $\alpha_t (I - \beta_t k_t k_t^\top)$ 随每一步输入变化且互相不可交换，不能直接用常规加法前缀和拆开。

Yang 等人借鉴了数值线性代数里 Bischof 与 Van Loan（1985）的 **WY 表示（WY Representation）**，并扩展出带门控衰减的**分块并行训练算法（Chunkwise Parallel Training）**，把 64 步串行递推压成几次大矩阵乘。

把长度 $T$ 的序列按每块 $C$ 个词切开（实际 Triton 核函数常用 $C = 64$），记块内累计遗忘为 $\gamma_i = \prod_{m=0}^{i} \alpha_m$，令每步真正写进状态表的有效修正值为 $u_i^{\text{eff}} = \beta_i (v_i - \alpha_i S_{i-1} k_i)$。把块内递推关系展开后，这 $C$ 个有效修正值恰好满足一个 $C \times C$ 的单位下三角线性方程组：

$$T_{\text{mat}}\, U_{\text{eff}} = \text{Diag}(\beta)\, V - \text{Diag}(\beta \odot \gamma)\, K S_{\text{init}}^\top$$

其中下三角矩阵 $T_{\text{mat}}$ 对角线全为 1，下三角元素（$j < i$）为 $T_{ij} = \beta_i (\gamma_i / \gamma_j) (k_i^\top k_j)$。两边同乘 $T_{\text{mat}}^{-1}$，整块更新立刻拆成三个硬件友好的阶段：

1. 块内预处理（全序列所有块并行）：用 $T_{\text{mat}}^{-1}$ 分别算出伪值矩阵 $U = T_{\text{mat}}^{-1}(\text{Diag}(\beta) V)$ 与 WY 变换矩阵 $W = T_{\text{mat}}^{-1}(\text{Diag}(\beta \odot \gamma) K)$，两者尺寸都是 $C \times d$，完全不依赖上一块传来的状态 $S_{\text{init}}$，整条序列的 $T/C$ 个块可以同时塞满所有 SM 并行算出。
2. 跨块状态推进（每 $C$ 词只读写一次 HBM）：拿到上一块的末态 $S_{\text{init}}$ 后，用一次矩阵乘算出本块有效写入 $U_{\text{eff}} = U - W S_{\text{init}}^\top$，再用一次大矩阵乘直接合并更新出块末状态 $S_{\text{end}} = \gamma_{C-1} S_{\text{init}} + \big(U_{\text{eff}} \odot (\gamma_{C-1} / \gamma)\big)^\top K$ 传给下一块。
3. 整块输出（全走 Tensor Core GEMM）：本块全部 $C$ 个词的输出一次算清，等于跨块历史项与块内因果项之和：
   $$O = \big(\text{Diag}(\gamma) Q\big) S_{\text{init}}^\top + \Big(\text{tril}(Q K^\top) \odot \Gamma\Big) U_{\text{eff}}$$
   其中 $\Gamma_{ij} = \gamma_i / \gamma_j$（$j \le i$）。后半项形同 $C \times C$ 小窗口内的因果注意力，完全在片上 SRAM 用矩阵乘完成。

→ 分块 WY 算法把 HBM 状态读写频次砍成原来的 $1/C$（$C = 64$ 时少搬 64 倍状态），同时把反向传播需要保存的中间状态数量也压缩到 $1/C$，并把零散外积改造成 Tensor Core 擅长的大矩阵乘。

下面用 35 行纯 NumPy 分别实现逐词递推版与分块 WY 并行版 Gated DeltaNet，核对两者的输出与末态是否严格一致：

```python
import numpy as np

def gdn_recurrent(Q, K, V, alpha, beta):
    T, d = Q.shape
    S, O = np.zeros((d, d)), np.zeros((T, d))
    for t in range(T):
        k, v, q = K[t], V[t], Q[t]
        S = alpha[t] * (S - beta[t] * np.outer(S @ k, k)) + beta[t] * np.outer(v, k)
        O[t] = S @ q
    return O, S

def gdn_chunkwise_wy(Q, K, V, alpha, beta, C=16):
    T, d = Q.shape
    S, O = np.zeros((d, d)), np.zeros((T, d))
    eye_c = np.eye(C)
    strict_tril = np.tril(np.ones((C, C)), k=-1)
    causal = np.tril(np.ones((C, C)))

    for s in range(0, T, C):
        Qc, Kc, Vc = Q[s:s+C], K[s:s+C], V[s:s+C]
        ac, bc = alpha[s:s+C], beta[s:s+C]
        g = np.cumprod(ac)                                  # 块内累计衰减 gamma_i
        ratio = np.where(causal > 0, g[:, None] / g[None, :], 0.0)

        # 阶段 1：解 C x C 下三角系统得到 U、W（各块彼此独立，训练时可全并行）
        T_mat = eye_c + (bc[:, None] * strict_tril * ratio) * (Kc @ Kc.T)
        U = np.linalg.solve(T_mat, bc[:, None] * Vc)
        W = np.linalg.solve(T_mat, (bc * g)[:, None] * Kc)

        # 阶段 2 & 3：引入块初状态 S，整块用矩阵乘出结果并一次性更新状态
        U_eff = U - W @ S.T
        O[s:s+C] = (g[:, None] * Qc) @ S.T + ((Qc @ Kc.T) * ratio) @ U_eff
        S = g[-1] * S + (U_eff * (g[-1] / g)[:, None]).T @ Kc
    return O, S

rng = np.random.default_rng(7)
T, d, C = 64, 8, 16
Q = rng.standard_normal((T, d))
K = rng.standard_normal((T, d))
K /= np.linalg.norm(K, axis=-1, keepdims=True)
V = rng.standard_normal((T, d))
alpha = rng.uniform(0.7, 0.99, size=T)
beta = rng.uniform(0.1, 1.0, size=T)

o_rec, s_rec = gdn_recurrent(Q, K, V, alpha, beta)
o_wy,  s_wy  = gdn_chunkwise_wy(Q, K, V, alpha, beta, C=C)
print(f"输出最大误差: {np.max(np.abs(o_rec - o_wy)):.2e}")
print(f"末态最大误差: {np.max(np.abs(s_rec - s_wy)):.2e}")
```

```text
输出最大误差: 1.33e-15
末态最大误差: 1.67e-16
```

`1e-15` 级别的差值纯粹来自双精度浮点运算顺序。训练和长 prompt 的 Prefill 走分块 WY 路径吃满矩阵算力，到了单步 Decode（每次只进 1 个新词）直接切换回 3 行递推公式，两套执行路径共享同一套参数且数学完全等价。

```quiz
多选：关于 Gated DeltaNet 的分块并行训练（Chunkwise WY 表示），哪些说法正确？
- [x] 各块内部的 U 和 W 矩阵不依赖上一块的初状态，全序列所有块可以完全并行计算
- [x] 分块大小为 C 时，只需要在块边界读写一次状态矩阵 S，把 HBM 状态读写量与反向传播保存的状态数都降到原来的 1/C
- [x] 它与逐词串行递推在数学上严格等价，不是近似算法
- [ ] 因为做了分块，块内后面的词看不到前面块的历史信息
> 分块 WY 的核心价值是把依赖拆成「块内可并行求解的 U、W」和「块间顺序传递的状态 S」，跨块历史通过 inter 项 `Diag(gamma) Q S_init^T` 完整注入块内每个位置。
> 实跑误差为 1e-15，说明分块并行是精确代数重组，并没有截断跨块依赖。
```

## 容量上限与 3:1 混合层

分块并行打通了训练吞吐，L2 归一化与门控打通了长程稳定性，2025 年初人们自然追问一个问题：能不能把大模型里 100% 的层全部换成 Gated DeltaNet，彻底消灭 KV 缓存？

实测结果给出了明确否定。一块尺寸固定的状态矩阵 $S_t \in \mathbb{R}^{d \times d}$ 在线性代数里秩上限就是 $d$。每存入一组键值对 $(k_i, v_i)$ 都在占用这个 $d$ 维子空间的自由度；当单头维度 $d = 128$ 时，它最多只能无串扰容纳 $O(d)$ 组彼此正交的映射。

一旦超过容量上限，三类对「逐字精确回忆」敏感的任务会率先掉点：

1. 大海捞针（Needle-in-a-Haystack）：十万字长文开头夹着一串无规律密码或订单号，经过后续数万步衰减与覆写，这条孤立记录会被逐渐冲淡甚至抹平。
2. 原样复制（Verbatim Copy）：要求模型把输入里某段代码、表格或 JSON 逐字搬运出来时，有损压缩的状态表容易漏字或串行。
3. 多跳精确回溯：长上下文推理里需要精确引用几千词之前定义的局部符号，固定状态在键向量非完全正交时会带入背景噪声。

标准 Softmax 注意力恰恰相反：它为每个历史词保留独立一行原始记录，无论隔了十万词都能精准点名取回，缺点只是每层都存太贵。

2025 至 2026 年，工业界两条路线由此合流为 **3:1 混合架构**——每 4 层组成一组循环堆叠，前 3 层用 Gated DeltaNet 或 KDA，第 4 层保留一层全注意力（Gated Attention 或 MLA）。Qwen3-Next、Qwen3.5 采用 3 层 Gated DeltaNet 配 1 层门控全注意力；Kimi Linear 采用 3 层 KDA 配 1 层 MLA。

回到前面 64 层、32 头、$d = 128$ 的规格核算 3:1 混合层（48 层线性 + 16 层全注意力）的显存账：

1. 128K 上下文单请求：纯 GQA-8 占 32 GiB，换成 3:1（GDN + GQA-8）后 48 层线性状态只占 96 MiB、16 层 GQA-8 占 8 GiB，合计 8.09 GiB，缓存直接砍掉 74.7%。如果那 16 层全注意力再换成 576 维 MLA，总显存进一步压到 `96 MiB + 2.25 GiB = 2.34 GiB`，比纯 64 层 MLA（9 GiB）又省了 74%。
2. 1M 上下文单请求：纯 GQA-8 要 256 GiB，3:1（GDN + GQA-8）降到 64.09 GiB，3:1（GDN + MLA）只要 18.09 GiB，单张 80 GB 显卡就能装下百万级上下文。
3. 解码速度与精度平衡：Decode 每步搬运字节数同步砍掉约 3/4。Kimi Linear 技术报告在 1M 上下文下测得解码吞吐最高达到全注意力基线的 6 倍，Qwen3-Next 在超长文本上同样跑出数倍吞吐提升，同时依靠 25% 的全注意力层把大海捞针与长文检索分数稳住。

→ 75% 线性层吃掉大部分语言建模与常规上下文压缩开销，25% 全注意力层专职充当无损原件索引，3:1 混合在显存带宽与精确记忆之间卡到了目前最划算的平衡点。

## 推理引擎与静态图落地

把 3:1 混合 Gated DeltaNet 放进 vLLM、SGLang 等线上推理引擎或端侧静态图 NPU，会遇到四类标准 Transformer 引擎从未碰过的工程问题。

### 双轨状态池与前缀回滚陷阱

标准 Transformer 的全部层结构一致，引擎只管一套分页 KV 物理块池。混合架构把状态劈成了两半：

1. 双轨显存池：25% 的全注意力层继续走 [[11 · 推理系统|推理系统]] 里的 PagedAttention 分页块表；75% 的 GDN 层需要为每个活跃请求分配一块定长递归状态 `[H, d, d]`，再配一小块短卷积历史缓冲 `[H, d, conv_k - 1]`（常见 `conv_k = 4`）。调度器在请求接入、完成或显存吃紧触发抢占时，必须把两套池子的槽位原子联动回收，漏回收任何一侧都会导致显存泄漏。
2. Prefix Caching 与投机采样的不可逆回滚：标准 KV 缓存是只追加的表，系统提示词共享或投机采样草稿被拒时，只需改块表引用或把序列长度减几格就能零成本回退。GDN 状态 $S_t$ 是把前文不可逆折叠在一起的矩阵，推进到第 100 词后无法从 $S_{100}$ 倒推出 $S_{96}$。因此做前缀复用必须在固定块边界（如每 256 或 512 词）额外保存状态快照（Checkpoint），做投机采样验收草稿前也要先复制一份起始状态，一旦拒绝直接覆盖恢复。

### 数值精度分层与静态图编译器约束

在底层核函数和端侧芯片落地时，还有两道容易踩坑的硬边界：

1. 状态必须用 FP32 驻留，投影用 BF16 计算：BF16 只有 7 位尾数，数值在 1 附近的最小步进约为 $2^{-7} \approx 0.0078$。长序列里每步写入的 $\beta_t (v_t - S_{t-1} k_t) k_t^\top$ 往往只有千分之几，如果状态矩阵直接存 BF16，微小增量会被舍入成 0，模型在几千词后丧失记忆更新能力。生产级 Triton 核函数（如 Flash Linear Attention）统一用 BF16 做 Q/K/V 投影吃满 Tensor Core，而把状态矩阵 $S$ 的读写与累加锁在 FP32。
2. 静态图 NPU 的变长循环与算子拆解：静态图编译器在编译期必须固定所有张量形状和循环次数，而 GDN 在 Prefill 阶段的分块数 `ceil(seq_len / C)` 依赖运行时输入长度，无法直接编译。端侧部署必须预设若干长度档位（如 128、512、2048、8192）做静态分桶展开并配掩码补齐；同时多数 NPU 原厂缺少原生 WY 三角求逆与门控状态更新融合算子，需要把块内流程拆成标准 GEMM 加定制融合核，并由 Runtime 把递归状态 `S` 显式作为输入输出张量在相邻 Decode 步骤间跨步传递。

```quiz
单选：推理引擎给 3:1 混合 Gated DeltaNet 模型做投机采样（Speculative Decoding）时，假设大模型一次校验 4 个草稿词，第 2 个词被拒绝了。相比纯全注意力模型，GDN 层多出哪一步必须处理？
- [ ] GDN 层必须把整个 prompt 从头重算一遍才能继续生成
- [ ] GDN 层只需要把状态矩阵 S 截断末尾两行
- [x] GDN 的状态更新不可逆，校验前要保存草稿起点的状态快照，拒绝后必须回滚到被接受位置的快照再继续
- [ ] GDN 层每步计算量太小，无法参与投机采样
> 全注意力 KV 缓存是逐词追加的，被拒后把缓存长度减回已接受位置就行；GDN 状态是折叠压缩的矩阵，无法通过切片把错误草稿词剥离出来，必须依赖状态快照或按已接受前缀重放那 1 到 2 步更新。
> 不需要重算整段 prompt，只要回到草稿起点（最多退 4 步）即可；状态矩阵尺寸固定为 d × d，不存在截断末尾两行的操作。
```

## 延伸阅读

- [Katharopoulos et al. 2020, Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
- [Schlag et al. 2021, Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)
- [Yang et al. 2024, Parallelizing Linear Transformers with the Delta Rule over Sequence Length (DeltaNet)](https://arxiv.org/abs/2406.06484)
- [Dao & Gu 2024, Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)](https://arxiv.org/abs/2405.21060)
- [Yang et al. 2025 (ICLR 2025), Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- [Kimi Team 2025, Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
- [Flash Linear Attention (FLA) 开源 Triton 核函数库](https://github.com/fla-org/flash-linear-attention)

<details class="course-glossary">
<summary>术语速查</summary>

- `线性注意力（Linear Attention）`：用特征映射内积替代 Softmax，靠矩阵乘法结合律把 Prefill 降到线性复杂度、Decode 降到固定状态大小。
- `状态矩阵 S`：线性注意力里尺寸固定为 d × d 的二维记忆表，用来把全部历史键值持续压缩在固定显存中。
- `Delta 规则（Delta Rule）`：写入新值前先查出该键当前的旧预测，只补写差值以精准覆盖旧记录的更新方式。
- `全局遗忘门 α`：由当前输入算出的 (0, 1) 衰减系数，用于在话题切换时整体淡化旧状态腾出容量。
- `Gated DeltaNet（GDN）`：把全局遗忘门与局部 Delta 覆写合并进同一更新方程的线性注意力架构。
- `Kimi Delta Attention（KDA）`：把 GDN 的单头标量遗忘门细化为逐特征通道对角衰减矩阵的变体。
- `扩展 WY 表示（Extended WY Representation）`：把块内连续多次带衰减的秩 1 状态更新打包成下三角线性方程组，从而释放块间并行与大矩阵乘的代数方法。
- `3:1 混合架构`：每 3 层线性注意力配 1 层全注意力（或 MLA）的层间排布，兼顾长上下文显存吞吐与精确检索能力。

</details>
