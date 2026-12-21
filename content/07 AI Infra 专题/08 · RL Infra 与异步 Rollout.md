---
title: 大模型强化学习训练为什么总卡在采样和权重同步？
aliases: [RL Infra 与异步 Rollout]
description: GRPO/DAPO 训推协同、长尾 Rollout 拖慢、权重重分片 Resharding 与异步流水线
tags: [AI-Infra, RL-Infra, GRPO, Rollout, veRL, 强化学习]
updated: 2026-12-21
---

TL;DR：大模型强化学习要把同一批显卡反复切在「慢速逐词生成」和「重型并行训练」两种相反负载之间，长回复拖住整批进度，参数切分格式又不通用，算力大多耗在等待和搬运上。

1. 强化学习每走一步，都要先让模型自己生成一批回答再拿去算梯度，这步在线生成叫采样（Rollout）。同步模式下，只要这批里有一条超长回答还没写完，其余所有显卡都得干等，集群有效忙时经常跌到三成以下。
2. 为了装下训练时的优化器状态，训练框架会把参数打散切成细片；为了加快生成速度，推理引擎又要求把几个小矩阵拼成大块并少切几份。每更新完一次参数，系统必须把权重逐层拼回、重组再传给推理引擎，这叫权重重分片（Resharding）。
3. 解决长尾等待的办法是把采样卡和训练卡拆开，中间放一个有界队列并行推进，这叫异步采样。采样不再卡死训练，但队列里的旧回答来自上一版模型参数，必须限制最大滞后步数并做概率纠偏，防止把模型带偏。
4. 即使权重刚同步完，推理引擎和训练框架算出的同一句词概率仍常出现细微偏差，长序列和混合专家模型里会被一路放大。工程上靠直接传递词号禁止重分词、逐层核对概率差和截断重要性采样来兜底。

> 前置：[[07 · 并行训练|并行训练]]、[[11 · 推理系统|推理系统]]、[[09 · 后训练|后训练]]、[[12 · 多模态|多模态]]

## 训推割裂与算法演进

预训练阶段的数据流是单向且规整的：硬盘里的固定长度文本切块直接喂进 GPU，矩阵又大又方，算力利用率常年稳在 50% 以上。强化学习（RL）进入大模型后训练后，这条规整流水线彻底裂成了两半。

同一套集群必须在两种物理特性完全相反的负载之间来回切换。前半段要让模型自己自回归吐字采样（Rollout），每步只生成 1 个词、长度参差不齐，完全卡在显存带宽；后半段要拿采样出的轨迹算梯度更新参数，矩阵规模大、显存被优化器状态塞满，属于算力与显存容量双密集任务。

### 从 PPO 显存墙到 GRPO / DAPO / GSPO

早期将 RL 引入大模型（如 InstructGPT 时代的 PPO）时，工程上最先撞上的墙是显存容量。标准 PPO 必须同时在显存里驻留 4 个大模型：正在训练的策略模型（Actor）、估计每步价值的评论家模型（Critic）、防止跑偏的参考模型（Reference）和给回答打分的奖励模型（RM）。

Critic 通常与 Actor 同等参数规模，单这一个模块就把静态显存需求翻了一倍，而且在长文本或开放推理任务里，价值网络本身极难训稳。为了拆掉这堵显存墙，后续算法沿着「砍模型、稳方差」的路线连续演进了三代：

1. GRPO（Group Relative Policy Optimization，DeepSeekMath 提出）：直接砍掉 Critic，对同一个问题采样一组 $G$ 条轨迹 $\{o_1, \dots, o_G\}$，拿组内得分均值和标准差算出相对优势 $A_i = \frac{r_i - \text{mean}(\{r\})}{\text{std}(\{r\}) + \epsilon}$。静态显存立刻省近一半，同时把策略偏离惩罚做成显式 KL 正则项，并用无偏非负的 $k_3$ 估计式 $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ 替代直接相减，避免 KL 估计出现负值。
2. DAPO（ByteDance 提出）：解决 GRPO 大规模训练里的三个典型失效点。全对或全错的采样组标准差为 0、梯度全部归零，靠动态过采样（Dynamic Sampling）过滤无效组；标准对称裁剪 `[0.8, 1.2]` 会把低概率好动作剪死引发策略熵塌缩，改为非对称裁剪上界（Clip-Higher，如 `[0.8, 1.28]`）；把按样本求平均改为按总有效生成词数求平均（Token-level Loss），消除长短回答之间的梯度权重偏置。
3. GSPO（Group Sequence Policy Optimization，Qwen 提出）：针对长序列和混合专家模型（MoE）里的梯度爆炸问题。GRPO 按单词计算重要性采样比率 $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}\mid \cdot)}{\pi_{\text{old}}(y_{i,t}\mid \cdot)}$，MoE 权重只要微调一点，个别词的专家路由就可能跳变，导致单个词比率暴涨几十倍；GSPO 把比率提升到整句几何平均，让比率粒度与整句奖励 $A_i$ 匹配：

$$s_i(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid q, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid q, y_{i,<t})}\right)$$

相比之下，离线偏好优化算法 DPO 通过闭式推导把奖励隐式写进策略概率比里，完全省掉在线 Rollout 与奖励模型，适合静态单轮偏好修正。但离线负样本一旦固定，策略迭代几步后错误分布就会漂移，即便改用当前模型自采样构造负样本（On-Policy DPO），依然覆盖不了需要多轮试错、代码沙箱验证或连续环境交互的任务，因此复杂推理与实时交互仍离不开在线 GRPO/PPO 闭环。

### 单控制器与混合引擎主干

算法砍掉了 Critic，工程框架还需要把分布式训练引擎（FSDP / Megatron）和高性能推理引擎（vLLM / SGLang）拧进同一套调度循环。以 veRL（HybridFlow）和 OpenRLHF 为代表的主流架构采用「单控制器 + 混合工作组」模式：一个 Ray 主控进程像写单机脚本一样编排全局数据流，底层由分布式 WorkerGroup 并行执行。

```mermaid
flowchart LR
    R["1. Rollout 采样<br/>vLLM/SGLang 生成 G 条轨迹"] --> S["2. Reward 与 Ref<br/>规则/RM 打分 + 参考概率"]
    S --> U["3. 优势与更新<br/>FSDP/Megatron 反向更新"]
    U --> W["4. 权重重分片同步<br/>IPC/NCCL 推回推理引擎"]
    W --> R
```

→ 每一轮 RL 迭代都必须走完「采样 → 打分与参考前向 → 训练更新 → 权重同步」闭环，其中第一步 Rollout 与第四步 Weight Sync 构成了整套系统最核心的性能瓶颈。

```quiz
多选：关于 GRPO、DAPO 和 GSPO 在大模型强化学习中的作用，下面哪些说法正确？
- [x] GRPO 通过对同一问题采样一组轨迹并做组内标准化，省掉了与 Actor 等大的 Critic 模型
- [x] DAPO 的 Dynamic Sampling 用于剔除全对或全错、组内标准差为 0 的无效样本组
- [x] GSPO 将重要性采样比率改为序列级几何平均，能抑制 MoE 路由跳变带来的单词梯度尖峰
- [ ] GRPO 使用的 k3 KL 估计式允许单步出现负值以抵消方差
> GRPO 砍掉 Critic 省去近一半静态显存；DAPO 用动态过滤解决零方差组浪费梯度的问题，并用 Clip-Higher 缓解熵塌缩；GSPO 用整句几何平均比率匹配序列级奖励，大幅压低 MoE 长轨迹方差。
> k3 估计式 exp(ref - new) - (ref - new) - 1 在数学上恒大于等于 0，正是为了消除朴素 log 差值可能为负导致的 KL 失真。
```

## 同步长尾与异步流水线

实际线上跑推理模型或长上下文多模态 RL 时，Rollout 阶段往往吃掉整轮迭代 60%–80% 的挂钟时间。原因不止在于逐词生成本身卡在显存带宽，更致命的是生成长度服从剧烈的长尾分布。

一个 64 条请求的批次里，60 条常规回答可能 3–5 秒就吐完了，剩下的 1 条长思维链或长语音轨迹要跑满 40 秒。在同步 RL 架构下，全部 GPU 必须在同步屏障前死等最后一条轨迹结束，才能集体切进训练态算梯度。

![同步 RL 训练被最长 Rollout 气泡卡住 vs 异步 Rollout 与训练重叠执行时序对比图](../assets/infra07-rl-sync-vs-async.svg)

为了捅破这个木桶效应，工程上把同步串行拆成**异步 Rollout 流水线**：一部分卡专职跑 vLLM/SGLang 持续采样，另一部分卡专职跑 FSDP/Megatron 持续训练，两者之间用有界缓冲队列（如 TransferQueue / Replay Buffer）解耦。采样引擎里任何一条短轨迹一结束，槽位立刻接进下一条新问题，不再被同一批里的长尾请求锁死。

下面用同等 8 卡算力预算做一次数值模拟：一边是 8 卡同步共卡轮流做采样和训练，另一边把同一批 8 张卡拆成 6 卡持续异步采样 + 2 卡持续训练，对比 20 步下来的真实挂钟时间与利用率：

```python
import random

rng = random.Random(42)
decode_tps = 80.0       # 单条轨迹平均吐字速度 (tok/s)
train_8gpu = 3.0        # 8 卡做一次梯度更新耗时 (s)
sync_time = 1.5         # 权重重分片与同步耗时 (s)

def sample_lens(n=64):
    # 90% 常规回复 (200~600 tok)，10% 长思维链长尾 (1800~4000 tok)
    return [rng.randint(1800, 4000) if rng.random() < 0.1 else rng.randint(200, 600) for _ in range(n)]

steps = 20
sync_wall, sync_busy_gpu_s = 0.0, 0.0
roll_6gpu_t, train_2gpu_t = 0.0, 0.0

for _ in range(steps):
    times = [L / decode_tps for L in sample_lens(64)]
    roll_wall = max(times)                     # 同步卡在整批最长的一条轨迹
    sync_wall += roll_wall + train_8gpu + sync_time
    sync_busy_gpu_s += 8 * (sum(times) / 64 + train_8gpu)
    # 异步 6 卡持续动态补槽不干等长尾，均摊耗时按 8/6 折算；2 卡训练按 8/2 折算
    roll_6gpu_t += (sum(times) / 64) * (8 / 6)
    train_2gpu_t += train_8gpu * (8 / 2) + sync_time

async_wall = max(roll_6gpu_t, train_2gpu_t)
sync_util = sync_busy_gpu_s / (8 * sync_wall) * 100
print(f"同步共卡 8 卡  | 20 步耗时 {sync_wall:6.1f} s | GPU 有效忙时 {sync_util:4.1f}%")
print(f"异步分离 6+2卡 | 20 步耗时 {async_wall:6.1f} s | 采样侧 {roll_6gpu_t:5.1f} s, 训练侧 {train_2gpu_t:5.1f} s")
print(f"同等 8 卡算力下端到端加速比: {sync_wall / async_wall:.2f}x")
```

```text
同步共卡 8 卡  | 20 步耗时  964.4 s | GPU 有效忙时 22.5%
异步分离 6+2卡 | 20 步耗时  270.0 s | 采样侧 209.7 s, 训练侧 270.0 s
同等 8 卡算力下端到端加速比: 3.57x
```

10% 的长尾样本就把同步模式的有效忙时压到了 22.5%。拆成 6+2 异步分离后，哪怕训练卡缩水到 2 张、单步更新时间变长 4 倍，总耗时反而从 964.4 秒降到 270.0 秒，提速超过 3.5 倍。

### 异步引入的新代价：策略陈旧性与治理

异步流水线抹平了长尾气泡，新问题随之浮出水面：训练器从队列里取出的轨迹，是旧版本策略 $\pi_{\theta_{t-k}}$ 在几步前采出来的，样本变成了偏离当前策略的 off-policy 数据。这种版本滞后叫**策略陈旧性（Staleness）**，一旦滞后过大，重要性采样比率剧烈偏离 1，策略梯度会直接把模型拉崩。

生产级异步框架靠四项机制兜住陈旧度：

1. 最大滞后丢弃（`max-staleness`）：给每条轨迹打上生成时的模型版本号，超过允许的版本差（如落后超过 2–4 步）直接丢弃不进训练。
2. 背压限流（Backpressure）：给缓冲队列设固定容量上限，训练侧消费变慢时队列满载，自动暂停 Rollout 接新任务，防止旧样本越积越多撑爆内存。
3. 运行中更新（In-flight Weight Update）或长尾抢占：部分框架允许训练端异步推送新权重给正在运行的采样池，或对超过时间阈值的极端长尾请求直接截断重采。
4. 重要性采样与裁剪校正：保留采样时的真实 `old_logprobs`，在策略梯度里严格按新旧概率比做加权和上下界裁剪。

→ 同步与异步的取舍取决于长度方差：回复长度整齐的短文本任务用同步共卡最省事；只要长思维链、代码多轮执行或音视频长度方差拉大，异步解耦加上限控制就能把集群利用率抬高数倍。

```quiz
单选：把同步 RL 改造成异步 Rollout 后，长尾气泡大幅下降，但系统引入了新的稳定性隐患。这个隐患及对应治理手段是什么？
- [ ] 显存碎片率升高，需要把 FSDP 换成纯数据并行
- [x] 队列样本来自旧版本策略（Staleness），需要用最大滞后丢弃、队列背压限流和重要性采样校正
- [ ] 奖励模型无法并行计算，必须退回离线 DPO
- [ ] KV 缓存失效，必须关闭 Prefix Caching
> 异步解耦后 Rollout 与 Trainer 进度不同步，消费者拿到的轨迹来自历史版本参数，滞后过大会引发梯度偏移；工程上靠版本号阈值丢弃过期样本、有界队列背压防止囤积，并配合重要性采样裁剪控稳。
> 显存碎片主要来自共卡切换；异步反而有利于把奖励计算一起解耦；同组采样依然能复用 Prefix Caching。
```

## 共卡显存与权重重分片

不管同步还是异步，只要进入真实集群部署，工程师立刻会碰到两道硬件硬题：训推两套引擎要不要共卡放进同一批 GPU？参数每次更新完，怎么从训练引擎高速搬进推理引擎？

### 共卡显存账与释放陷阱

中小规模集群最常用**共卡模式（Colocated）**，同一批 GPU 分时跑 Rollout 和 Train，彻底避免分离模式下训推卡数配比不准造成的静态闲置。以 8 张 80 GB 显存 GPU 跑一个 9B 模型做 GRPO 为例，先算清两态的显存账：

1. 训练态静态底座：Actor 采用混合精度训练，BF16 权重占 `2Φ`、BF16 梯度占 `2Φ`、FP32 AdamW 主权重与一二阶动量占 `12Φ`，合计 `16Φ = 144 GB`，经 8 卡 FSDP 均匀切分后每卡仅占 `18 GB`。参考模型 Ref 只做 BF16 前向推理（`2Φ = 18 GB`），8 卡切分后每卡占 `2.25 GB`。静态底座每卡合计约 `20–22 GB`，余下近 `58 GB` 全部留给前反向动态激活值，配合梯度检查点（Activation Checkpointing）与变长拼接（Sequence Packing）足够跑满吞吐。
2. 采样态显存腾挪：进入 Rollout 前，系统把 FSDP 的 FP32 优化器状态卸载（Offload）到主机 CPU 内存，瞬间把单卡腾出 `60 GB` 以上可用显存。随后唤醒推理引擎（如 vLLM/SGLang，取 `TP = 1` 或 `TP = 2`，BF16 权重仅占 `9–18 GB`），余下空间全部划给 KV 物理块池和前缀缓存，足够同一问题并发采 $G = 8$ 条长序列。
3. 隐蔽的分配器缓存坑：Rollout 结束时调用推理引擎的 `sleep()` 会逻辑释放 KV 块池，但 PyTorch 底层的 `CUDACachingAllocator` 默认把释放出来的显存留在自己的缓存池里，并没有交还给 CUDA 驱动。如果训练引擎跑在独立进程里，下一秒就会因为看不到空闲显存而直接 OOM，必须在切换边界显式调用 `torch.cuda.empty_cache()`。

### 为什么不能裸拷参数：逐层 Resharding 流水线

训推两套引擎的底层参数布局天生异构，绝不能把训练态的显存字节直接覆盖进推理引擎。训练侧为了塞下 `16Φ` 状态与激活，通常采用 FSDP 扁平分片或 Megatron 的 `TP_train × PP`，且线性层权重独立存放（`W_q`、`W_k`、`W_v`、`gate_proj`、`up_proj`）；推理侧为了压低 Decode 延迟、减少层内通信次数，往往用更小的 `TP_infer` 且不开 FSDP/PP，并把相邻矩阵融合成大块 `qkv_proj` 和 `gate_up_proj`。

![训练态（FSDP/TP 切分）到推理态（vLLM/SGLang 权重重分片）显存切换与训推不一致排查图](../assets/infra07-rl-resharding.svg)

同步时也不能对整个模型一次性做全量 `all_gather`，否则单卡会瞬间多吃一整份完整模型权重（如 9B 立刻多占 18 GB，70B 直接多占 140 GB 瞬间 OOM）。标准做法是**按层或按固定大小 Bucket 流水推进**：

1. 收集单层：对当前 Transformer 层调用 FSDP `all_gather(layer)` 凑出该层完整 BF16 权重。
2. 融合重切：按映射表把独立的 `W_q/W_k/W_v` 拼成 `qkv_proj`，再按目标 `TP_infer` 拓扑切出本卡推理分片；如果存在冻结不训的模块（如冻结的视觉编码器），同步表直接跳过。
3. 推送释放：经底层通信通道调用推理引擎的 `load_weights()` 原地覆写，立刻释放本层临时缓冲，再进入下一层。

### 两种底层搬运通道：CUDA IPC vs NCCL Broadcast

把重排好的权重写进推理引擎，底层物理通道按部署拓扑分两条路线：

1. 同卡零拷贝（CUDA IPC）：适用于共卡跨进程模式。靠 Ray 的 `PlacementGroup` 设为 `STRICT_PACK` 配合小数 GPU 配额（如 Trainer 与 Rollout 各分 `0.5` 张卡并绑到同一物理卡），或干脆同进程分时切换。训练进程调用 `cudaIpcGetMemHandle` 导出显存句柄，推理进程用 `cudaIpcOpenMemHandle` 直接在 HBM 内部映射读取，零 CPU 介入、不经 PCIe，秒级完成同步。这一路径最隐蔽的坑在于 PyTorch `CUDACachingAllocator` 会把多个小张量切自同一块大基址显存，导出句柄时必须严格管理基块引用计数，否则某张量提前释放会让对端读到悬空地址。
2. 跨卡与跨机广播（NCCL Broadcast + Bucket）：适用于分离模式或 1 对多推送给多个 Rollout 副本。沿 NVLink 或 InfiniBand RDMA 做集合广播，先把成百上千个零碎参数张量打进 `256 MB–1 GB` 的连续 Bucket 再流水线发射，摊薄内核启动延迟；机间带宽吃紧时可以先量化成 FP8 广播再在推理侧加载，同时必须给训练到推理建立独立的 NCCL 通信组，防止与训练数据并行通信组互相死锁。

→ 共卡靠显存分时腾挪换硬件利用率，分离靠独立通信组和 Bucket 广播换异步重叠；无论哪种拓扑，逐层 Resharding 与显式清缓存都是防 OOM 的底线。

```quiz
多选：共卡模式下，把 FSDP 训练好的 Actor 权重同步给同卡上的 vLLM 推理引擎时，下面哪些做法正确？
- [x] 按层或按固定大小 Bucket 流水线执行 all_gather 与加载，避免整模型一次性聚合导致 OOM
- [x] 按推理侧的矩阵融合格式（如合并 qkv_proj）和目标 TP_infer 重新切分权重
- [x] 推理引擎调用 sleep 释放 KV 缓存后，显式执行 torch.cuda.empty_cache 将缓存池显存还给驱动
- [ ] 把训练态 FSDP 扁平分片的原始显存块直接覆盖进 vLLM 权重指针即可，无需格式转换
> FSDP 与 vLLM 的并行切分维度、矩阵融合布局都不相同，必须逐层聚合、重组、重切后再推送；同时 PyTorch 缓存分配器不会自动归还空闲块给其他进程，必须显式清空缓存防 OOM。
> 直接覆盖原始扁平分片会让矩阵行列布局和张量并行维度全部错乱。
```

## 训推不一致与纠偏机制

不少团队把权重重分片和同步打通后，一跑大规模 GRPO 还是会在几十步后突然 KL 暴涨、曲线崩盘。排查下去常发现一个反直觉的现象：权重明明刚刚同步完，同一条完整轨迹在推理引擎采样时记下的 `old_logprobs`（记作 $\pi_{\text{infer}}$），送进训练引擎再做一次前向算出的 `logprobs`（记作 $\pi_{\text{train}}$），两边数字居然对不上。

这种现象叫**训推不一致（Train-Inference Mismatch）**。它直接污染重要性采样比率 $\frac{\pi_\theta}{\pi_{\text{old}}}$，工程上有四类最高发元凶：

1. 推理量化与训练精度差：Rollout 为了压榨吞吐常开 FP8 权重、FP8 激活或 FP8 KV 缓存，而 Trainer 跑在 BF16。两边量化缩放粒度（逐张量、逐通道或逐块）只要有微小出入，经过几十层矩阵乘和 Softmax 后，误差会逐层放大。
2. 算子实现与并行累加顺序差：推理侧走 PagedAttention 或 FlashInfer 分页核函数，训练侧走 FlashAttention2/3；再加上 `TP_infer` 和 `TP_train` 切法不同，All-Reduce 的浮点加法合并顺序完全改变。浮点数加法不满足结合律，RMSNorm 和 Softmax 的微小尾数漂移会在长序列深层网络里越滚越大。
3. MoE 路由器临界点选错专家：在稀疏混合专家模型里，Top-K 门控打分只要出现 `1e-4` 的浮点偏差，推理和训练就可能在临界点把同一个词派给两个完全不同的 Expert。只要有一个词走错专家，它后面的隐层状态和所有后续词概率都会连锁发散。
4. 重分词模板错位与多模态预处理差：推理引擎吐出的本来是精确的整数 `token_ids`，如果训练侧先解码成字符串，再套一次 Chat Template 重新编码，BPE 合并边界经常发生变化，甚至多出或漏掉结束符 `<|im_end|>`；多模态任务里，只要推理和训练的图像缩放插值算法或音频重采样补齐逻辑略有差异，整段概率都会整体漂移。

### 门禁排雷与截断重要性采样（TIS）

治理训推不一致不能靠猜，工程上按从硬到软三层防御推进：

1. 透传词号禁重编码：Rollout 端直接把生成的原始 `token_ids` 和 `old_logprobs` 传给 Trainer，严禁训练侧做文本反解码再重新分词；多模态预处理统一共用同一份确定性算子。
2. 单样本逐层概率门禁：同步刚结束时，抽一条样本在两边各跑一次前向，检查 `|logp_infer - logp_train|` 最大差值；一旦超标，逐层打印隐层余弦相似度，几分钟就能定位误差是从哪一层或哪个核函数冒出来的。
3. 截断重要性采样（TIS，Truncated Importance Sampling）：高精度算力吃紧、无法把训推做成逐位一致（Bit-exact）时，把两者的系统性偏差直接当成 off-policy 分布漂移来修，在策略梯度前乘上截断权重：

$$\rho_t^{\text{TIS}} = \min\!\left(\frac{\pi_{\text{train}}(y_t \mid y_{<t})}{\pi_{\text{infer}}(y_t \mid y_{<t})},\; C\right)$$

正常词的比率贴近 1，乘上它能无偏修正采样分布偏移；个别词一旦因 FP8 量化或 MoE 路由跳变冒出几十倍极端比率，上界阈值 $C$ 会立刻削平尖峰（部分方案甚至把极端异常词直接置 0 掩码），防止一颗坏词炸毁整批梯度。

下面用纯 Python 数值验证 GRPO 逐词比率、GSPO 序列级比率、DAPO 非对称裁剪、TIS 截断纠偏以及 `k3` 非负 KL 在「单词路由跳变」下的行为差异：

```python
import math

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

# 一组 G=4 条轨迹奖励；第 0 条正优势，含 4 个有效生成词 + 1 个输入占位 (mask=0)
rewards = [1.0, 0.0, 0.0, 0.0]
mean_r = sum(rewards) / len(rewards)
std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
adv = (rewards[0] - mean_r) / (std_r + 1e-8)

# 构造第 0 条轨迹：前 3 词正常微偏，第 4 词触发 MoE 路由跳变 (Δlogp=+3.2)
infer_lp = [-1.0, -1.2, -0.8, -5.0, -0.5]
train_lp = [-1.02, -1.18, -0.81, -1.8, -0.5]
ref_lp   = [-1.05, -1.10, -0.90, -2.0, -0.5]
mask     = [1, 1, 1, 1, 0]

diffs = [clamp(t - o, -20.0, 20.0) for t, o, m in zip(train_lp, infer_lp, mask) if m]
tok_ratios = [math.exp(d) for d in diffs]                  # GRPO 逐词比率
gspo_ratio = math.exp(sum(diffs) / len(diffs))             # GSPO 序列级几何平均
dapo_clipped = [clamp(r, 0.8, 1.28) for r in tok_ratios]   # DAPO Clip-Higher
tis_weights = [min(r, 2.0) for r in tok_ratios]            # TIS 截断纠偏 (C=2.0)

naive_kl = [t - r for t, r, m in zip(train_lp, ref_lp, mask) if m]
k3_kl = [math.exp(r - t) - (r - t) - 1.0 for t, r, m in zip(train_lp, ref_lp, mask) if m]

print(f"组内优势 A_0     = {adv:.3f}")
print(f"GRPO 逐词比率    = {[round(x, 2) for x in tok_ratios]}")
print(f"GSPO 序列级比率  = {gspo_ratio:.2f}")
print(f"DAPO 裁剪后比率  = {[round(x, 2) for x in dapo_clipped]}")
print(f"TIS 截断纠偏权重 = {[round(x, 2) for x in tis_weights]}")
print(f"朴素 KL 逐词     = {[round(x, 4) for x in naive_kl]}")
print(f"k3 KL 逐词       = {[round(x, 4) for x in k3_kl]}")
```

```text
组内优势 A_0     = 1.732
GRPO 逐词比率    = [0.98, 1.02, 0.99, 24.53]
GSPO 序列级比率  = 2.22
DAPO 裁剪后比率  = [0.98, 1.02, 0.99, 1.28]
TIS 截断纠偏权重 = [0.98, 1.02, 0.99, 2.0]
朴素 KL 逐词     = [0.03, -0.08, 0.09, 0.2]
k3 KL 逐词       = [0.0004, 0.0033, 0.0039, 0.0187]
```

只错 1 个词，GRPO 逐词比率就蹿到 `24.53`，而 GSPO 几何平均把它压在 `2.22`，TIS 在 `C = 2.0` 处干脆削平尖峰；同时朴素 KL 在第 2 词掉成 `-0.08`，`k3` 估计式在每个词上都严格保持非负。

→ 如果业务能承受多付一次前向算力，直接用训练引擎重算 `old_logprobs` 最省心；追求极致吞吐或跑 MoE 模型时，必须叠加「透传词号 + 逐层差值门禁 + GSPO/TIS 截断」三件套。

## 多模态与全双工扩展

纯文本 RL Infra 已经够复杂，把它直接搬到视频、音频全模态，甚至像开源全双工架构（如 MiniCPM-o 4.5 这类「视觉编码器 + 流式音频编码器 + 语言主干 + 流式语音合成」四模块一体）上时，系统瓶颈还会再翻一轮。

### 四模块异构负载与编码器冻结开关

纯文本模型只有一个同构语言主干；全模态模型里，视觉 ViT（如高清切片或 10 fps 实时视频流）和音频编码器属于双向注意力、无 KV 缓存、偏算力密集且中间激活极巨的模块，而语言主干 Decode 偏显存带宽受限，语音解码器又要按时间片吐出高频声学词。

这里最关键的一个架构开关是**冻结还是解冻视觉/音频编码器**：

1. 冻结编码器（只训语言主干、连接层与语音模块）：编码器只占 `2Φ` 纯权重，零梯度、零优化器状态、零反向激活。更大红利在缓存复用——同一段视频或音频在 GRPO 里采样 $G = 8$ 条轨迹、甚至跨步复用时，视觉和音频特征永久不变，可以异步提前抽取并缓存，推理侧稳定命中 Prefix KV Cache，把 8 遍重复编码砍成 1 遍，权重同步表也能直接跳过编码器。
2. 解冻编码器（全参数联合 RL）：编码器静态显存立刻涨到 `16Φ`，10 fps 视频经 24 层 ViT 产生的海量激活必须强开激活重计算才能防 OOM；每步参数都在变，跨步特征缓存立即失效，只剩同一步的组内 $G$ 条轨迹能共用前缀 KV，且同步表必须按不同并行维度做分域重分片。如果奖励侧复用了同源编码器做跨模态一致性打分，解冻还会把打分空间带偏，必须把奖励侧编码器独立部署并冻结。

工程上常走折中路线：先冻结编码器跑高吞吐 RL 稳住推理与交互策略，只在需要精细 OCR、小目标定位或强抗噪听觉适应时，再低学习率放开顶层和连接层。

### 共享内存防爆、超长序列与异步打分池

把纯文本数据面直接套到音视频 RL 上，还会在三个非 GPU 环节迅速炸掉：

1. 控制面与数据面分离防爆 `/dev/shm`：纯文本在 Ray 节点间传 `DataProto` 只有几 KB 词号；如果把高清视频帧和原始 WAV 音频直接塞进 `ray.put()` 序列化，Ray Object Store 的 `/dev/shm` 共享内存和机间网卡瞬间打满。规范做法是控制面只传轻量路径、偏移量或共享内存句柄，媒体解码（`decord` / `ffmpeg`）隔离到独立 CPU 预处理进程池，大张量只走 NCCL。
2. 按 Token 预算动态组批与序列并行：全双工连续几分钟的视听与交织文本语音，单条序列轻松破万词且长度方差极大。按固定样本数拼批不是长样本扎堆爆显存，就是短样本扎堆吃不满算力；训练侧必须按**总 Token 预算（Token Budget）动态组批**配合 Sequence Packing 消除占位浪费，跨卡长度超限时叠加机内 NVLink 的 Ulysses 序列并行（All-to-All 转按头切分）或跨卡 Ring Attention。
3. 流式交互采样与异步 Reward 微服务：全双工对话按固定时间片（时分复用 TDM）持续写入视听环境流，推理引擎必须支持边生成边注入新输入，并在用户插话（Barge-in）时随时中断当前播报。打分也不再是简单正则，而是串联 ASR 算字错率、声纹相似度、音质评分（UTMOS）、LLM 裁判和毫秒级打断时序判据，必须拆成独立异步微服务池，内部做动态组批与超时熔断兜底，防止 GPU 干等打分。

→ 多模态与全双工 RL 的信用分配必须严守 `response_mask` 边界：只有模型自己输出的文本和语音词置 1 进损失，用户输入音视频和环境切片全部置 0 剔除。

## 训崩排错与监控指标

GRPO 跑了几十步后 Reward 突然断崖归零或 KL 爆炸，最忌讳一上来盲目调学习率和 KL 系数。很多时候算法公式根本没错，而是底层某个确定性工程 Bug 在默默喂垃圾梯度。

成熟的排错顺序坚持「**先排 4 个确定性 Infra 硬伤，再看 5 条算法健康曲线**」。

### 第一阶段：先排 4 个 Infra 确定性硬伤

1. 权重同步校验：同步完成后立刻抽样比对 Trainer 与 Rollout 对应层权重的校验和，并跑单条样本前向比对输出 logits，排除「权重根本没推上去」或「Resharding 维度切反」这类低级事故。
2. `response_mask` 肉眼解码核对：从真实训练批次里抽一条样本，只把 `mask == 1` 的位置解码回文本打印出来，确认提示词、用户输入音视频词和补齐占位符全被排净。这是多模态和全双工交织序列里最高发的静默 Bug。
3. 训推概率差门禁：检查刚同步完那一刻的 `|logp_rollout - logp_train|`。数值如果刚同步就偏大，立刻顺着「重分词模板 → FP8 量化 → 算子差异 → MoE 路由」排查，而不是去调算法超参。
4. Sequence Packing 隔离检查：开启变长拼接后，核对每条子样本的 `position_ids` 是否都从 0 正确重置，以及传给 FlashAttention 的 `cu_seqlens` 累积边界有没有越界串到相邻样本。

### 第二阶段：再看 5 条算法监控曲线

四项硬伤全绿，才把目光移向训练监控面板上的五条核心曲线：

1. `clip_fraction`（裁剪触发比例）：持续飙高超过 20%–30%，说明单步策略跨得太猛，根因多为学习率过大、单批数据重复更新轮次（PPO epochs）过多，或异步 Staleness 过高。
2. `entropy`（策略熵）：迅速断崖掉向 0 代表熵塌缩，模型退化成只复读少数安全模板、探索彻底停摆，需要调高 DAPO 上界 `clip_eps_high`、压低学习率或补熵正则项。
3. `kl`（策略偏离度）：单调暴涨指向 `kl_beta` 过小或学习率失控；如果日志里竟然冒出负数 KL，直接回去检查是否漏用了 `k3` 无偏非负估计式。
4. `response_length`（平均输出长度）：失控暴涨往往是模型钻了打分漏洞靠刷字数骗分（Reward Hacking）；瞬间坍缩到极短则是长度惩罚过猛，把思考链硬生生截断了。
5. `group_reward_std`（组内奖励标准差）：大量采样组标准差掉成 0，意味着题目全对或全错、有效梯度批次严重缩水，需要开启 Dynamic Sampling 或重配训练集难度梯队。

→ 一半以上的 RL 训崩都藏在第一阶段的四个硬伤里；把单样本校验和、`response_mask` 解码打印与 `|logp_infer - logp_train|` 写进启动自检门禁，能省掉 80% 的无效调参时间。

```quiz
单选：GRPO 训练跑到第 50 步时 Reward 断崖掉点、KL 暴涨。排查发现刚同步完权重时，同一样本在 Rollout 与 Trainer 算出的 logprob 差值就很大。此时最合理的排查动作是什么？
- [ ] 把学习率调小 10 倍并把 kl_beta 调大 5 倍继续跑
- [ ] 把每组采样数 G 从 8 提高到 32 增加样本量
- [x] 先暂停调参，排查权重重分片错位、训练侧是否重做分词编码、以及量化和注意力算子差异
- [ ] 直接改用离线 DPO 绕开在线采样
> 刚同步完权重就出现明显的 logprob 偏差，属于典型的确定性 Infra 故障（权重没正确同步、BPE 重编码错位或训推算子/量化精度漂移），调小学习率或加大 G 治标不治本，只会继续往错误方向喂偏置梯度。
> 排雷顺序必须先过权重校验、mask 解码、logprob 差和 Packing 隔离四道硬门禁，再动算法超参。
```

## 延伸阅读

- [Sheng et al. 2024, HybridFlow: A Flexible and Efficient RLHF Framework (veRL)](https://arxiv.org/abs/2409.19256)
- [Shao et al. 2024, DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)](https://arxiv.org/abs/2402.03300)
- [Yu et al. 2025, DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
- [Zheng et al. 2025, Group Sequence Policy Optimization (GSPO)](https://arxiv.org/abs/2507.18071)
- [Hu et al. 2024, OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework](https://arxiv.org/abs/2405.11143)
- [veRL 官方文档：Architecture & Hybrid Engine](https://verl.readthedocs.io/)

<details class="course-glossary">
<summary>术语速查</summary>

- `Rollout`：强化学习每一轮里，由推理引擎自回归生成一批候选回答轨迹的采样阶段。
- `GRPO`：组相对策略优化，对同一问题采样一组回答并做组内标准化估计优势，省掉 Critic 网络。
- `DAPO`：在 GRPO 基础上加入动态过采样过滤零方差组、非对称高上界裁剪和词级损失平均的改进方案。
- `GSPO`：把重要性采样比率从单词级提升到整句几何平均，用来压低 MoE 和长轨迹梯度方差的算法。
- `Resharding`：把训练引擎分片存放的参数逐层聚合、融合矩阵并按推理拓扑重切同步的过程。
- `CUDA IPC`：同一物理卡或 NVLink 域内跨进程零拷贝共享显存句柄的底层通道，免去 CPU 和 PCIe 搬运。
- `Staleness`：异步强化学习里，队列中轨迹由历史旧版本模型采样造成的策略版本滞后。
- `Train-Inference Mismatch`：相同权重下，推理引擎与训练引擎对同一句轨迹算出的词概率不一致的现象。
- `TIS`：截断重要性采样，用带上限截断的训推概率比修正采样与训练分布偏差，防止极端单词炸毁梯度。
- `Token Budget`：按单批总词数上限而非固定样本条数来动态组批，防止多模态变长样本扎堆爆显存。

</details>
