---
title: "AI Infra新手答疑-vLLM从入门到精通"
description: vLLM 的调度器、PagedAttention、连续批处理，及入门与贡献路径
type: 视频笔记
source: "https://www.bilibili.com/video/BV1nEYv6XE15/"
updated: 2026-10-22
tags:
  - vLLM
  - AI-Infra
  - 视频笔记
---

# AI Infra新手答疑-vLLM从入门到精通

> **前置知识**：attention 与 KV cache（[[05 Learning/03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA]]）、prefill / decode（[[05 Learning/03 AI & LLM/CS336/CS336 L10 · 推理|CS336 L10]]）。模型接入见 [[05 Learning/03 AI & LLM/vLLM/vLLM小课堂（一）：如何在vLLM中接入一个模型|小课堂（一）]]，具体模型案例见 [[05 Learning/03 AI & LLM/vLLM/vLLM小课堂（二）：大家一起来学DeepSeek-v4|小课堂（二）]]。

> [!abstract] 要点
> - vLLM 的核心是两件事：**PagedAttention** 把 KV cache 按固定大小的 block 分页管理，消除显存碎片；**continuous batching** 每个 decode 步重新组 batch，请求结束立即补位。
> - 调度器每一步只做一个决定：给每个请求分配本步要算多少个 token，总数不超过 token 预算；KV block 不够时抢占（preempt）请求。
> - 显存分配顺序：权重 → 用 dummy 输入跑一次测峰值激活 → 剩下的（按 `gpu_memory_utilization`）全部切成 KV block。
> - 入门路径：Python → PyTorch / Transformer → 读 HF 的 Qwen2 模型代码 → vLLM 早期版本 + PagedAttention 论文；算子方向再补 C++ / CUDA。
> - 参与社区：先和真人建立联系（周会、`CODEOWNERS`、Slack / 微信群），优先做 bug fix。

## 一、vLLM 要解决的问题

LLM 服务的吞吐上限主要由**同时能放多少个请求的 KV cache** 决定。decode 阶段是访存受限的（每步要读一遍全部权重），batch 越大，读一次权重摊到的 token 越多，吞吐越高；而 batch 大小受 KV cache 显存限制。

每个 token 的 KV cache 大小：

$$\text{bytes/token} = 2 \times n_\text{layers} \times n_\text{kv\_heads} \times d_\text{head} \times \text{bytes/elem}$$

例：Llama-3-8B（32 层、8 个 KV 头、head_dim 128、BF16）= 2 × 32 × 8 × 128 × 2 = 131,072 字节 = **128 KiB / token**。一个 8K 长度的请求就要 1 GiB。

早期系统（如 HF generate、FasterTransformer）给每个请求按**最大可能长度**预留一段连续显存。请求实际多长事先不知道，于是大量预留的显存空着，还会产生碎片。PagedAttention 论文测得这类系统 KV cache 显存只有 20–40% 真正存了数据。

## 二、PagedAttention：KV cache 分页

**是什么**：借用操作系统虚拟内存分页的思路，把 KV cache 切成固定大小的 **block**（每块存 `block_size` 个 token 的 K 和 V，vLLM 默认 16），请求按需一块一块申请。

**怎么工作**：
- 每个请求有一张 **block table**：逻辑块号 → 物理块号。逻辑上连续，物理上可以分散在显存任意位置。
- 新 token 写满当前块才申请下一块，所以每个请求最多浪费最后一块里没填满的几个槽位（< block_size 个 token）。论文中浪费降到 4% 以下。
- attention kernel 按 block table 去不同物理块里取 K、V 计算，而不是假设 KV 连续存放。
- **共享与 copy-on-write**：多个序列可以指向同一个物理块（引用计数）。并行采样（同一 prompt 生成 n 个回答）时 prompt 的 KV 只存一份；某个序列要往共享块里写时才复制一份。
- **prefix caching**：按"块内 token + 前缀"算哈希，不同请求有相同前缀（如同一个 system prompt）时直接复用已算好的块，跳过这部分 prefill。

**例子**：block_size = 16，一个请求 prompt 37 个 token → 占 3 块（16 + 16 + 5）。再生成 11 个 token 填满第 3 块；第 12 个新 token 触发申请第 4 块。

**坑**：block_size 太小，block table 变长、kernel 访存更零碎；太大，每请求尾块浪费变多、prefix 复用粒度变粗。

## 三、continuous batching

**是什么**：按"迭代（每个 forward 步）"而不是"请求"组 batch，出自 Orca（OSDI 2022）。

**为什么**：静态 batching 要等一个 batch 里最长的请求生成完，才能接下一批；先结束的请求的位置一直空着。生成长度差异很大（10 token 到 2000 token），浪费严重。

**怎么工作**：每一步结束后，生成了 EOS 或达到 `max_tokens` 的请求立刻移出、释放 KV block；等待队列里的新请求立刻加入。不同请求可以处于不同阶段：有的在 prefill，有的在 decode。为了把不同长度的请求拼进一个 forward，vLLM 把 batch 里所有 token **压平成一维**（`input_ids` 形状是 `[总 token 数]`，没有 padding），再用每个 token 的位置和所属请求信息去做 attention。

## 四、调度器（Scheduler）

vLLM V1 的调度器把 prefill 和 decode 统一成一个问题：**本步给每个请求分配多少个新 token 去计算**。

每一步：
1. **token 预算**：本步最多算 `max_num_batched_tokens` 个 token，最多 `max_num_seqs` 个请求。
2. **先排 running 队列**：正在 decode 的请求每个通常只需 1 个 token（开了投机解码会多几个）。
3. **再从 waiting 队列取新请求**：新请求的 prompt 如果比剩余预算长，只算一部分，下一步接着算——这就是 **chunked prefill**。它防止一个超长 prompt 把整步占满、让所有 decode 请求卡住，从而压低 decode 的 token 间延迟（ITL）。
4. **分配 KV block**：给每个被调度的请求申请本步需要的新块。显存不够时**抢占**优先级最低（通常是最晚到达）的 running 请求：释放它的块，放回 waiting 队列，以后重新算（recompute）。
5. 输出 `{request_id: 本步 token 数}` 交给 model runner 执行。

**取舍**：`max_num_batched_tokens` 调大，prefill 更快、吞吐更高，但每步变慢、decode 延迟上升；调小反之。

```quiz
单选：vLLM 调度器打开 chunked prefill 后，一个 30K token 的新请求到来时会怎样？
- [ ] 必须等所有正在 decode 的请求结束，才开始这个请求的 prefill
- [x] 按本步剩余的 token 预算只算 prompt 的一部分，其余留到后面几步，同时 running 请求照常 decode
- [ ] 直接拒绝，因为超过了 `max_num_batched_tokens`
- [ ] 把 30K token 一次性算完，这一步所有 decode 请求暂停
> chunked prefill 把长 prompt 切成多段，每步和 decode 请求共享 token 预算，避免长 prefill 独占一步导致其他请求的 token 间延迟暴涨。
> 不切块时才会出现"整步被长 prefill 占满"；超过单步预算并不会被拒绝，只是分多步算完。
```

## 五、显存是怎么分的

启动时（`gpu_memory_utilization` 默认 0.9）：
1. 加载权重，记录占用。
2. 用 `max_num_batched_tokens` 大小的 **dummy 输入**跑一次 forward，测出峰值激活显存（多模态模型还要按最大图像数构造 dummy 输入估算 encoder 显存，见 [[05 Learning/03 AI & LLM/vLLM/vLLM小课堂（一）：如何在vLLM中接入一个模型|小课堂（一）]]）。
3. `总显存 × 0.9 − 权重 − 峰值激活` 全部切成 KV block，日志里会打印能放下多少 token。

例：80GB 卡跑 Llama-3-8B（BF16 权重约 16GB），假设激活峰值 4GB：80 × 0.9 − 16 − 4 = 52GB，按 128 KiB / token 约能放 40 万 token 的 KV（例如 50 个 8K 长度的请求）。

**坑**：启动时报"KV cache 不足以容纳 `max_model_len`"，常见解法是调小 `max_model_len`、调大 `gpu_memory_utilization`、开 FP8 KV cache 或加 TP。

```quiz
单选：同一张卡上，把模型从 MHA（32 个 KV 头）换成 GQA（8 个 KV 头），其他不变。vLLM 能同时服务的请求数大致会怎样？
- [ ] 不变，KV 头数只影响计算量
- [x] 大约变成 4 倍，因为每 token 的 KV cache 变成 1/4，同样的显存能放 4 倍的 token
- [ ] 变成 1/4，因为 GQA 需要额外的显存复制 KV 头
- [ ] 变成 32 倍
> 每 token KV 字节数和 KV 头数成正比，32 → 8 就是 1/4，同样的 KV block 池能装 4 倍 token（激活和权重占用不变的前提下）。
> GQA 在 kernel 里让多个 Q 头读同一份 KV，不需要在显存里复制；32 倍是混淆了 Q 头数和倍数。
```

## 六、整体组件

```
请求 → API Server（OpenAI 兼容接口，分词）
     → EngineCore（独立进程，循环：schedule → execute → 更新状态）
         ├─ Scheduler + KVCacheManager（决定每步算什么、分配 block）
         └─ Executor → Worker（每张 GPU 一个）→ ModelRunner（准备输入、跑模型、采样）
     → Detokenizer → 流式返回
```

- API 服务和 EngineCore 分在不同进程，分词、反分词不占用调度循环的 CPU 时间。
- TP 时每张卡一个 Worker，每步拿到同一份调度结果，各自算自己那片权重，层内用 all-reduce 汇总。
- ModelRunner 用 CUDA Graph 录制 decode 步，减少逐个 launch kernel 的 CPU 开销。

## 七、学习路径

1. **完全没有编程基础**：先学基础 Python，能读懂循环、条件判断，刷 10–20 道力扣简单题。
2. **有编程基础但无 AI 基础**：补 PyTorch 和 Transformer，推荐李沐《动手学深度学习》（笔记见 [[05 Learning/03 AI & LLM/动手学深度学习v2 · 李沐/00 · P1-P29 要点|李沐 · P1–P29 要点]]），重点学注意力；读 HuggingFace transformers 里 Qwen2 的模型代码，弄清 RoPE、GQA、RMSNorm 怎么实现。
3. **有 AI 基础但无 Infra 经验**：从 vLLM 早期版本（0.1）开始，配合 PagedAttention 论文。早期版本代码量小，block table、调度这些核心思路更清楚；也可以读 nano-vllm 这类千行级实现。算子方向需要 C++ 和 CUDA，研究 FlashAttention 和 flashinfer 后端。

框架和算子可以分开侧重，不需要同时精通；读框架一次只专注一个模块（Scheduler、KV cache manager 这些核心模块只有少数人常改）。

```quiz
单选：一位读者已经熟悉 PyTorch 和 Transformer，但没接触过推理系统。按分享者的建议，比较合适的切入点是？
- [ ] 先从最新版 vLLM 的完整源码开始，把 Scheduler 等核心模块全部读懂
- [x] 从 vLLM 早期版本（0.1）入手，配合 PagedAttention 论文理解 KV cache 分页管理
- [ ] 先把 C++ 和 CUDA 学到精通，框架层和算子层必须同时掌握
- [ ] 回头补 Python 语法和力扣简单题
> 正确：早期版本代码量小，核心思路（PagedAttention）更清晰，适合"有 AI 基础但无 Infra 经验"的读者。
> 错项：分享者建议一次专注一个模块，核心调度模块只有少数人常改，不必一开始就全读懂；框架和算子可以单独侧重，不需要同时精通；补 Python 和力扣是给完全没有编程基础的人的建议。
```

论文：模型类工作选读 DeepSeek V3 / R1 / V4、Kimi；系统论文（如 FlashAttention）可以对照代码读，借 AI 解释代码比只读原文快。

## 八、算力：租云 GPU

- 平台：RunPod、Vast.ai、AutoDL 等按小时计费。
- **按显存选卡**：权重显存 ≈ 参数量 × 每参数字节（BF16 为 2），再留 KV cache 和激活的余量。1–2B 的小模型（如 TTS）用 4090 / 5090，约 0.3–0.4 美元 / 小时；视频生成模型需要 H 系列、B 系列或 RTX Pro 6000 这类大显存卡。
- **镜像**：做 vLLM 本身开发选 PyTorch 2.9.0 + CUDA 13.0 的镜像（版本要和 vLLM 要求的 torch 一致）；做 vLLM-Omni 则装最新版 vLLM-Omni。磁盘要调大，放得下模型文件。
- 用 VS Code Remote-SSH 连上去开发。
- 用完**停止并删除实例**，否则一直计费。

## 九、参与社区

vLLM 社区现在被大量 AI 自动生成的 PR 冲击，维护者负担很重，所以想贡献要先和真人建立联系：

1. 参加模块周会（如 vLLM-Omni 每周三 11:30），会上讨论议题和 PR。
2. 查仓库的 `CODEOWNERS` 文件，找到每个模块（如投机解码）的负责人。GitHub 上 @ 容易被通知淹没，在 Slack 频道或微信开发者群里 @ reviewer 更有效。
3. 先读已有 PR 和 issue，熟悉代码风格，再提第一个 PR。

**找任务**：
- Good First Issue 会被 AI 很快抢走。更好的做法是：自己发现 bug → 复现并写清复现步骤 → 在 issue 下留言请求分配。
- 分配到后立即提一个关联该 issue 的 Draft PR 占位，再慢慢完善。
- 新手优先做 bug fix；有分量的核心功能 PR 更受重视，但门槛更高。

```quiz
多选：按分享者的建议，新手想给 vLLM 社区贡献代码，下面哪些做法是推荐的？
- [x] 先参加模块周会、读已有 PR 和 issue，熟悉代码风格和社区文化
- [x] 发现 bug 后先自己复现、写清复现步骤，在 issue 下留言请求分配
- [ ] 专门去抢 Good First Issue 标签，那是最容易拿到的任务
- [x] 通过 `CODEOWNERS` 找到模块负责人，在 Slack 或微信群里联系 reviewer
- [ ] 不用和任何人沟通，直接提交大量 PR，总有一个会被合并
> 正确：社区受到 AI 自动提交的冲击，维护者负担重，所以要先和真人建立联系，优先做 bug fix，并主动找对 reviewer。
> 错项：Good First Issue 会被 AI 快速抢占，已经很难抢到；不沟通、海量提交只会加重维护者负担，正是社区现在头疼的问题。
```

**生产部署**：分享者推荐看基于 vLLM 的 Kimi 智能体推理部署分享，了解 Mooncake 的做法。Mooncake 是以 KV cache 为中心的分离式架构：prefill 和 decode 放在不同机器上，KV cache 存进跨机的分布式缓存池（CPU 内存 / SSD）复用，与 vLLM 有集成。

参考：vLLM 社区新手答疑直播；Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023；Yu et al., *Orca*, OSDI 2022。
