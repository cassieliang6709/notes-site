---
title: "vLLM小课堂（二）：大家一起来学DeepSeek-v4"
description: DeepSeek-V4 结构（CSA/HCA、mHC、MoE、MTP）与推理
type: 视频笔记
source: "https://www.bilibili.com/video/BV17iJF67EaY/"
updated: 2026-10-22
tags:
  - vLLM
  - AI-Infra
  - 视频笔记
---

# vLLM小课堂（二）：大家一起来学DeepSeek-v4

> **前置知识**：KV cache 与 GQA（[[05 Learning/03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA]]）、[[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention]]、MoE（[[05 Learning/03 AI & LLM/CS336/CS336 L4 · 注意力替代方案与 MoE|CS336 L4]]）、prefill / decode（[[05 Learning/03 AI & LLM/CS336/CS336 L10 · 推理|CS336 L10]]，§5.5 讲 [[05 Learning/03 AI & LLM/CS336/CS336 L10 · 推理#5.5 DeepSeek V4 attention（2026）|DeepSeek V4 attention]]）；vLLM 的 block 与调度见 [[05 Learning/03 AI & LLM/vLLM/AI Infra新手答疑-vLLM从入门到精通|vLLM 新手答疑]]，模型接入流程见 [[05 Learning/03 AI & LLM/vLLM/vLLM小课堂（一）：如何在vLLM中接入一个模型|小课堂（一）]]。

> [!abstract] 要点
> - V4 用 **CSA（每 4 个 token 压成 1 个 entry + indexer 选 top-k）和 HCA（每 128 个压成 1 个，全看）交替**，取代 V3 的 MLA；每层都并联一个 128 token 的 sliding window。1M 上下文下 V4-Pro 的 KV cache 只有 V3.2 的约 10%。
> - 所有注意力都是**单个共享 K=V 头**（MQA）：同一个向量既当 key 又当 value，KV cache 再省一半。
> - 残差连接换成 **mHC**：4 条并行残差流，流间混合矩阵约束为双随机矩阵，保证深层信号不会放大或衰减失控。
> - MoE：前 3 层按 token id **哈希**固定选专家，其余层 top-6 路由；1 个共享专家；专家权重用 FP4。保留 V3 的 MTP（多预测一个 token），推理时可用来做投机解码。
> - vLLM 侧的关键工作：**hybrid KV cache manager**（不同大小的 cache 共享一个显存池）、indexer 和主 attention 用两个 CUDA stream 并行、轻量逐元素 kernel 融合（提速 2–4 倍）。

## 一、背景：从 MLA 到 V4

V4 的结构沿着"压缩 KV cache"这条线演进，先看前两代。

### V3 的 MLA（Multi-head Latent Attention）

**问题**：标准 MHA 每个 token 每层要存所有头的 K 和 V。V3 有 128 个头，按 K 维 192、V 维 128 算，每 token 每层 128 × (192 + 128) = 40,960 个数。

**机制**：
- 不存 K、V，只存一个低维 **latent 向量** c_KV（512 维）：c_KV = W_DKV · h。
- 计算时用上投影矩阵还原每个头的 K、V：k_i = W_UK,i · c_KV，v_i = W_UV,i · c_KV。
- 推理时 W_UK 可以**吸收**进 Q 的投影（q_i^T k_i = (W_UK,i^T q_i)^T c_KV），W_UV 吸收进输出投影，所以根本不用显式还原出每个头的 K、V，直接在 512 维 latent 上做 attention。
- RoPE 和这种吸收冲突（旋转矩阵夹在中间，没法合并），所以另外单独存一个 64 维、所有头共享的 RoPE key（decoupled RoPE）。

**结果**：每 token 每层只存 512 + 64 = **576** 个数，约为上面 MHA 的 1/71。Q 也做了低秩压缩（q_lora_rank 1536），省的是激活显存。

### V3.2 的 DSA（DeepSeek Sparse Attention）

在 MLA 上加一个 **lightning indexer**：一个很小的打分网络（少量头、FP8），给当前 query 和每个历史 token 打一个相关性分数，只选 top-k（V3.2 为 2048）个 token 做真正的 attention。计算量从和序列长度 L 成正比变成和 k 成正比，但**所有 token 的 KV 仍要存着**（不知道将来哪个会被选中），KV cache 大小不变。

## 二、V4 的注意力：CSA + HCA + sliding window

**整体结构**（V4-Pro，61 层）：前 2 层是 HCA，之后 CSA 和 HCA 交替。每一层都是"长程分支 + 局部分支"：

| 分支 | 看什么 | 存多少 |
|---|---|---|
| sliding window | 最近 128 个原始 token | 固定 128 个 entry |
| CSA 长程 | 每 4 个 token 压成 1 个 entry，indexer 在所有 entry 中选 top-k（Flash 512、Pro 1024） | L / 4 个 entry |
| HCA 长程 | 每 128 个 token 压成 1 个 entry，**全部**参与 attention，无 indexer | L / 128 个 entry |

**压缩器（compressor）**：把连续 m 个 token 的 KV 用可学习的方式汇成一个 entry。CSA（m=4）的窗口互相重叠，压缩器实际看 8 个 token，这样跨组边界的信息不丢；HCA（m=128）一组足够大，不需要重叠。压缩比是训练时定死的，和 vLLM 的 block size（固定 256）无关。

**为什么要并联 sliding window**：一组 token 凑满才会生成 entry。比如 m=4 时，token 0–2 还没有任何压缩 entry，只能靠 sliding window 看到；token 3 之后才能看到第一个 entry，token 7 之后能看到两个。sliding window 同时补上"最近的细节"——压缩必然丢失细粒度信息，而最近的 token 往往最重要。

**单个共享 K=V 头**：所有 128 个 Q 头共用一个 512 维的 KV 向量（MQA），而且同一个向量既当 key 也当 value。这和 MLA 的区别是：MLA 存一个 latent、计算时（逻辑上）还原出 128 个头各自的 K、V；V4 的 KV 本身就只有一个头。

**Partial RoPE 与 inverse RoPE**：512 维里只有最后 64 维加 RoPE（其余 448 维不加）。因为 K 和 V 是同一个向量，给 K 加的 RoPE 也"污染"了 V；所以 attention 输出的那 64 维再用位置 −i 旋转一次（inverse RoPE）抵消，等价于只在 K 上加了 RoPE。

**其他**：每个头有一个可学习的 attention sink（softmax 分母里多一项，让头可以"什么都不看"）；输出投影分 8 组做低秩分解，降低 128 个头 × 512 维这个宽输出的计算量。

**和其他方案的对比**：

| 方法 | 省计算 | 省 KV 容量 | 代价 |
|---|---|---|---|
| 稀疏注意力（V3.2 DSA） | 是 | 否，KV 仍和 L 成正比 | indexer 开销 |
| 压缩注意力（V4 CSA/HCA） | 是 | 是，按压缩比缩小 | 压缩丢失细节，要配 sliding window |
| 线性注意力（如 Qwen3.5 的混合层） | 是 | 是，历史变成固定大小的状态 | 状态本身较大；vLLM 对其 prefill 支持还不完善 |

和 SSM 的区别：SSM 把全部历史压进**一个**状态；V4 的压缩 entry 有很多个，每个 entry 对应一段历史，仍然随长度增长，只是增长慢。

```quiz
多选：对比几种减轻长上下文开销的注意力设计，下面哪些说法符合本文？
- [x] 稀疏注意力（如 V3.2 的 indexer 选 top-k）只省计算，KV cache 大小仍和序列长度成正比
- [x] 压缩注意力把连续 token 压成 entry（如每 4 个一个），KV cache 容量也随之缩小
- [x] linear attention 把历史压缩成固定大小的状态
- [ ] 有了压缩 entry 就不需要 sliding window，最近还没凑满一组的 token 也能被直接看到
> 正确：三种方法分别省的是计算、容量（按压缩比缩小）、以及把历史变成定长状态。
> 错项：还没凑满一组的 token 没有对应的压缩 entry（比如 token 0–2 时还没有任何 entry），所以要并联 sliding window attention 来捕获这些未压缩的 token。
```

```quiz
单选：V3 的 MLA 每 token 每层存 576 个数。V4 一个 HCA 层（压缩比 128，KV 向量 512 维）在 1M 上下文下，长程分支平均每个原始 token 摊到多少个数？
- [ ] 576
- [ ] 512
- [x] 4
- [ ] 128
> HCA 每 128 个 token 只存 1 个 512 维的 entry，摊到每个 token 是 512 / 128 = 4 个数；再加上固定 128 个 entry 的 sliding window，在 1M 长度下可以忽略。
> 576 是 MLA 的数字；512 是不压缩时每 token 的大小；128 是压缩比本身。
```

## 三、mHC：多条残差流

**问题**：普通残差 x_{l+1} = x_l + F(x_l) 只有一条残差流。Hyper-Connections 把它加宽成 n 条（V4 中 n = 4），层的输入、输出、流之间的混合都用可学习的矩阵，表达力更强；但流间混合矩阵 H_res 连乘几十层后，信号可能指数放大或消失，训练不稳定。

**机制**：
- 隐状态形状从 `[B, S, D]` 变成 `[B, S, 4, D]`。
- 每个子层（attention、MoE）前用 H_pre 把 4 条流混成一条输入；输出用 H_post 分配回 4 条流；4 条流之间用 4×4 的 H_res 混合。
- **流形约束**：H_res 被投影成**双随机矩阵**（每行、每列和都为 1，元素非负），用 Sinkhorn–Knopp 迭代（交替做行归一化、列归一化，V4 用 20 次）实现。双随机矩阵是若干置换矩阵的凸组合，作用在向量上不会放大范数，多层连乘仍是双随机矩阵，信号传播保持稳定。
- 最后一层后把 4 条流合并回一条，再接最终 norm 和 lm_head。

## 四、MoE

| | V3 | V4-Pro | V4-Flash |
|---|---|---|---|
| 总参数 / 激活参数 | 671B / 37B | 1.6T / 49B | 284B / 13B |
| 路由专家 / 每 token 选几个 | 256 / 8 | 384 / 6 | 256 / 6 |
| 共享专家 | 1 | 1 | 1 |
| 打分函数 | sigmoid | sqrt(softplus) | sqrt(softplus) |
| 前几层 | 前 3 层是稠密 FFN | 前 3 层哈希路由 | 前 3 层哈希路由 |

**路由机制**：router 给每个专家打分，选分数最高的 k 个，用它们的归一化分数加权求和专家输出；共享专家每个 token 都过。

**无辅助损失的负载均衡（V3 起）**：常规做法在 loss 里加一项负载均衡损失，但它会干扰主任务。V3 给每个专家加一个偏置 b_i，**只在选 top-k 时**加到分数上，不参与加权、没有梯度；训练中某专家过载就调小它的 b_i，空闲就调大。V4 保留了这个做法。

**哈希路由**：前 3 层的专家选择不由 router 决定，而是查一张固定的"token id → 专家 id"表；router 仍然算分数，用于给选中的专家加权。浅层的表示和 token 本身高度相关，固定映射能保证负载均衡、训练初期稳定。

**MegaMoE**：模型发布当天或第二天 vLLM 就接入了。它是一个"通算融合"的例子：一个 kernel 完成 MoE 的全部工作——把 token 分发到持有专家的卡（dispatch 通信）、专家矩阵乘、结果收回（combine 通信）和中间的小操作，通信和计算在 kernel 内重叠。因为 MoE 接口简洁、相对独立，这部分一天就接好了。

**精度**：专家权重 FP4，其余大部分参数 FP8。

## 五、MTP（Multi-Token Prediction）

**是什么**：V3 起在主模型之后接一个额外的 MTP 模块（V4 为 1 层），除了预测下一个 token t+1，再预测 t+2。

**怎么工作**：MTP 模块把主模型在位置 t 的最后隐状态，和 token t+1 的 embedding 拼接、投影，再过一个 Transformer 块，用共享的 lm_head 输出 t+2 的分布。训练时它的 loss 以小权重加进总 loss，让每个位置得到更密的训练信号。

**推理用途**：直接丢掉 MTP 模块，模型照常工作；或者把它当**投机解码的 draft 模型**——每步先用 MTP 猜下一个 token，下一步主模型一次验证两个位置，猜中就一步产出 2 个 token。V3 报告第二个 token 的接受率约 85–90%。vLLM 通过投机解码配置支持 DeepSeek MTP。

```quiz
单选：DeepSeek 的 MTP 模块在推理时有什么用？
- [ ] 必须使用，否则主模型无法生成下一个 token
- [x] 可以丢掉不用；也可以当投机解码的 draft，猜中时一步产出多个 token
- [ ] 用来替代 KV cache，减少显存
- [ ] 只在 prefill 阶段使用，用来加速长 prompt 处理
> MTP 是训练时的辅助目标，主模型不依赖它；推理时它天然是一个和主模型对齐的小 draft 模型，用于投机解码。
> 它不改变 KV cache 机制；投机解码作用于 decode 阶段，不是 prefill。
```

## 六、KV cache 管理：hybrid KV cache manager

**V4-Pro 一层要存的东西**：
- HCA 层：压缩 entry（L / 128 个）+ sliding window + 压缩器状态（还没凑满一组的 token）。
- CSA 层：主 attention 的压缩 entry 和 **indexer 的压缩 key** 两份（各 L / 4 个）+ sliding window + 压缩器状态。

这些 cache 有的和序列长度成正比（压缩 entry），有的固定大小（sliding window、压缩器状态），每种的单条大小也不同。

**vLLM 的做法**：按大小把这些 cache 类型分组，所有组从**同一个显存池**动态申请 block，而不是事先给每种类型划死一块。和序列长度成正比的三类（C128、C4 indexer、C4 main）分在一起；sliding window 和压缩器状态分在一起。凑巧的是，C4 压缩器状态的大小正好等于一个 sliding window block，C128 的压缩器状态也能放进对应的组；按 576 字节对齐会有少量浪费，但总量可控。

**block 计算**：一个 block 覆盖 256 个原始 token。C4 层每 block 有 256 / 4 = 64 个 entry，C128 层有 256 / 128 = 2 个。

```quiz
单选：一个 block 覆盖 256 个原始 token。在 C4 层和 C128 层，这个 block 里分别存多少个压缩 entry？
- [ ] 4 和 128
- [x] 64 和 2
- [ ] 256 和 256，压缩只影响计算，不影响存储
- [ ] 1 和 1，每个 block 只存一个 entry
> 正确：C4 每 4 个 token 压成一个 entry，256 / 4 = 64；C128 每 128 个压成一个，256 / 128 = 2。
> 错项：4 和 128 是压缩比本身，不是 entry 数；压缩注意力和稀疏注意力的区别正是它同时省存储；压缩比由训练固定，与 block size 无关，所以一个 block 里的 entry 数取决于两者的比值。
```

**量化与每 token 字节数**（据分享）：
- C4 indexer 的 key 支持 FP8 和 FP4（FP4 默认关），用 MXFP8 / MXFP4 格式（每 32 个元素共享一个缩放因子）。
- C4 主 attention：V3.2 的 MLA cache 每 token 656 字节（512 维 FP8 latent + 缩放因子 + 64 维 BF16 RoPE key）；V4 因为 K=V 共享，存 448 维 FP8 + 64 维 RoPE 部分即可。
- 两部分合计 C4 每原始 token 约 320 字节，C128 约 8 字节。
- 1M 上下文下 V4-Pro 总 KV cache：FP16 约 9.62GB，推荐的 FP8 约 5GB。

分享者希望 KV cache manager 将来更模块化，让每个模型自定义内存布局，而不是所有模型共用一套逻辑。

## 七、执行流程与 kernel 优化

**一个 CSA 层的计算**：
1. Q 先投影到低秩 latent（q_lora_rank），再上投影得到 128 个头的 Q；KV 投影得到单个共享头。
2. 压缩器把 KV（和压缩器状态）汇成 entry，**压缩之后**再加 RoPE（和训练时一致），量化成 FP8 写入 KV cache。
3. indexer 同样有自己的 Q、压缩 K，输出 top-k entry 的下标。
4. attention kernel 读选中的压缩 KV 和 sliding window KV，做稀疏 attention；输出做 inverse RoPE。

**两个 CUDA stream 并行**：C4 主 attention 和 indexer 的投影、压缩互相独立，只在"用 top-k 下标取 entry"这一步有依赖，所以放到两个 stream 上并行，提高 SM 利用率。prefill 比 decode 简单，因为不需要读历史 KV。

**kernel 融合**：
- 重的矩阵乘 kernel（用 TMA、Tensor Core）不参与融合。
- 轻量逐元素操作（RMSNorm、RoPE、量化、写 cache）融合成一个 kernel：它们算得少、主要时间花在 kernel launch 和 HBM 读写上，融合后中间结果留在寄存器里，提速 2–4 倍。
- **横向融合**：KV 的 RMSNorm、Q 的 RMSNorm 等几个互不依赖的小 kernel，按各自数据量分配 warp，一次 launch 里不同 warp 做不同操作（类似 warp specialization）。单个算子太小、占不满所有 SM 时，这样能把 SM 用满。

kernel 优化对机器要求不高，roadmap 上有相应任务，适合贡献。

```quiz
单选：DeepSeek V4 的 vLLM 实现把 RMSNorm、rope、量化、写 cache 等轻量操作融合成一个 kernel，而重的矩阵乘不参与融合。融合轻量操作为什么能明显提速？
- [ ] 这些操作 FLOPs 很大，融合后能更好地利用 Tensor Core
- [x] 它们计算量小、主要卡在 kernel launch 和 HBM 读写上；融合后中间结果不必反复写回显存，launch 次数也少了
- [ ] 融合后这些操作可以改用 FP4 计算
- [ ] 融合能把矩阵乘的计算量一起减少
> 正确：逐元素操作是 memory-bound 的，单独执行时每个 kernel 都要从 HBM 读一遍、写一遍。合并成一个 kernel，数据留在寄存器里连续处理。
> 错项：轻量操作的 FLOPs 很小，也用不上 Tensor Core；融合不改变数值格式；矩阵乘本来就没有参与融合，它的计算量不变。
```

## 八、KV cache offloading 与后续方向

上下文越长、请求越多，KV cache 放不进 GPU，offloading（把 KV 放到 CPU 内存 / 磁盘 / 远端，需要时再取回）从可选变成必需。

- **connector 接口**：vLLM 用统一的 connector 接口对接外部 KV 存储。之前和 LMDeploy 集成，现在主推 Mooncake：它支持跨机 offloading 和共享内存池（多台机器共用一个分布式 KV 池，请求换了机器也能命中）。近期 PR 是在 vLLM 中原生接入 Mooncake。
- **simple CPU offloading backend**：已支持很多 hybrid 模型（full attention + sliding window + linear attention 混合），之后加入 V4 的 decode 支持。
- **checkpoint 机制**（DeepSeek 论文中的做法）：每隔一段（如 1024 个 token）存一次状态快照，用于前缀复用时减少要保存的 prefill cache 数量。
- 长期：抽象 connector API 的共有逻辑，方便在 3FS、NFS 等存储后端之间切换。

## 九、问答

**kernel 来自哪里？** V4 的部分 kernel 由外部库引入（以前 MLA 的 kernel 也来自外部），用 TileLang 等写成。

**vLLM 会把算子拆成独立的库吗？** 分情况。现在 vLLM 里有自定义 CUDA kernel、第三方 kernel、Triton 融合 kernel 多种来源。拆分主要是包管理问题：拆开后各自独立但版本对齐难，合在一起管理简单。当前优先级是把 kernel 性能做好。很多 kernel 是模型专用的（DeepSeek 的不一定适用于 Kimi），而且 kernel 选择受 KV cache layout、block size 等隐性条件约束，团队在重构，让模型实现独立、kernel 选择更清晰。

**部署建议**：最优部署策略强烈依赖负载（小负载和大负载完全不同）、模型和硬件（H 卡与 B 卡不同）。很多用户没有精力测试各种策略，目标是按负载、模型、环境给出"足够好"的默认 recipe。

**规模的影响**：V4-Pro 单机放不下，部署一个实例就要多台机器。负载变大、输入输出变长后，KV cache offloading 成为必需；请求被调度到别的机器就会 cache miss，所以需要分布式 KV 池和多级存储。

参考：vLLM 小课堂第二讲直播（字幕由语音识别生成）；DeepSeek-V4 技术报告与模型卡（huggingface.co/deepseek-ai/DeepSeek-V4-Pro）；HuggingFace transformers DeepSeek-V4 文档；DeepSeek-V3 技术报告（arXiv 2412.19437）。
