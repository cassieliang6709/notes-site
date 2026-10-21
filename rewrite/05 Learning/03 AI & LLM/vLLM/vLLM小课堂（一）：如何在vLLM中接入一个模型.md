---
title: "vLLM小课堂（一）：如何在vLLM中接入一个模型"
description: vLLM 接入模型：config、并行层、load_weights、注册
type: 视频笔记
source: "https://www.bilibili.com/video/BV1gYL965ERP/"
updated: 2026-10-22
tags:
  - vLLM
  - AI-Infra
  - 视频笔记
---

# vLLM小课堂（一）：如何在vLLM中接入一个模型

> **前置知识**：Transformer 模型结构；HuggingFace transformers 的模型代码组织；TP（张量并行，见 [[05 Learning/03 AI & LLM/CS336/CS336 L7 · 并行 I|CS336 L7]]）；vLLM 的调度与 KV cache 管理见 [[05 Learning/03 AI & LLM/vLLM/AI Infra新手答疑-vLLM从入门到精通|vLLM 新手答疑]]。

> [!abstract] 要点
> - 接入一个模型 = 四步：**config**（vLLM 读 HF 的 `config.json`，按 `architectures` 找到模型类）→ **模型类**（用 vLLM 的并行层重写，去掉训练代码，forward 接收压平的 token）→ **load_weights**（把 checkpoint 张量按名字放进参数，合并层要分片写入）→ **注册**（内置或插件）。
> - TP 必须支持：线性层换成 `ColumnParallelLinear` / `RowParallelLinear` 等，每张卡只存一片权重；没做 TP 的模型开多卡时每张卡仍放完整权重，大概率 OOM。
> - `load_weights` 最容易出错：QKV、gate/up 在 vLLM 里是合并层，加载时要按 shard 写进对应位置；开启未加载权重检查，照现成实现改，不要让 AI 重写。
> - 多模态模型靠 `BaseProcessingInfo` / `BaseDummyInputBuilder` / `BaseMultiModalProcessor` 三个类；dummy input 必须是最坏情况，因为它决定显存预算。
> - PR 必须带单测，并在描述里写清怎么跑、贴运行结果。

## 一、从哪里开始

官方文档 vLLM developer guide 的 "Adding a New Model" 一节（注册、测试、多模态、视频）是主要参考。

**先判断模型从哪来**：
- 大厂模型多数有 **day0 支持**（发布当天官方团队已接好）。
- 学术机构的模型、或发布很久没人接的模型，是外部贡献的主要机会。多模态模型 day0 支持少，机会更多。
- 先查 vLLM 里是否已有结构相近的模型（如很多模型基于 Llama / Qwen2 改），有就在它上面改；没有才从 transformers 的 `modeling_*.py` 移植。

## 二、第 1 步：config

vLLM 启动时用 transformers 读模型目录下的 `config.json`，得到一个 `PretrainedConfig`（层数、hidden size、头数、RoPE 参数等）。
- `model_type` 决定用哪个 config 类解析；transformers 里没有这个类型时，要么 `trust_remote_code` 用模型仓库自带的 config 代码，要么在 vLLM 里自己注册一个 config 类。
- `architectures` 字段（如 `["Qwen2ForCausalLM"]`）是 vLLM 在模型注册表里查找实现类的键。
- 模型类通过 `vllm_config.model_config.hf_config` 拿到这些超参，通过 `vllm_config.quant_config` 拿到量化配置。

## 三、第 2 步：模型类

**构造函数**统一为 `__init__(self, vllm_config: VllmConfig, prefix: str = "")`。`prefix` 是这个模块在 state dict 里的完整名字（如 `model.layers.3.self_attn`），量化配置靠它判断某一层要不要量化，attention 层也靠它得到唯一的名字来绑定自己的 KV cache。

**forward**：`input_ids` 和 `positions` 是**压平的一维张量**（一个 batch 里所有请求的 token 拼在一起，没有 padding，没有 batch 维），attention 层从调度器提供的元数据里知道每个 token 属于哪个请求、该读哪些 KV block。所以要删掉 HF 代码里的 `attention_mask`、`past_key_values`、padding 处理和所有只在训练时用的部分（dropout、loss、gradient checkpointing）。

**删训练代码要彻底**：reviewer 一般先拉到本地跑通，再看规范；不是逐行对照原代码。移植时残留的训练代码 CI 会报出来。有的模型删到最后还剩六七千行，很容易漏；在 vLLM 里 1000 行的 PR 来回审一两周很常见。冗余改动太多的 PR 可能不会被合并。

### TP：把线性层换成并行层

| vLLM 层 | 怎么切 | 典型用途 |
|---|---|---|
| `ColumnParallelLinear` | 切**输出**维：每卡算一部分输出通道，不通信 | FFN 第一层 |
| `MergedColumnParallelLinear` | 多个列并行投影合成一个矩阵 | SwiGLU 的 gate + up |
| `QKVParallelLinear` | Q、K、V 合成一个矩阵，按**头**切；KV 头数少于 TP 卡数时复制 KV 头 | attention 输入投影 |
| `RowParallelLinear` | 切**输入**维：每卡得到部分和，最后 all-reduce | attention 输出 o_proj、FFN 第二层 |
| `VocabParallelEmbedding` / `ParallelLMHead` | 按词表切 | embedding、lm_head |
| `ReplicatedLinear` | 不切 | 很小的层 |

列并行接行并行（Megatron 的做法）：中间结果在每张卡上本来就是切好的，不用通信，一个子层只在末尾做一次 all-reduce。例：64 个 Q 头、8 个 KV 头、TP=4 时，每卡 16 个 Q 头、2 个 KV 头；TP=16 时 KV 头不够分，每个 KV 头被复制到 2 张卡上。

**为什么必须支持 TP**：从 transformers 直接搬来的 `nn.Linear` 不会切分，开 TP=4 时每张卡仍然放完整权重，开 TP 本来是为了把放不下的模型分到多卡上，结果一张卡还是放不下。

**不适合 TP 的模块：encoder DP**。视觉编码器（ViT）通常不大，切 TP 后通信开销划不来。vLLM 可以把多模态 encoder 设为数据并行模式（`mm_encoder_tp_mode="data"`）：每张卡保留完整 ViT，不同图像分给不同卡编码。例如一个 6B 的 ViT 也可以不做 TP，直接走 encoder DP。

- 有些 ViT（如 Qwen 系列的）用 window attention，图像 patch 之间有窗口结构，不能随意按 patch 切分到不同卡，否则位置编码不对；传统 ViT（如 LLaVA 用的 CLIP）可以按 patch 切。
- 也有模型不用 ViT：Fuyu-8B 只用一层线性层把图像 patch 投影成 token embedding。这种结构在语言模型端做序列并行（SP）时可以直接跳过 encoder。但它需要原生多模态预训练，成本高；LLaVA 式"现成 ViT + 投影层 + 微调"成本低、方案成熟，所以主流仍是后者。

```quiz
多选：关于在 vLLM 里接入模型时的并行方式，下面哪些说法符合本文？
- [x] 从 transformers 移植来的代码如果没实现 TP，开启 TP 部署时每张卡仍要占大量显存，大概率跑不起来
- [ ] 模型里的每个模块（包括视觉编码器）都必须做 TP，否则不能合入
- [x] 视觉编码器可以走 encoder DP：每张卡保留完整 ViT，把不同图像分到不同卡上
- [x] 使用 sliding window 的 ViT（如 Qwen 的）不能随意按 patch 切分，否则位置编码会出错
> 正确：TP 是语言模型部分必须优先支持的；ViT 这类小模块更适合数据并行；切分方式还要看 ViT 的注意力结构。
> 错项：有些小模块不适合 TP，比如 ViT 一般不做 TP，而是用 encoder DP。
```

```quiz
单选：TP=4 时，attention 的 o_proj 用 `RowParallelLinear`、QKV 用 `QKVParallelLinear`。一次 attention 子层前向需要几次跨卡 all-reduce？
- [ ] 0 次，各卡完全独立
- [x] 1 次，在 o_proj 输出处把各卡的部分和加起来
- [ ] 2 次，QKV 之后一次、o_proj 之后一次
- [ ] 4 次，每张卡各一次
> QKV 按头切（列并行），每张卡得到自己那几个头的 q/k/v，直接算这几个头的 attention，不需要通信；o_proj 按输入维切（行并行），每卡输出一个部分和，最后 all-reduce 一次。
> 列并行之后接行并行，正是为了让中间不用通信。
```

## 四、第 3 步：load_weights

**流程**：模型加载器逐个读取 safetensors 文件，产出 `(权重名, 张量)` 序列，交给模型的 `load_weights`。`load_weights` 对每一项：
1. **改名**：HF checkpoint 的名字和 vLLM 模块名不一致时，用 `WeightsMapper`（如 `hf_to_vllm_mapper`，按前缀 / 子串替换）统一改名。
2. **处理合并层**：vLLM 的 `qkv_proj` 在 checkpoint 里是 `q_proj`、`k_proj`、`v_proj` 三份，`gate_up_proj` 是 `gate_proj`、`up_proj` 两份。用一张映射表：

```python
stacked_params_mapping = [
    # (vLLM 参数名, checkpoint 名, shard_id)
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]
```

   遇到 `...k_proj.weight` 就找到 `...qkv_proj.weight` 这个参数，调它的 `weight_loader(param, tensor, shard_id="k")`。
3. **TP 切片**：每个并行层的参数自带 `weight_loader`，它知道当前是第几张卡，从完整张量里切出本卡那一片，写到合并矩阵里 shard_id 对应的位置。所以 `load_weights` 本身不用管 TP。
4. **返回已加载的参数名集合**：加载器对比模型的全部参数，有参数没被加载就报错。这就是"追踪未加载权重"的检查（分享中称为 `vllm-loading-check`，具体开关名以文档为准），一定要开着——漏加载的权重保持随机初始化，模型能跑但输出是乱码。

**写法建议**：
- 照着结构相近的现成实现改，不要重写。纯 AI 写的 `load_weights` 是重灾区，MoE 模型（要把每个专家的权重放进合并的专家张量）尤其复杂，AI 反复修改后能长到三四百行，没人看得懂。
- 不要每个子模块各写一个 `load_weights`。最简洁的做法是语言模型一个、ViT 一个，顶层用 `AutoWeightsLoader` 按模块前缀递归分发。

**合并层映射与量化**：模型类上还要声明一张"合并层由哪些原始层组成"的表（如 `packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], ...}`；分享里字幕识别为 "perfect"，推测指这个或 `weights_mapper`）。量化 checkpoint 是按原始层名（`q_proj`、`k_proj`）存 scale 的，量化方法要靠这张表知道 `qkv_proj` 由哪三部分拼成、每部分用哪个 scale；LoRA 也靠它。不做量化时可以不写，但最好写上，否则别人跑量化时会报错，或者 Q 和 KV 的维度顺序对不上。

```quiz
单选：vLLM 的模型实现里把 Q、K、V 合并成了一个线性层，而 HuggingFace checkpoint 里是分开的三份权重。`load_weights` 需要额外做什么？
- [ ] 什么都不用做，vLLM 会在推理时自动把三份权重拼起来
- [x] 按名字对应好后，把 Q、K、V 三份权重拼（stack）进合并后的那一层
- [ ] 把合并层拆回三个线性层，和 checkpoint 保持一致
- [ ] 重新初始化合并层，再用少量数据微调
> 正确：`load_weights` 的主要工作就是名字一一对应，唯一额外的是合并：用了 QKV 合并或 MLP 上投影合并的层，加载时要把对应的几份权重拼进去。
> 错项：不拼的话合并层的权重是缺的，开启加载追踪（`vllm-loading-check`）就会看到未加载的权重；拆回三层违背了合并的初衷；接模型是加载已有权重，不涉及重新训练。
```

**为什么要合并 QKV**：三个小矩阵乘变成一个大矩阵乘，只读一次输入、只 launch 一次 kernel，GPU 利用率更高。

## 五、第 4 步：注册

| 方式 | 怎么做 | 适用 |
|---|---|---|
| 内置（built-in） | 在 `vllm/model_executor/models/registry.py` 的模型表里加一行 `架构名 → (模块, 类名)` | 给主仓贡献 |
| 插件（plugin） | 在自己的 Python 包里调用 `ModelRegistry.register_model("MyArch", "my_pkg.my_model:MyModelForCausalLM")`，通过 `vllm.general_plugins` entry point 让 vLLM 启动时自动执行 | 公司内部 fork（rebase 时不和主仓冲突）、不适合合入主仓的模型 |

据分享，vLLM 的 encoder-decoder 模型已全部改成插件实现，主仓里的插件示例可作参考。

## 六、多模态模型

**参考实现**：Fuyu 最简单——没有 ViT，整个模型文件 300 多行。LLaVA 不好读：多模态处理和 LLaVA 本身耦合，还要调用多个 ViT。LLaVA-NeXT 一类的模型（图像按分辨率切成多块）思路相近。

**多模态请求的处理过程**：
1. prompt 里有图像占位符（如 `<image>`），vLLM 调 HF processor 处理图像得到像素张量。
2. 根据图像尺寸算出这张图会变成多少个 token（如 576 个），把 1 个占位符**展开**成那么多个占位 token，这样调度器和 KV cache 才知道这个请求的真实长度。
3. 执行时 encoder 把图像编码成 embedding，替换到占位 token 的位置，再送进语言模型。

**三个关键类**：
- **`BaseProcessingInfo`**：告诉 vLLM 这个模型支持哪些模态、用哪个 HF processor、每张图最多几张，以及 `get_num_image_tokens`——给定图像尺寸算出 token 数（上面第 2 步要用）。
- **`BaseDummyInputBuilder`**：构造启动时做显存估算用的假输入。
- **`BaseMultiModalProcessor`**：执行完整预处理：`_call_hf_processor` 调 HF processor 并做后处理（HF 的输出可能多一个 batch 维，要去掉）；占位符展开在 `_get_prompt_updates` 里定义，vLLM 据此自动找到并替换占位符。还要声明 HF processor 的输出字段里哪些是模型要用的（有些只在训练时用，要跳过）。

输入张量要用 `TensorSchema` 类配合 `TensorShape` 注解声明形状，例如 `image_patches` 是二维；vLLM 会按它校验输入（以前是普通字典，没有校验）。Fuyu 没有占位符，图像直接放在文本最前面，所以它的 dummy input 文本部分是空的。

**dummy input 必须是最坏情况**：vLLM 按配置里的最大序列长度和每请求最大图像数构造 dummy input，跑一次 encoder 测峰值显存，剩下的才分给 KV cache（见 [[05 Learning/03 AI & LLM/vLLM/AI Infra新手答疑-vLLM从入门到精通|新手答疑 · 显存是怎么分的]]）。如果 dummy 图像产生的 embedding 不是理论最长，估出来的 encoder 显存偏小，KV cache 被多分，真实请求来一张大图就 OOM。占位符替换没处理对，则会出现 token 数对不上的报错。

```quiz
单选：为什么多模态模型的 `DummyInput` 必须产生理论上最长的 embedding？
- [ ] 这样单测跑得更慢，更容易发现性能问题
- [x] vLLM 用 dummy input 估算 encoder 的峰值显存，剩下的分给 KV cache；估小了，真实输入一长就会 OOM
- [ ] 最长的 embedding 能让模型输出质量更好
- [ ] dummy input 会被缓存下来，作为后续请求的默认图像
> 正确：dummy input 是用来做显存预算的，必须覆盖最坏情况。估小了，KV cache 被分得太多，运行时遇到大图或多图就没有足够显存给 encoder。
> 错项：dummy input 只用于启动时的显存估算，不影响输出质量，也不会作为真实请求的输入；它的目的也不是让测试变慢。
```

**其他**：
- `MultiModalConfig` 可以关掉部分模态，比如 Qwen 的全模态模型只想用视觉部分时关掉音频，省掉对应 encoder 的显存。
- 多模态**输入**已经很普遍；多模态**输出**（音频、视频）更难：在线服务只能自回归逐步生成，离线任务可以一次生成所有时间步，质量更好。

## 七、音频 / 语音模型

- 语音转文字（ASR）模型要实现 vLLM 的转录接口，可参考已注册的 Qwen ASR 实现：给一个 prompt 模板，输入音频就能转录。prompt 里加 `language` 之类的控制 token，模型按训练时学到的规则输出对应语言。
- TTS 是生成音频，属于多模态输出，和转录是两回事。
- **音频模型必须注册单测**，否则 CI 不过。

## 八、测试与 PR

AI 生成的 PR 泛滥：有的根本跑不起来，有人 5 分钟提 5 个 PR、连 vLLM 都没装。所以：
- 必须提供单测（至少跑通一个和 HF 实现对比输出的测试）。
- PR description 写清怎么跑、贴上运行结果，证明确实跑过；否则会被拒。
- 分享者认为 AI review 用处不大，有时反而把代码改得更复杂。

调试经验：线性注意力（Linear Attention）类模型实现复杂、bug 多，断点有时要打进 CUDA 库内部。

## 九、找人与方向

- 按 `CODEOWNERS` 文件找对应方向的维护者 ping；diffusion 等方向有各自的联系人。
- vLLM-Omni 的 committer 少、方向多（WorldModel、Diffusion 等）。新方向贡献门槛相对低，更容易成为这个方向的早期 committer。
- 社区计划每周六直播讲解代码更新，因为代码变化快、旧回放很快过时。要求是：清楚自己写的是什么，代码让人读得懂。

参考：vLLM 小课堂第一讲直播（字幕由语音识别生成，个别术语为推测）；vLLM 文档 "Adding a New Model"。
