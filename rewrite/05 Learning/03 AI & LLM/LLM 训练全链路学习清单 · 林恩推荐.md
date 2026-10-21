---
title: LLM 训练全链路资源导读
aliases:
  - LLM 训练全链路学习清单 · 林恩推荐
  - 大模型训练学习清单
  - 林恩推荐的 LLM 资料
tags:
  - learning/llm
  - learning/pretrain
  - learning/rlhf
  - 学习地图
description: 评测、SFT、GRPO 工具链，及在 Qwen2.5-0.5B 上的实测与踩坑
source: 林恩推荐（微信聊天）
updated: 2026-10-22
---

# LLM 训练全链路资源导读

> **前置知识**：Transformer 与语言模型训练流程（[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|CS336 课程总览]]）；原理见 [[05 Learning/03 AI & LLM/CS336/CS336 L12 · 评估|CS336 L12]]、[[05 Learning/03 AI & LLM/CS336/CS336 L15 · SFT 与 RLHF|L15]]、[[05 Learning/03 AI & LLM/CS336/CS336 L16 · RLVR|L16]]；会用 Linux 命令行和 Python 虚拟环境。

> [!abstract] 要点
> - 一个 LLM 训练项目要能回答三个问题：**数据怎么处理、怎么训练、怎么评测**。
> - 工具链：评测用 lm-evaluation-harness；SFT 用 ms-swift；RL 用 verl；预训练用 Pai-Megatron-Patch / Megatron-LM；数据清洗参考 DCLM。
> - 学框架时**先看仓库里的 `examples/`**，看训练是怎么跑起来的，比直接读源码快。
> - 纯 LoRA 不训练 embedding 和 lm_head，base 模型学不会输出 `<|im_end|>`，回答停不下来；加 `modules_to_save embed_tokens lm_head` 可以修复。
> - SFT 主要教会格式，数学分数基本不变；GRPO 在 Qwen2.5-0.5B 上把 GSM8K 答对率从 0.347 提到 0.487（第 80 步），涨幅递减、有过拟合迹象。
> - 挑 checkpoint 要用从训练集留出的验证集（train 6973 / val 500 / test 1319），test 只在最后测一次。

## 一、一个训练项目要回答的三个问题

1. **数据处理** —— 数据收集、业务数据处理、数据迭代，完整的 pipeline
2. **怎么训练的** —— 用什么框架、什么并行策略、什么超参
3. **怎么评测的** —— 用什么 benchmark、怎么跑、结果怎么读

入门第一步：打开 [verl grpo_trainer examples](https://github.com/verl-project/verl/tree/main/examples/grpo_trainer)，看一个 `.sh` 启动脚本，把里面每个参数是干什么的搞清楚（逐参数说明见下文「verl GRPO 脚本逐参数说明」）。

## 二、评测

### 推荐资源

| 工具 / 数据集                                                                     | 用途           |
| ---------------------------------------------------------------------------- | ------------ |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 跑评测的标准框架，先学它 |
| MMLU                                                                         | 英文综合知识       |
| C-Eval                                                                       | 中文综合知识       |
| GSM8K                                                                        | 小学数学推理       |

这三个 benchmark 都能在 lm-eval-harness 里直接跑，不用自己写 loader。

**评测的几个基本概念**：

- **k-shot**：在题目前面拼 k 道带标准解答的例题，让 base 模型照格式作答。5-shot 就是 5 道例题。base 模型没学过对话格式，0-shot 时常常不知道该怎么回答，所以 base 模型评测一般用 few-shot。
- **两种打分方式**：
  - **生成式**（GSM8K）：让模型生成解答，用正则提取最终数字和标准答案比对，得分 `exact_match`。lm-eval 的 GSM8K 有两种提取：**strict** 只认 `#### 数字` 这种标准格式，**flexible** 取回答里最后出现的数字。两者差距大，说明模型会做但不按格式写。
  - **选项概率式**（MMLU、C-Eval）：不生成，直接比较模型给 A/B/C/D 每个选项的对数概率，取最大者。不受"停不下来"影响，也不需要对话模板。
- **stderr**：分数的标准误，约等于 sqrt(p(1−p)/n)。p=0.35、n=1319 时约 0.013；n=20 时约 0.11。两个模型的差距小于 1–2 个 stderr，就不能说谁更好。
- **greedy 解码**：每步取概率最大的 token，结果确定，可复现；采样（temperature > 0）每次结果不同。

### 实践：lm-eval-harness 跑 GSM8K 基线

**环境**：Mac（MPS），uv 建的 Python 3.11 venv，lm-eval 0.4.13 + torch 2.14.0。

**结果**

| 运行 | 题数 | exact_match | 备注 |
| --- | --- | --- | --- |
| Qwen2.5-0.5B base，5-shot | 20（`--limit 20`） | 0.40 ± 0.11 | 跑了两次，分数完全一致 |
| Qwen2.5-0.5B base，5-shot | 1319（完整） | **0.351 ± 0.013**（strict）/ 0.356（flexible） | 结果存在 `results/base/` |

官方公布的 0.5B base GSM8K 分数约 0.42，和 20 题的结果对得上，说明评测流程是对的。

**完整基线分析（来自 `--log_samples`）**

- 62 题（4.7%）输出超过 3000 字符，也就是一直写到上限停不下来，这 62 题**全部答错**。其余题目准确率 0.368。
- 20 题时的 0.40 落在误差范围内（±0.11），完整跑 1319 题后得到 0.351。
- 比官方的约 0.42 低一些，可能是 shot 数、prompt 模板和答案提取方式不同。后续所有对比都以 **0.351 作为基线**。

**观察到的现象**

- 两次跑分数一模一样：解码用的是 greedy（`do_sample: False`），种子也固定了，所以评测结果可以复现。
- 大部分题 3–5 秒一道，个别题要 40–50 秒。原因是模型答完不停，一直生成到 2048 token 的上限。所以做 SFT 时可以把"输出长度 / 能否正常停止"作为一个指标。
- `--batch_size 8` 在 MPS 上反而更慢（约 13 秒/题，不分批约 5–9 秒/题）：一批里只要有一道题停不下来，其余题都得等它。

**踩坑与做法**

- 一定要加 `--output_path`，否则结果只打印在终端上，不会存成文件。
- 加 `--use_cache cache/base`：做完的题存进 sqlite，中途停掉后用同一条命令重跑，会跳过已完成的题。
- 放进 tmux 后台跑：`tmux attach -t gsm8k` 查看，`Ctrl+B` 再按 `D` 退出。合盖会暂停，打开后接着跑；终端 tab 被关掉，里面的评测就会停。
- 需要 GPU 的任务放到云 GPU（如 AutoDL）上跑。

**完整命令**

```bash
lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B --tasks gsm8k --device mps --use_cache cache/base --output_path results/base --log_samples
```

只想先拿到一个分数，可以用 `lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B --tasks gsm8k --limit 20` 只跑 20 题。

### 实践：错题分析

用 `--log_samples` 产生的 `samples_*.jsonl`，把错题分成计算错误、理解错题意、格式错误、停不下来四类。数据是 chat 格式、`max_gen_toks=2048` 的那几组评测（各模型的含义见下文「SFT」一节）。

| 模型 | 错题数 | 计算错误 | 理解错题意 | 格式错误 | 停不下来 |
| --- | --- | --- | --- | --- | --- |
| base_chat | 932/1319 | 193 (21%) | 655 (70%) | 0 | 84 (9%) |
| LoRA | 851/1319 | 73 (9%) | 253 (30%) | 0 | 525 (62%) |
| LoRA + modules_to_save | 877/1319 | 188 (21%) | 654 (75%) | 0 | 35 (4%) |
| 全参数 | 872/1319 | 171 (20%) | 640 (73%) | 0 | 61 (7%) |

**规则**（按顺序判定，属于启发式规则）：输出 ≥ 2000 token 算停不下来 → 没有 `####`，或者 flexible 对 strict 错，算格式错误 → 回答里的 `<<a=b>>` 或 `x + y = z` 有算式算错，算计算错误 → 剩下的都算理解错题意。

**结论**

- 在能正常停止的模型里，错误主要是**理解错题意，约占 73–75%**，也就是列式或思路错了。计算错误一直稳定在约 20%，SFT 前后基本没变化，说明 SFT 没有提升算术能力。
- 纯 LoRA 的计算错误看起来只有 9%，这是因为大部分错题都被归进了"停不下来"，并不是它算得更准。
- 改进方向：理解错题意这一类，适合用 GRPO（按答案对错给奖励）来改善；计算错误可以考虑让模型调用计算器工具。

**局限**：同一道题可能同时有理解错误和计算错误，规则会优先归为计算错误。抽查 4 道题，归类基本正确；其中 1 道两种错误都有。格式错误是 0，是因为没有 `####` 的错题基本都是停不下来的题，已经在第一步被归走了。

```quiz
单选：错题分析里，纯 LoRA 的"计算错误"只占 9%，远低于其他模型的约 20%。最合理的解释是？
- [ ] 纯 LoRA 训练后算术能力明显变强了
- [x] 分类规则按顺序判定，它的大部分错题先被归进了"停不下来"，留给"计算错误"的题自然变少
- [ ] 纯 LoRA 的输出没有 `####`，所以计算错误都被算成了格式错误
- [ ] 纯 LoRA 的错题总数比其他模型少得多
> 正确：规则第一步就把输出 ≥ 2000 token 的题归为"停不下来"，纯 LoRA 有 62% 的错题在这一步被归走，所以比例上的计算错误变少，并不是它算得更准。
> 错项：文中明确说 SFT 前后计算错误稳定在约 20%，没有提升算术能力；格式错误一栏是 0；纯 LoRA 错题 851 道，和其他模型（872、877）差不多。
```

### 实践：通用知识评测（MMLU / C-Eval）与复现核对

只用数学题做 SFT，会不会让模型的通用知识变差（灾难性遗忘，catastrophic forgetting）？在 `--tasks` 里加 `mmlu,ceval-valid` 即可检查。

这组实验换了一台 GPU 实例：新主机驱动是 570（CUDA 12.8），而原环境的 torch 2.13 是给 CUDA 13 编译的，用不了 GPU。解决办法是另建一个环境（torch 2.11+cu128，没有装 vLLM），评测改用 HF 后端，两个 SFT 模型也用同一套脚本重新训练了一遍。

**通用知识（5-shot，按选项概率打分，不套对话模板）**

| 模型 | MMLU | C-Eval valid |
| --- | --- | --- |
| base | 0.476 ± 0.004 | 0.543 ± 0.013 |
| 全参数 SFT | 0.477 | 0.550 |
| LoRA + modules_to_save | 0.470 | 0.536 |

- **没有出现灾难性遗忘。** 全参数 SFT 和 base 基本一样。LoRA + modules_to_save 略低一点（MMLU −0.6，C-Eval −0.7 个百分点），差距在 1–1.5 倍 stderr 以内，不能认定是真的变差了。一个可能的解释是它改动了 embedding 和 lm_head，这两层所有任务都会用到，但这只是推测。
- MMLU 四个大类（STEM / 人文 / 社科 / 其他）的变化都在 1.2 个百分点以内，没有哪一类明显下降。

**复现核对（GSM8K chat，max_gen_toks=2048）**

| 模型 | 第一次（vLLM，torch 2.13） | 重训后（HF，torch 2.11） | 最终 eval loss（第一次 → 重训） | 停不下来（第一次 → 重训） |
| --- | --- | --- | --- | --- |
| 全参数 | 0.339 / 0.341 | 0.331 / 0.331 | 0.439 → 0.439 | 65 → 58 |
| LoRA + modules_to_save | 0.335 / 0.335 | 0.340 / 0.340 | 0.423 → 0.423 | 35 → 34 |

- 训练基本可以复现：最终 eval loss 一模一样，可训练参数量也一样。
- GSM8K 分数差了 0.5–0.8 个百分点，在 stderr（0.013）以内。这一次同时换了评测后端（vLLM → HF）和 torch 版本，所以不能把差异单独归到某一个因素上。两次结果里，"能正常停止、比 base_chat 高 4 个百分点左右"这个结论都成立。

**用时**：训练 212s / 277s（比第一次慢一些，可能是 torch 版本不同）。HF 后端跑一次 GSM8K 要 25 分钟（vLLM 只要 2 分钟）；MMLU + C-Eval 每个模型 13–19 分钟。

### 评测规范：从训练集留出验证集

**问题**：如果训练过程中每 20 步的验证用的是 GSM8K **test** 集，最后报告分数用的也是 test 集，那么按 test 分数挑 checkpoint 或者决定什么时候停，报告出来的分数就会偏高，相当于先看了考试成绩再挑哪次去汇报。

**已经用 test 集做过中间验证时怎么处理**：照常跑完，最后只评测事先定好的那一步（例如最后一步），不按 test 分数挑。训练过程中的 test 曲线只用来看趋势，写进报告时要注明这一点。

**规范的划分**（随机种子 42），从 SFT 开始就用：

| 数据 | 题数 | 用途 |
| --- | --- | --- |
| train | 6973 | SFT、拒绝采样、GRPO 都只用这部分训练 |
| val | 500 | 挑 checkpoint、决定什么时候停 |
| test | 1319 | 只在最后评测一次 |

- SFT 要用 6973 道题重新训练。如果 SFT 模型见过全部 7473 道训练题，这 500 道验证题也在里面，用它做起点，验证集分数会偏高。
- GRPO 的 `data.val_files` 换成验证集的 parquet 文件，`max_actor_ckpt_to_keep` 设大一些（如 6，每份约 3.5GB）。训完用验证集分数挑出最好的一步，只拿这一个模型去测 test 集。

```quiz
单选：训练中每 20 步在 GSM8K test 集上验证一次，最后挑 test 分数最高的 checkpoint 报告。这样做的主要问题是？
- [ ] test 集太小，分数的误差范围太大
- [ ] 每 20 步验证一次太频繁，会拖慢训练
- [x] 用 test 分数做了选择，报告的分数会偏高，不再是对未见数据的公正估计
- [ ] test 集的题会被混进训练数据，导致模型直接背答案
> 正确：按 test 分数挑 checkpoint 或决定何时停，相当于先看了考试成绩再挑哪次去汇报，选出来的那次分数偏乐观。所以要从 train 里留出 val 做选择，test 只在最后测一次。
> 错项：问题不在 test 集大小或验证频率；验证只做前向评测，并不会把 test 题拿去训练，问题出在"用它做了选择"。
```

## 三、训练框架

学框架先看仓库里的 `examples/`，弄清训练怎么启动、参数怎么传，再按需读源码。

| 框架                                                                           | 负责阶段     | 入口                                                                                               |
| ---------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------ |
| [ms-swift](https://github.com/modelscope/ms-swift)                           | SFT      | 魔搭出品，微调最好上手                                                                                      |
| [Pai-Megatron-Patch](https://github.com/alibaba/Pai-Megatron-Patch)          | Pretrain | 阿里对 Megatron 的封装，[examples 目录](https://github.com/alibaba/Pai-Megatron-Patch/tree/main/examples) |
| [verl](https://github.com/verl-project/verl)                                 | RL       | [grpo_trainer examples](https://github.com/verl-project/verl/tree/main/examples/grpo_trainer)    |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core) | 底层并行实现   | `megatron/core`，TP/PP/DP 都在这里                                                                    |

需要固定版本时可检出：Megatron-LM `d4014908`、Pai-Megatron-Patch `a098ca5a`。

### 实践：ms-swift SFT + vLLM 评测

**SFT**（Supervised Fine-Tuning，监督微调）：用"问题 → 标准回答"的数据继续做下一个 token 预测。数据按对话模板拼成 `<|im_start|>user ... <|im_end|><|im_start|>assistant ... <|im_end|>`，loss 只算 assistant 回答部分的 token（prompt 部分的 label 设为 -100 忽略），因为我们要模型学的是"怎么回答"，不是"怎么复述问题"。回答末尾的 `<|im_end|>` 也算进 loss，模型靠它学会何时停止。

**LoRA**（Low-Rank Adaptation）：冻结原权重 W（d_out × d_in），在旁边加一条低秩支路，前向变成

$$h = Wx + \frac{\alpha}{r} B A x,\quad A\in\mathbb{R}^{r\times d_{in}},\ B\in\mathbb{R}^{d_{out}\times r}$$

- 只训练 A、B。r 远小于 d（如 r=16、d=896），可训练参数从 d_out·d_in 降到 r·(d_in+d_out)。
- B 初始化为 0，所以训练开始时模型和原模型完全一样。
- 训完可以把 BA 乘出来加回 W（"合并"），推理时没有额外开销。
- `all-linear` 表示所有线性层（q/k/v/o、MLP）都挂 LoRA；embedding 和 lm_head 不是普通 Linear 模块，默认不挂，这正是下面"停不下来"问题的根源。

**环境**：RTX 4090 24GB（AutoDL 按量计费，约 ¥2/时）。ms-swift 4.5.3、vLLM 0.29.0、lm-eval 0.4.13、torch 2.13。训练数据是 GSM8K train 7473 条，转成对话格式；训 1 轮，batch size 16，共 458 步。所有评测都是 5-shot、greedy 解码、`max_gen_toks=2048`（和 Mac 上的基线一致）。

**对比表（chat 格式，1319 题）**

| 模型 | strict | flexible | 停不下来（写满 2048 token） | 可训练参数 | 训练用时 | 最终 eval loss |
| --- | --- | --- | --- | --- | --- | --- |
| base_chat（没训练） | 0.293 | 0.296 | 86 | — | — | — |
| LoRA（r=16，all-linear） | 0.355 | 0.279 | **797** | 8.8M（1.7%） | 251s | 0.484 |
| LoRA + modules_to_save embed_tokens lm_head | 0.335 | 0.335 | **35** | 281.1M（36.3%） | 256s | 0.423 |
| 全参数（lr 1e-5） | 0.339 | 0.341 | 65 | 494.0M（100%） | 167s | 0.439 |

参照：base_plain（纯文本格式，vLLM）是 0.340 / 0.349，停不下来 64 题；Mac 上 HF 跑的是 0.351，停不下来 62 题。

**结论**

- 三种 SFT 都比 base_chat 高 4–6 个百分点。strict 最高的是纯 LoRA（0.355），但它停不下来的题有 797 道（60%），flexible 分数被重复的内容拉低了。实际能用的是 modules_to_save 和全参数这两种。
- **纯 LoRA 停不下来的原因**：模型从来不输出 `<|im_end|>`。用 HF generate 直接生成也是一样，所以不是 vLLM 的 bug。Qwen2.5 base 的 `<|im_end|>` 几乎没被训练过；LoRA 只改了线性层，改不到 embedding 和 lm_head，模型就学不会在结尾输出这个 token。改 generation_config 里的 eos 也没用。
- **修复方法**：加 `--modules_to_save embed_tokens lm_head`，停不下来的题从 797 降到 35，比 base 还少。代价是可训练参数从 8.8M 涨到 281M。Qwen2.5-0.5B 设置了 `tie_word_embeddings: true`（embed 和 lm_head 共用一份权重），但 modules_to_save 会各存一份 136M，所以参数量翻倍。合并时没有报错。
- SFT 后的分数（0.335–0.339）和纯文本格式的 base（0.340）基本一样。这说明 SFT 主要是让模型学会了对话格式，数学能力没有明显提升。想提升推理能力要靠下一阶段的 GRPO。
- 一句话总结：base 模型做 LoRA SFT，要么把 embed_tokens 和 lm_head 加进 modules_to_save，要么用 Instruct 版本的模型。否则模型学不会输出新的特殊 token，结果就是停不下来。

```quiz
多选：关于 Qwen2.5-0.5B base 做纯 LoRA SFT 后"停不下来"，下面哪些说法符合本文的分析？
- [x] 根本原因是模型几乎从不输出 `<|im_end|>`，而纯 LoRA 只改线性层，改不到 embedding 和 lm_head
- [ ] 这是 vLLM 的 bug，换成 HF generate 就能正常停止
- [ ] 把 generation_config 里的 eos 改成别的 token 就能解决
- [x] 加 `--modules_to_save embed_tokens lm_head` 可以修复，代价是可训练参数从 8.8M 涨到 281M
- [x] 换用 Instruct 版本的模型做起点也是一种解决办法
> 正确：base 模型的 `<|im_end|>` 几乎没被训练过，要学会在结尾输出它，就得能更新 embedding 和 lm_head；modules_to_save 或换 Instruct 模型都能做到。
> 错项：用 HF generate 直接生成也停不下来，所以不是 vLLM 的问题；文中也试过改 eos，没有用，因为模型本身就不会生成那个 token。
```

**用时**：每组评测约 100–180 秒（Mac 上 HF 要 2.5 小时）；每次训练 3–4 分钟；合并约 17 秒。整组实验 GPU 开机约 1 小时，花费约 ¥2。

**踩坑**

- ms-swift 4.x 把 `--train_type` 改名成了 `--tuner_type`。
- lm-eval 用 vLLM 时，默认最多只生成 256 个 token，会截断回答。要加 `--gen_kwargs max_gen_toks=2048`。
- AutoDL 通过 SSH 执行命令时 PATH 里没有 pip，要先 `export PATH=/root/miniconda3/bin:$PATH`；pip 不要开学术加速，会变慢。

### 实践：verl 安装与 GRPO 试跑

**GRPO**（Group Relative Policy Optimization，出自 DeepSeekMath）：对每道题 q 用当前模型采样一组 G 个回答 o_1…o_G，得到 reward r_1…r_G，每个回答的 advantage 是组内标准化后的 reward：

$$\hat A_i = \frac{r_i - \mathrm{mean}(r_1..r_G)}{\mathrm{std}(r_1..r_G)}$$

回答里每个 token 共享这个 advantage，然后用和 PPO 相同的 clip 目标更新：

$$\mathcal{L} = -\frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t \min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big) + \beta\,\mathrm{KL}(\pi_\theta\|\pi_{ref})$$

其中 ρ = π_θ(token) / π_old(token) 是新旧策略概率比，clip 限制每次更新幅度。

- **为什么不要 critic**：PPO 用一个和策略差不多大的 value 网络估计"这道题平均能拿多少分"作为基线；GRPO 直接用同题多个回答的平均分当基线，省一份模型的显存和训练。
- **坑**：一组回答全对或全错时 std = 0、advantage 全为 0，这道题不产生梯度。题太难或太简单都浪费采样，所以组大小和题目难度要匹配。

```quiz
单选：GRPO 中某道题采样的 8 个回答全部答对（reward 全为 1），这道题对本步参数更新的贡献是？
- [ ] 贡献最大，因为 reward 总和最高
- [x] 几乎没有贡献，因为组内 reward 标准化后 advantage 全为 0
- [ ] 会让模型更倾向于生成更长的回答
- [ ] 会被当成负样本，压低这些回答的概率
> advantage 是 reward 减去组内均值再除以组内标准差；8 个都是 1 时减完均值全为 0，策略梯度项为 0（实现里分母会加一个小 eps 防止除零）。
> GRPO 看的是组内相对好坏，不是 reward 绝对值，所以全对的题不提供"哪种写法更好"的信号；也不会被当负样本。只剩 KL 项还有一点梯度。
```

**安装**：verl 0.10.0.dev（GitHub commit 6093e00），装在单独的环境里。这个环境复用系统的 torch 2.13 / vLLM 0.29，另外装了 verl 要求的 transformers 5.12.1（ms-swift 用的是 5.16.1，所以分开装）。

**踩坑：torch 残留文件**：`import vllm` 报 `AssertionError: duplicate template name`。原因是镜像自带的 torch 2.8 升级到 2.13 时，留下了 76 个旧版本的 .py 文件，不在 2.13 的文件清单（RECORD）里。其中旧的 `torch/_inductor/kernel/flex_attention.py` 和 2.13 新的 `flex/` 目录重复注册了同一个模板。把这 76 个文件挪走就好了。**pip 升级 torch 后遇到奇怪的报错，先查有没有这种残留文件。**

**GRPO 试跑（2 步，batch 16 × 每题 4 个回答）**：exit 0。

| 指标 | step 1 | step 2 |
| --- | --- | --- |
| reward 均值（答对率） | 0.297 | 0.234 |
| 平均回答长度（token） | 159 | 198 |
| 每步用时 | 39.8s（第一步包含预热） | 14.2s |
| GPU 显存峰值（reserved） | 20.6GB | 21.6GB / 24GB |

- 训练时算的概率和 vLLM 生成时的概率高度一致（Pearson 相关系数 0.9997），说明权重同步没有问题。
- 显存比较紧（21.6/24GB）。正式跑时靠 `use_dynamic_bsz` 控制每张卡上的 token 数，显存应该和试跑差不多。如果 OOM，就把 `rollout.gpu_memory_utilization` 从 0.4 调到 0.3。
- 有一个 DataLoader worker 被系统杀掉了（signal: Killed），但没影响跑完。可以在脚本里加上 `data.dataloader_num_workers=2`（默认是 8）。

**正式训练的启动方式**（在服务器的 tmux 里运行，把日志同时写进文件）：

```bash
cd /root/autodl-tmp/llm-lab && MODE=full bash scripts/grpo.sh 2>&1 | tee logs/grpo_full.log
```

估算：每题 8 个回答，batch 128，一步约 1024 条回答，按试跑的速度推算大约 60–90 秒一步。2 轮一共 116 步，大约 2–3 小时，¥4–6。

### verl GRPO 脚本逐参数说明（`scripts/grpo.sh`）

改编自 verl 官方 `examples/grpo_trainer/run_qwen3_4b_fsdp.sh`，主要是把 8 卡改成了单卡。

**算法**

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `algorithm.adv_estimator` | grpo | 用 GRPO 算 advantage：同一道题的 n 个回答里，每个回答的 reward 减去组内平均值，再除以组内标准差。不需要 critic 模型 |
| `algorithm.use_kl_in_reward` | False | 不把 KL 扣进 reward 里（PPO 的做法），而是放到 loss 里（见下面的 `use_kl_loss`） |
| `trainer.critic_warmup` | 0 | GRPO 没有 critic，不需要预热 |

**数据**

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `data.train_batch_size` | 128（试跑 16） | 每一步取多少道题 |
| `rollout.n` | 8（试跑 4） | 每道题生成几个回答，也就是 GRPO 里"组"的大小。一步总共 128 × 8 = 1024 条回答 |
| `data.max_prompt_length` / `max_response_length` | 512 / 1024 | prompt 和回答的最大长度，回答超出就截断。试跑时有 1.6–4.7% 的回答写到了 1024 |
| `data.filter_overlong_prompts` | True | 直接丢掉 prompt 超长的题 |
| `data.truncation` | error | 如果还有超长的 prompt，直接报错，不会悄悄截断 |

**模型（actor）**

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `model.path` | SFT 模型（LoRA+mts 合并版） | 起点模型。选它是因为它已经能正常停止，不会一开始就被停不下来的问题拖垮 |
| `use_remove_padding` | True | 把一个 batch 里的 padding 去掉后拼接起来计算，省显存也更快 |
| `enable_gradient_checkpointing` | True | 反向传播时重新计算中间结果，用时间换显存 |
| `override_config.attn_implementation` | sdpa | 默认是 flash_attention_2，但没装 flash-attn，所以改用 PyTorch 自带的 sdpa |
| `actor.optim.lr` | 1e-6 | RL 阶段学习率要很小（SFT 用的是 1e-4 / 1e-5），否则模型容易崩 |
| `ppo_mini_batch_size` | 64 | 1024 条回答按 64 道题一组切开，每组更新一次参数，所以一步里会更新 128/64 = 2 次 |
| `use_dynamic_bsz` + `ppo_max_token_len_per_gpu` | True / 16384 | 按 token 数（而不是条数）组 micro batch，这样长回答和短回答占用的显存差不多 |

**KL 约束（防止模型偏离 SFT 模型太远）**

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `use_kl_loss` | True | 在 loss 里加上"当前模型和参考模型之间的 KL" |
| `kl_loss_coef` | 0.001 | KL 的权重，官方例子也是这个值。试跑时 kl_loss 大约 0.0006，很小 |
| `kl_loss_type` | low_var_kl | k3 估计量：记 r = π_ref / π_θ，用 r − 1 − log r 估计 KL。它恒 ≥ 0、无偏，方差比直接用 −log r 小 |
| `ref.fsdp_config.param_offload` | True | 参考模型只做前向计算，平时放在 CPU 内存里，用的时候再搬上 GPU，省显存 |
| `entropy_coeff` | 0 | 不额外鼓励模型输出更随机 |

**Rollout（用 vLLM 生成回答）**

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `rollout.name` | vllm | 用 vLLM 生成回答，比 HF generate 快很多（continuous batching） |
| `gpu_memory_utilization` | 0.4 | vLLM 最多占用 40% 显存，剩下的留给训练。单卡上训练和生成共用一张 GPU，这个值是显存分配的关键 |
| `tensor_model_parallel_size` | 1 | 单卡，不切分模型 |
| `log_prob_*` | 16 / dynamic | 重新计算 old_log_prob 和 ref_log_prob 时的 batch 设置 |

**Trainer**

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `total_epochs` | 2 | 把训练集完整跑 2 遍，约 116 步 |
| `save_freq` / `max_actor_ckpt_to_keep` | 20 / 2 | 每 20 步存一次 checkpoint，只保留最新的 2 份，防止写满 50GB 的数据盘 |
| `test_freq` / `val_before_train` | 20 / True | 训练前先在测试集上验证一次，拿到起点分数，之后每 20 步验证一次 |
| `resume_mode`（默认 auto） | auto | 中断后用同一条命令重跑，会自动从最新的 checkpoint 继续 |
| `ray_kwargs...py_executable` | null | 用当前的 Python 环境；官方例子默认用 `uv run` |

**reward 是怎么算的**：parquet 里的 `data_source` 是 `openai/gsm8k`，verl 会根据它自动选用 `verl/utils/reward_score/gsm8k.py`。它用正则提取 `#### 数字`，和 `ground_truth` 一样就得 1 分，否则得 0 分。prompt 只放题目本身，没有加官方例子里的 "Let's think step by step..."，这样和 SFT 训练数据的格式保持一致。

**日志里重点看的指标**：`critic/score/mean`（答对率，应该上升）、`response_length/mean`（回答长度，看会不会越来越长）、`actor/kl_loss`（和 SFT 模型的偏离程度）、`actor/entropy`（降得太快说明回答越来越单一）、`response_length/clip_ratio`（写满 1024 的比例）。

### 实践：GRPO 正式训练（前 80 步）

**配置**：起点是 SFT 模型（LoRA + modules_to_save 合并版）。GSM8K train 共 7473 道题，每步取 128 道、每道生成 8 个回答，跑 2 个 epoch，共 116 步。学习率 1e-6，KL 系数 0.001。单卡 4090。训练跑完后用脚本自动评测 GRPO、SFT、base 三个模型的 GSM8K / MMLU / C-Eval，然后打包结果、关机；另外设一个保险计时强制关机，防止空跑计费。

**第一次启动爆了显存**：第 1 步更新 actor 时 OOM。原因是 `ppo_max_token_len_per_gpu=16384`，一个 micro batch 最多能放 16384 个 token，光 logits 就要 151,936 词表 × 16,384 token × 4 字节（fp32）≈ 10GB，算 log_softmax 时还要再来一份。试跑时整个 batch 才 15.8k 个 token，所以没有暴露出来。改成 6144 个 token，同时把 log_prob 的上限改成 8192、vLLM 显存占比改成 0.35、开启 `expandable_segments`，之后显存峰值降到 18.9GB，一步约 103 秒。

**测试集答对率（0-shot greedy，每 20 步测一次）**

| 步数 | 0 | 20 | 40 | 60 | 80 |
| --- | --- | --- | --- | --- | --- |
| 答对率 | 0.347 | 0.403 | 0.453 | 0.475 | 0.487 |
| 和上一次比 | — | +5.6 | +5.0 | +2.2 | +1.2 |

**训练过程（每 10 步的平均值）**

| 步数 | 训练时的答对率 | entropy | 回答长度 | KL |
| --- | --- | --- | --- | --- |
| 1–10 | 0.250 | 1.64 | 164 | 0.002 |
| 11–20 | 0.318 | 1.07 | 150 | 0.013 |
| 21–30 | 0.437 | 0.61 | 140 | 0.042 |
| 31–40 | 0.511 | 0.42 | 140 | 0.061 |
| 41–50 | 0.554 | 0.31 | 150 | 0.073 |
| 51–60 | 0.596 | 0.25 | 154 | 0.073 |
| 61–70 | 0.600 | 0.22 | 157 | 0.076 |
| 71–80 | 0.635 | 0.16 | 155 | 0.073 |

**分析**

- 测试集答对率在 80 步里涨了 14 个百分点，但每 20 步的涨幅从 5 个百分点降到了 1.2 个，快涨到头了。
- 进入第 2 个 epoch 后，训练时的答对率涨得比测试集快（训练 +3.5，测试 +1.2），差距在拉大，有过拟合的迹象。
- entropy 从 1.64 一路降到 0.16，已经低于 0.2，说明模型的回答越来越集中在少数几种写法上。回答长度和 KL 都很稳定，没有看到钻 reward 规则空子（reward hacking）的迹象。
- 经验：这个设置下大约 60 步（1 个 epoch）就够了，应该用验证集判断什么时候停。
- 注意：这里的测试集曲线只用来看趋势，最后只评测事先定好的第 116 步（见上文「评测规范」）。
- 一个待核实的现象：设置了 `max_actor_ckpt_to_keep=2`，但硬盘上出现了 4 个 global_step 目录，需要检查这个设置是否生效。

```quiz
多选：根据 GRPO 前 80 步的数据，下面哪些判断有依据？
- [x] 测试集涨幅从每 20 步 +5.6 降到 +1.2，收益在递减
- [x] 第 2 个 epoch 里训练答对率涨得比测试集快，有过拟合迹象
- [ ] entropy 从 1.64 降到 0.16，说明模型在钻 reward 规则的空子（reward hacking）
- [x] 回答长度和 KL 都很稳定，没有看到 reward hacking 的迹象
- [ ] 继续训到 116 步，测试集答对率还会保持每 20 步 +5 的涨幅
> 正确：涨幅递减、训练与测试的差距拉大、长度和 KL 平稳，这三点都直接来自表格和分析。
> 错项：entropy 下降说明回答越来越集中在少数写法上，不等于 reward hacking；判断 hacking 要看长度、KL 有没有异常，而它们都平稳。涨幅已经在递减，没有理由认为会恢复到 +5。
```

## 四、数据处理

[DCLM (DataComp for Language Models)](https://github.com/mlfoundations/dclm) —— 预训练数据清洗和配比的标准参考，从爬取到去重到质量过滤的完整 pipeline。典型步骤：

1. **文本抽取**：从 Common Crawl 的 HTML 里抽正文（去导航栏、广告）。
2. **启发式过滤**：语言识别、长度、重复行比例、符号比例等规则。
3. **去重**：精确去重（hash）+ 近似去重（MinHash 估计文档间 Jaccard 相似度，相似度高的只留一份）。重复数据会让模型背诵、浪费算力。
4. **模型过滤**：训练一个 fastText 二分类器，正样本是高质量文本（DCLM 用的是 OpenHermes 指令数据和 ELI5 问答），负样本是随机网页，按分类器打分只保留最高的约 10%。DCLM 的结论是这一步带来的提升最大。

在 GSM8K 实践中，数据处理只做了"转成对话格式"这一步，是三个问题里最薄弱的。数据侧可做的练习：

- **拒绝采样（rejection sampling），做一轮数据迭代**：用 SFT 模型对训练集每道题生成多个答案，只保留答对的，再训练一次。它相当于只用正样本、reward 为 0/1 的离线 RL，可以作为 GRPO 的对照实验：GRPO 还会利用错误样本（负 advantage）把错误写法的概率压下去。
- **STaR / ReST 式多轮自我改进**：把上面的一轮扩展成多轮。
  - **每轮流程**：用 vLLM 对 GSM8K 训练集每道题采样 8 个答案（temperature > 0）→ 用程序比对 `####` 后面的数字，判断对错 → 只保留答对的答案 → 用 ms-swift 做 SFT → 用这一轮的模型进入下一轮。一共跑 3–5 轮。
  - **每轮评测**：GSM8K 分数；答案多样性（8 个答案里有几种不同的解法或写法，用来检查模型是不是越训越单一）；始终做不对的题数（8 个答案全错的题，看这类题会不会随着轮数减少）；MMLU（检查通用知识有没有变差）。
  - **最后对比**：和 GRPO 比较，两边用同样的起点模型和同样的评测设置。比较的问题是：只用"筛选答对的样本再 SFT"，和用 RL 按答案对错给奖励，哪个效果更好、哪个成本更低。
- **领域继续预训练（continued pretraining）**：做一个简化版 DCLM 清洗某个领域的文本，用 Pai-Megatron-Patch 对小模型做 continued pretraining，对比数据过滤前后的 perplexity 和 C-Eval / MMLU 分数。

## 五、技术报告（推荐阅读顺序）

1. **OLMo 2 / OLMo 3** —— Allen AI，全流程开源，数据配方和训练细节写得最全
2. **Llama 3** —— 工业界规模化训练的标准答案（AI Infra 方向重点看大规模并行、训练出故障怎么恢复）
3. **Phi-4** —— 小模型 + 合成数据路线
4. [Tülu 3（arXiv 2411.15124）](https://arxiv.org/pdf/2411.15124) —— 专门讲后训练（SFT + DPO + RLVR）。读法：先看流程图，再看 RLVR 那一节，SFT 数据配比那一节只看表格
5. [OLMoE（arXiv 2409.02060）](https://arxiv.org/pdf/2409.02060) —— MoE 模型怎么训

读完这些报告后应该掌握的要点：

- 后训练的顺序：先 SFT，再 DPO，最后 RLVR。SFT 决定模型能做到什么程度，RL 提高模型做对的概率。
- RL 教不会模型完全不会的东西：如果模型从来不输出某个 token，就要先靠 SFT 把它教会（上文 LoRA 停不下来的例子就是这样）。
- OLMo 2：训练稳定性（QK-norm：对 q、k 先做归一化再点积，防止 attention logit 随训练变大而爆炸；z-loss：在 loss 里加 (log Σ exp(logit))² 的小惩罚，让 softmax 归一化项不漂移）、两阶段预训练（最后用高质量数据做 mid-training）、模型平均（把多个 checkpoint 的权重取平均，通常比单个更好）。

## 六、推荐学习路径

1. lm-eval-harness 跑通一次 GSM8K，拿到分数
2. ms-swift 跑一次小模型 SFT，再用第 1 步的方法评测，看分数变化
3. 读 Tülu 3 报告，对照第 2 步理解后训练每个阶段在干什么
4. verl 跑 GRPO example
5. 读 OLMo 2 + DCLM，补预训练和数据侧
6. 选读：Phi-4（合成数据）、OLMoE（MoE），看 Megatron-LM core 里的 TP / PP / DP

## 七、云 GPU 环境踩坑

- AutoDL 克隆实例**不一定复制数据盘**。模型要么放在系统盘上，要么用跨实例拷贝，要么提前传回本地。
- 换主机后先运行 `python -c "import torch;print(torch.cuda.is_available())"`。驱动版本不同时，torch 可能用不了 GPU。
- 很多小文件用 scp 拉取很慢，要先在服务器上 `tar czf` 打包再下载（29MB 压缩后 7.5MB，几秒就下完了）。
- 任务跑完要及时关机，否则按量计费会一直计费；可以在脚本最后加自动关机，再设一个保险计时。
