# GPT-2 逐章覆盖核对

状态：31/31 章已映射并经独立审校；发布源在 rewrite/05 Learning/03 AI & LLM/Karpathy，构建内容镜像在 content/03 AI & LLM/Karpathy。

| 源章节 | 笔记章节 | 状态 |
| --- | --- | --- |
| 0:0 intro: Let’s reproduce GPT-2 (124M) | 00:00 复现的对象与判据 | 已覆盖 |
| 3:39 exploring the GPT-2 (124M) OpenAI checkpoint | 03:39 checkpoint 是模型结构的可检查规格 | 已覆盖 |
| 13:47 SECTION 1: implementing the GPT-2 nn.Module | 13:47 GPT-2 block：pre-norm、attention 与逐位置 MLP | 已覆盖 |
| 28:8 loading the huggingface/GPT-2 parameters | 28:08 搬运权重时必须验证布局 | 已覆盖 |
| 31:0 implementing the forward pass to get logits | 31:00 forward 的输出为何是每个位置一组 logits | 已覆盖 |
| 33:31 sampling init, prefix tokens, tokenization | 33:31 采样前缀、tokenizer 与推理状态 | 已覆盖 |
| 37:2 sampling loop | 37:02 top-k sampling 的索引与概率 | 已覆盖 |
| 41:47 sample, auto-detect the device | 41:47 采样一致性与设备自动检测 | 已覆盖 |
| 45:50 let’s train: data batches (B,T) → logits (B,T,C) | 45:50 用移位 token stream 构造训练批次 | 已覆盖 |
| 52:53 cross entropy loss | 52:53 Cross entropy、flatten 与随机基线 | 已覆盖 |
| 56:42 optimization loop: overfit a single batch | 56:42 单 batch 过拟合用于验证优化链路 | 已覆盖 |
| 62:0 data loader lite | 62:00 DataLoaderLite：按序遍历的最小状态机 | 已覆盖 |
| 66:14 parameter sharing wte and lm_head | 66:14 Weight tying：同一矩阵承担输入与输出 | 已覆盖 |
| 73:47 model initialization: std 0.02, residual init | 73:47 初始化为何要缩放 residual 输出 | 已覆盖 |
| 82:18 SECTION 2: Let’s make it fast. GPUs, mixed precision, 1000ms | 82:18 先建立可信的性能基线 | 已覆盖 |
| 88:14 Tensor Cores, timing the code, TF32 precision, 333ms | 88:14 Tensor Cores、TF32 与异步计时 | 已覆盖 |
| 99:38 float16, gradient scalers, bfloat16, 300ms | 99:38 BF16 mixed precision 降低哪些开销 | 已覆盖 |
| 108:15 torch.compile, Python overhead, kernel fusion, 130ms | 108:15 `torch.compile`：减少解释器与 HBM 往返 | 已覆盖 |
| 120:18 flash attention, 96ms | 120:18 FlashAttention 改写算法以避开 T² 中间存储 | 已覆盖 |
| 126:54 nice/ugly numbers. vocab size 50257 → 50304, 93ms | 126:54 vocabulary padding 为何增加计算却更快 | 已覆盖 |
| 134:55 SECTION 3: hyperpamaters, AdamW, gradient clipping | 134:55 AdamW 配置与 global gradient clipping | 已覆盖 |
| 141:6 learning rate scheduler: warmup + cosine decay | 141:06 Warmup 与 cosine decay 的时间单位 | 已覆盖 |
| 146:21 batch size schedule, weight decay, FusedAdamW, 90ms | 146:21 Batch ramp、weight decay 与 fused AdamW | 已覆盖 |
| 154:9 gradient accumulation | 154:09 Gradient accumulation 必须保持 loss 的平均尺度 | 已覆盖 |
| 166:52 distributed data parallel (DDP) | 166:52 DDP：数据不同、梯度相同、参数同步更新 | 已覆盖 |
| 190:21 datasets used in GPT-2, GPT-3, FineWeb (EDU) | 190:21 从 WebText 到 FineWeb-Edu：数据也是复现变量 | 已覆盖 |
| 203:10 validation data split, validation loss, sampling revive | 203:10 验证、采样与训练随机状态的隔离 | 已覆盖 |
| 208:23 evaluation: HellaSwag, starting the run | 208:23 HellaSwag：用 continuation likelihood 评测基础模型 | 已覆盖 |
| 223:5 SECTION 4: results in the morning! GPT-2, GPT-3 repro | 223:05 10B 与 40B token run 能说明什么 | 已覆盖 |
| 236:21 shoutout to llm.c, equivalent but faster code in raw C/CUDA | 236:21 llm.c：以参考实现验证专用 CUDA 路径 | 已覆盖 |
| 239:39 summary, phew, build-nanogpt github repo | 239:39 把教学代码转为可靠实验 | 已覆盖 |
