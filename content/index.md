---
title: CS 与 LLM 学习知识库
---

面向计算机专业新生的中文知识库：从 CS 基础课程，到大语言模型（LLM）的训练与推理系统。每篇笔记都配有可作答的选择题。算法刷题见 [NudgeCode](https://nudgecode.liangyue.site)。

**从哪里开始**：刚学编程 → Python 基础、CS50；想系统学 CS → CS 自学路线；想读 AI 框架源码 → AI Infra 前置知识；想了解大模型 → AI 方向总览、CS336。

## CS 基础

- **自学路线**
  - [[01 CS 基础/自学路线/00 路线总览|CS 基础自学路线 · 总览]] — 15 门公开课的依赖关系、按方向的学习路径和每门课解决的问题
  - [[01 CS 基础/自学路线/01 · CS61A 编程与抽象|UC Berkeley CS 61A · 编程与抽象思维]] — CS61A 知识精要：环境模型、高阶函数、递归、数据抽象、生成器、解释器
  - [[01 CS 基础/自学路线/02 · MIT 18.06 线性代数|MIT 18.06 · Linear Algebra]] — 18.06 知识精要：四个子空间、LU、投影与最小二乘、特征值、正定、SVD
  - [[01 CS 基础/自学路线/03 · Stat 110 概率论|Harvard Stat 110 · Probability]] — Stat 110 知识精要：贝叶斯、期望线性性、常见分布、协方差、极限定理
  - [[01 CS 基础/自学路线/04 · MIT 6.042J 离散数学|MIT 6.042J · Mathematics for Computer Science]] — 6.042J 知识精要：证明方法、归纳与不变式、数论与 RSA、图论、递推、计数
  - [[01 CS 基础/自学路线/05 · Stanford CS161 算法设计|Stanford CS 161 · 算法设计与分析]] — CS161 知识精要：主定理、分治、随机快排、图算法、贪心、DP、NP 完全
  - [[01 CS 基础/自学路线/06 · CS61B 数据结构|UC Berkeley CS 61B · 数据结构]] — CS61B 知识精要：引用语义、链表与数组、BST、哈希表、堆、并查集、图、排序
  - [[01 CS 基础/自学路线/07 · CMU 15-213 CSAPP 计算机系统|CMU 15-213 · 计算机系统（CSAPP）]] — CSAPP 知识精要：整数与浮点、汇编与栈帧、缓存、链接、虚拟内存、并发
  - [[01 CS 基础/自学路线/08 · MIT 6.1810 操作系统|MIT 6.1810 · 操作系统工程（原 6.S081 / 6.828）]] — 6.1810 知识精要：trap、页表、COW fork、锁与调度、文件系统
  - [[01 CS 基础/自学路线/09 · Stanford CS144 计算机网络|Stanford CS 144 · 计算机网络导论]] — CS144 知识精要：分层封装、IP 路由、TCP 可靠传输与拥塞控制、NAT、DNS、HTTP
  - [[01 CS 基础/自学路线/10 · Andrew Ng 机器学习专项|Andrew Ng · Machine Learning Specialization（新版）]] — 吴恩达机器学习精要：回归与梯度下降、正则化、偏差方差、神经网络、决策树、聚类、推荐、强化学习
  - [[01 CS 基础/自学路线/11 · Stanford CS231n 深度学习视觉|Stanford CS 231n · 深度学习与视觉识别]] — CS231n 知识精要：线性分类与 softmax、反向传播、CNN 尺寸计算、训练技巧、ResNet、检测分割、ViT
  - [[01 CS 基础/自学路线/12 · Stanford CS224n NLP|Stanford CS 224n · 深度学习与自然语言处理]] — CS224n 知识精要：word2vec、RNN/LSTM、注意力、Transformer、BPE、预训练、微调对齐、评估
  - [[01 CS 基础/自学路线/13 · Karpathy 从零构建 GPT|Karpathy · 从零构建 GPT（nanoGPT / llm.c）]] — Karpathy 系列精要：bigram 与 MLP 语言模型、micrograd、自注意力、GPT 结构、训练采样、tokenizer
  - [[01 CS 基础/自学路线/14 · MIT 6.5840 分布式系统|MIT 6.5840 · 分布式系统（原 6.824）]] — 6.5840 知识精要：MapReduce、RPC 与故障、主备复制、Raft、线性一致性、分片 KV、CAP
  - [[01 CS 基础/自学路线/15 · CMU 15-445 数据库系统|CMU 15-445 · 数据库系统导论]] — 15-445 知识精要：页与缓冲池、B+ 树、哈希索引、连接算法、查询优化、2PL/MVCC、WAL/ARIES
  - [[01 CS 基础/自学路线/99 · 补充资源与工程习惯|补充资源与工程习惯]] — 所有课程通用的学习方法、社区解答使用规则、工程习惯清单与跨课程资源
- **课程笔记**
  - [[01 CS 基础/课程笔记/CrashCourse_CS|Crash Course Computer Science 完整课程笔记]] — 40 集计算机全景：从晶体管、CPU 到操作系统、网络、安全与 AI
  - [[01 CS 基础/课程笔记/CS50_2024_完整课程笔记|CS50 2024 完整课程笔记]] — CS50x 与 CS50 SQL：C 与内存、算法、数据结构、SQL、Web
  - [[01 CS 基础/课程笔记/CSAPP_完整课程笔记|CSAPP 完整课程笔记]] — CSAPP：数据表示、汇编、Cache、链接、进程、虚存、I/O、网络、并发
  - [[01 CS 基础/课程笔记/MIT Missing Semester 2026|MIT Missing Semester 2026]] — MIT Missing Semester 2026 全 9 讲：shell、Git、调试、打包、AI 编程与代码质量
  - [[01 CS 基础/课程笔记/计算机网络|计算机网络]] — 从网线到 HTTPS：以太网、IP 路由、TCP/UDP、DNS、TLS 机制
  - [[01 CS 基础/课程笔记/软件工程自学者教程_CS2113T_中文精编版|软件工程自学者教程（Software Engineering for Self-Directed Learners）]] — CS2113T 软件工程：OOP、需求、设计原则与模式、测试、Git 协作
- **Python 基础**
  - [[01 CS 基础/Python 基础/00 索引|Python 基础 · 索引]] — Python 基础笔记的阅读顺序：报错调试、布尔与短路、while 循环
  - [[01 CS 基础/Python 基础/01 · 报错与调试|Python · 报错与调试（stack trace 与 assert）]] — 读懂 stack trace、常见错误类型的成因，用 assert 让错误尽早暴露
  - [[01 CS 基础/Python 基础/02 · 布尔与短路求值|Python · 布尔与短路求值]] — truthy/falsy 的判定协议，and/or 短路与返回值，优先级和常见坑
  - [[01 CS 基础/Python 基础/03 · while 循环|Python · while 循环]] — while 的执行流程与三要素，break/continue/else，for 的底层机制与常见坑
- **AI Infra 前置知识**
  - [[01 CS 基础/AI Infra 前置知识/00 · AI Infra 前置知识索引|AI Infra 前置知识 · 索引]] — 读懂 PyTorch / vLLM 源码、排查环境问题所需的工程基础，按顺序读
  - [[01 CS 基础/AI Infra 前置知识/01 · Python 名字、对象与引用|Python 名字、对象与引用]] — 变量是名字不是盒子：is/==、hash、可变性、拷贝与 tensor 别名
  - [[01 CS 基础/AI Infra 前置知识/02 · Python 迭代器与生成器|Python 迭代器与生成器]] — 迭代协议、yield/send、itertools、生成器关闭与流式数据处理
  - [[01 CS 基础/AI Infra 前置知识/03 · Python 装饰器与上下文管理器|Python 装饰器与上下文管理器]] — 闭包、装饰器叠加与类装饰器、with 协议、ExitStack、no_grad
  - [[01 CS 基础/AI Infra 前置知识/04 · Python 并发：GIL、线程、进程与 asyncio|Python 并发：GIL、线程、进程与 asyncio]] — GIL、线程与锁、进程池与启动方式、asyncio 任务与取消
  - [[01 CS 基础/AI Infra 前置知识/05 · Python 性能分析：先测量再优化|Python 性能分析：先测量再优化]] — 计时、cProfile/line_profiler/py-spy 找热点、tracemalloc 查内存
  - [[01 CS 基础/AI Infra 前置知识/06 · C++ 指针、连续内存与 RAII|C++ 指针、连续内存与 RAII]] — 指针与引用、连续内存、栈与堆、RAII、vector、span 与 UB
  - [[01 CS 基础/AI Infra 前置知识/07 · C++ 智能指针与移动语义|C++ 智能指针与移动语义]] — 所有权、unique/shared/weak_ptr、拷贝与移动、Rule of Zero、模板
  - [[01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|编译、链接与动态库]] — 编译四步、符号与链接错误、静态库与动态库、ABI、头文件与 ODR
  - [[01 CS 基础/AI Infra 前置知识/09 · 最小 CMake 项目|最小 CMake 项目]] — CMake 的 target、PUBLIC/PRIVATE、构建类型与 find_package 找依赖
  - [[01 CS 基础/AI Infra 前置知识/10 · pybind11：让 Python 调用 C++|pybind11：让 Python 调用 C++]] — ctypes、pybind11 绑定与 CMake 构建、numpy 零拷贝、释放 GIL
  - [[01 CS 基础/AI Infra 前置知识/11 · Linux 进程、信号与资源查看|Linux 进程、信号与资源查看]] — 进程与信号、/proc、strace、cgroup 与容器资源限制
  - [[01 CS 基础/AI Infra 前置知识/12 · GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch|GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch]] — GPU 软件栈分层、版本与架构兼容、常见 CUDA 报错排查
- [[01 CS 基础/多线程与线程同步｜美团文章阅读笔记|多线程与线程同步｜美团文章阅读笔记]] — 数据竞争的成因，锁、条件变量、原子操作、CAS、内存序与伪共享

## AI & LLM

- [[03 AI & LLM/00 AI 方向总览|AI / LLM 领域地图]] — LLM 六个方向各解决什么问题、核心技术、代表论文与所需基础
- **CS336**
  - [[03 AI & LLM/CS336/CS336 A1 作业笔记|CS336 A1 作业笔记]] — A1 书面题：Unicode / UTF-8 与 BPE 训练实现
  - [[03 AI & LLM/CS336/CS336 L1 · 课程总览与分词|CS336 L1 · 课程总览与分词]] — 课程五个单元的主线，以及 BPE 分词器的训练、编码与词表权衡
  - [[03 AI & LLM/CS336/CS336 L2 · PyTorch 与资源核算|CS336 L2 · PyTorch 与资源核算]] — 估算训练的 FLOPs、显存与时间：dtype、6ND、算术强度、内存账本
  - [[03 AI & LLM/CS336/CS336 L3 · 架构与超参数|CS336 L3 · 架构与超参数]] — 现代 Transformer 组件选择：RMSNorm、SwiGLU、RoPE、GQA
  - [[03 AI & LLM/CS336/CS336 L4 · 注意力替代方案与 MoE|CS336 L4 · 注意力替代方案与 MoE]] — 线性注意力、门控 RNN、稀疏注意力，以及 MoE 的路由、负载均衡与 MLA
  - [[03 AI & LLM/CS336/CS336 L5 · GPU 与 TPU|CS336 L5 · GPU 与 TPU]] — GPU 内存层级、roofline、提速方法与 FlashAttention
  - [[03 AI & LLM/CS336/CS336 L6 · Kernel 与 Triton|CS336 L6 · Kernel 与 Triton]] — benchmark、profile，Triton 编程模型与融合 kernel
  - [[03 AI & LLM/CS336/CS336 L7 · 并行 I|CS336 L7 · 并行 I]] — 集体通信、GPU 互联带宽，以及数据 / 张量 / 流水线并行的最小实现与通信量
  - [[03 AI & LLM/CS336/CS336 L8 · 并行 II|CS336 L8 · 并行 II]] — ZeRO/FSDP、流水线调度、张量与序列并行、专家并行及其组合
  - [[03 AI & LLM/CS336/CS336 L9 · Scaling Laws I|CS336 L9 · Scaling Laws I]] — scaling law 拟合、critical batch、Chinchilla 推导
  - [[03 AI & LLM/CS336/CS336 L10 · 推理|CS336 L10 · 推理]] — 推理为何受带宽限制：KV cache、量化、投机采样、分页
  - [[03 AI & LLM/CS336/CS336 L11 · Scaling Laws II|CS336 L11 · Scaling Laws II]] — 超参数跨规模迁移：muP、WSD、学习率与 batch 拟合、优化器比较
  - [[03 AI & LLM/CS336/CS336 L12 · 评估|CS336 L12 · 评估]] — perplexity、考试、对话、agent、安全评估的做法与偏差，污染与有效性
  - [[03 AI & LLM/CS336/CS336 L13 · 数据 I|CS336 L13 · 数据 I]] — 预训练数据的来源、版权与 Common Crawl 过滤演进
  - [[03 AI & LLM/CS336/CS336 L14 · 数据 II|CS336 L14 · 数据 II]] — 数据转换、质量过滤、MinHash + LSH 去重、数据混合与合成后训练数据
  - [[03 AI & LLM/CS336/CS336 L15 · SFT 与 RLHF|CS336 L15 · SFT 与 RLHF]] — SFT 数据与风格、幻觉，奖励模型、PPO、DPO 推导与 RLHF 副作用
  - [[03 AI & LLM/CS336/CS336 L16 · RLVR|CS336 L16 · RLVR]] — 可验证奖励 RL：GRPO 组内归一化与偏差，R1 等配方
  - [[03 AI & LLM/CS336/CS336 L17 · 多模态|CS336 L17 · 多模态]] — CLIP、ViT、VLM 架构、VQ-VAE 图像 token 与扩散
  - [[03 AI & LLM/CS336/CS336 L18 · 全栈推理|CS336 L18 · 全栈推理]] — 推理服务：调度、PagedAttention、PD 分离、KV 复用、延迟
  - [[03 AI & LLM/CS336/CS336_2026_完整课程笔记|CS336 2026 课程总览]] — 从零构建 LM：分词、算力、架构、并行、推理、数据、后训练
- **概念速记**
  - [[03 AI & LLM/概念速记/FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell|FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell]] — online softmax 推导，FA1–FA4 各代针对的瓶颈与改动
  - [[03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention · 分块 + online softmax + 重计算]] — FlashAttention 用分块、online softmax、重计算省访存
  - [[03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory]] — GPU 的 SM、warp、各级内存容量带宽与 roofline
  - [[03 AI & LLM/概念速记/GQA 分组查询注意力 · 多个 Q 头查同一套 KV|GQA 分组查询注意力 · 多个 Q 头查同一套 KV]] — GQA 多个 Q 头共享 K/V：形状、写法与 KV cache 账本
  - [[03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型 · contiguous 与 view vs reshape]] — stride、contiguous，以及 view 与 reshape 何时复制
- **vLLM**
  - [[03 AI & LLM/vLLM/vLLM Semantic Router 项目理解|vLLM Semantic Router 项目理解]] — 按请求内容在多个 LLM 间选模型的路由层：流程、机制、评测与排错
  - [[03 AI & LLM/vLLM/vLLM小课堂（一）：如何在vLLM中接入一个模型|vLLM小课堂（一）：如何在vLLM中接入一个模型]] — vLLM 接入模型：config、并行层、load_weights、注册
  - [[03 AI & LLM/vLLM/vLLM小课堂（二）：大家一起来学DeepSeek-v4|vLLM小课堂（二）：大家一起来学DeepSeek-v4]] — DeepSeek-V4 结构（CSA/HCA、mHC、MoE、MTP）与推理
  - [[03 AI & LLM/vLLM/AI Infra新手答疑-vLLM从入门到精通|AI Infra新手答疑-vLLM从入门到精通]] — vLLM 的调度器、PagedAttention、连续批处理，及入门与贡献路径
- **生产级 RAG 与 Agentic 工作流深度解析**
  - [[03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/00 · 生产级 AI 架构全景图 (Architecture Overview)|生产级 AI 架构全景图 (Architecture Overview)]] — 生产级 RAG/Agent 的四道防线、请求主链路与意图路由
  - [[03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/01 · 文本切片与高级检索 (Chunking, Hybrid Search & Reranker)|文本切片与高级检索 (Chunking, Hybrid Search & Reranker)]] — chunk 取舍、BM25+向量混合检索、RRF 与重排
  - [[03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/02 · 多模态 RAG 与父子文档检索 (Multimodal RAG & Parent-Doc)|多模态 RAG 与父子文档检索 (Multimodal RAG & Parent-Doc)]] — 小块检索大块生成的父子文档机制，及表格、图片、PDF 的入库路线
  - [[03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/03 · 评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)|评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)]] — 检索指标、RAG Triad、RAGAS、LLM 评委偏差与 CI 门禁
  - [[03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/04 · 三层安全护栏与结构化输出 (Guardrails & Structured Outputs)|三层安全护栏与结构化输出 (Guardrails & Structured Outputs)]] — 三层护栏、Prompt Injection 纵深防御、结构化输出与约束解码机制
  - [[03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/05 · 状态机架构与链路追踪 (LangGraph, Observability & Timeout)|状态机架构与链路追踪 (LangGraph, Observability & Timeout)]] — LangGraph 状态机、超时重试幂等熔断、Trace/Span 链路追踪
- **MiniMind · 从零训练 LLM**
  - [[03 AI & LLM/MiniMind · 从零训练 LLM/视频稿 · MiniMind 从 0 到 1 · 第一季|MiniMind 从 0 到 1]] — 从分词到生成，逐模块手写 64M 的 MiniMind 并与官方代码对齐
- **动手学深度学习v2 · 李沐**
  - [[03 AI & LLM/动手学深度学习v2 · 李沐/00 · P1-P29 要点|P1-P29 要点]] — d2l 基础篇：张量操作、线代、线性回归、SGD、Softmax 回归与交叉熵
  - [[03 AI & LLM/动手学深度学习v2 · 李沐/04 · 矩阵计算与自动求导|矩阵计算与自动求导]] — 矩阵求导的形状规则、正反向自动微分与 PyTorch autograd
- [[03 AI & LLM/LLM 训练全链路学习清单 · 林恩推荐|LLM 训练全链路资源导读]] — 评测、SFT、GRPO 工具链，及在 Qwen2.5-0.5B 上的实测与踩坑
- **Karpathy**
  - [[03 AI & LLM/Karpathy/GPT-2 124M · 从 checkpoint 到分布式预训练|GPT-2 124M · 从 checkpoint 到分布式预训练]] — 31 章详解模型、训练、GPU 优化、DDP 与评测机制
