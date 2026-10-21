# 知识库地图（MECE）

规则：**每个概念只在「拥有」它的那一篇里展开讲**；其他篇需要时一句话 + `[[短名]]` 链接。
wikilink 一律用文件名短名（不带序号前缀和目录），如 `[[推理系统]]`。文件名 = `NN · 短名.md`，短名全库唯一，frontmatter 加 `aliases: [短名]`。
旧笔记路径在 `../rewrite/05 Learning/`（下文简写 R/），写作时把旧笔记当素材读，不要照抄结构。

## 00 学习路线（1）
| 文件 | 回答的问题 | 拥有 | 素材 |
|---|---|---|---|
| 00 学习路线/00 · 学习路线.md | 从零到 AI Infra 按什么顺序学、每门课对应哪几篇 | 课程清单与顺序、每门课的官网/视频/作业链接、学习方法、社区资源 | R/01 CS 基础/自学路线/00、99 及所有课程页的课程信息表；R/03/00 AI 方向总览；LLM 训练清单（只取资源链接） |

## 01 编程与工具（11）
| 文件 | 问题 | 拥有 | 素材 |
|---|---|---|---|
| 01 · 函数与环境模型 | 程序运行时名字是怎么找到值的？ | 表达式求值、赋值与绑定、环境图、frame、函数调用过程、纯/非纯函数、doctest | Composing Programs Ch1.1–1.6；R/自学路线/01 CS61A |
| 02 · 高阶函数与递归 | 怎么把"做法"本身当数据传来传去？ | 高阶函数、lambda、闭包、currying、装饰器的原理（语法糖层面）、递归、树递归、记忆化 | CP Ch1.6–1.7；CS61A |
| 03 · 数据抽象与对象 | 怎么用函数/类把数据的表示藏起来？ | 抽象屏障、序列与列表推导、可变性与 nonlocal、链表与树（CS61A 风格）、类/继承/多态、特殊方法 | CP Ch2；CS61A |
| 04 · 迭代器生成器与解释器 | for 循环背后发生了什么？一门语言是怎么跑起来的？ | 迭代器协议、生成器、yield、惰性求值、Scheme 子集、parse/eval/apply、尾递归 | CP Ch3–4；R/AI Infra 前置知识/02 |
| 05 · Python 对象模型 | 为什么改了 b 之后 a 也变了？ | 名字/对象/引用、可变与不可变、浅拷贝深拷贝、参数传递、上下文管理器(with)、装饰器的工程用法（functools.wraps 等） | R/AI Infra 01、03；Python 基础 01（只取调试读 traceback 部分） |
| 06 · Python 并发与性能 | 为什么多线程没变快？慢在哪？ | GIL、threading/multiprocessing/asyncio 选型、锁在 Python 里的用法、profiling（cProfile/py-spy/line_profiler）、先测量再优化 | R/AI Infra 04、05 |
| 07 · C++ 内存与所有权 | Python 背后的内存到底长什么样？ | 指针、连续内存、栈与堆、RAII、unique_ptr/shared_ptr、移动语义 | R/AI Infra 06、07 |
| 08 · 编译链接与 Python 扩展 | 一个 .cpp 怎么变成 Python 能 import 的模块？ | 预处理/编译/汇编/链接、静态与动态库、符号、CMake 最小项目、pybind11 | R/AI Infra 08、09、10 |
| 09 · Shell 与命令行环境 | 怎么让终端为你干活？ | shell 基础、管道与重定向、脚本、进程与信号**的命令行操作**（ps/kill/top/nohup/tmux）、ssh、dotfiles、环境变量 | R/课程笔记/Missing Semester（shell/环境/数据处理讲）；R/AI Infra 11 |
| 10 · Git 的数据模型 | Git 到底存了什么？ | blob/tree/commit、引用、分支与合并、rebase、远程、常用工作流、Conventional Commits | Missing Semester Git 讲；CS2113T Git 部分 |
| 11 · 调试测试与工程实践 | 代码坏了怎么找、怎么防止再坏？ | 读报错与 traceback、调试器、日志、单元测试与测试设计、assert/防御性编程、代码质量、构建与依赖管理、CI | Missing Semester 调试/元编程讲；CS2113T；Python 基础 01 |

## 02 数学（3）
| 01 · 线性代数 | 矩阵在"做"什么？ | 列视角、消元、四个子空间、正交与投影、特征值、SVD、与 ML 的联系 | R/自学路线/02 |
| 02 · 概率论 | 怎么对不确定性计算？ | 条件概率/贝叶斯、随机变量、期望方差、常见分布、大数定律与 CLT、MLE 的直觉 | R/自学路线/03 |
| 03 · 离散数学 | 怎么证明程序/算法是对的？ | 命题逻辑、归纳法、集合与函数、图论基础、计数、渐近记号的数学基础 | R/自学路线/04 |

## 03 算法（2）
| 01 · 数据结构 | 用什么结构存数据，操作才快？ | 数组/链表/栈/队列、哈希表、BST/平衡树、堆、并查集、图的表示、Java 视角的实现(CS61B) | R/自学路线/06 |
| 02 · 算法设计 | 怎么系统地想出一个高效算法？ | 复杂度分析、分治与主定理、排序下界、随机化、图算法（BFS/DFS/最短路/MST）、动态规划、贪心 | R/自学路线/05 |

## 04 计算机系统（10）
| 01 · 信息的表示 | 0 和 1 怎么表示整数、小数、文字？ | 二进制/十六进制、补码与溢出、IEEE 754 浮点（含 fp16/bf16 位布局）、字节序、Unicode/UTF-8 | CSAPP 笔记第 2 章；CS50；CrashCourse |
| 02 · 机器级程序 | 一行 C 代码在 CPU 上变成了什么？ | 汇编基础、寄存器、栈帧与调用约定、缓冲区溢出、CPU 组成（ALU/控制/流水线概念） | CSAPP 第 3、4 章；CrashCourse 硬件部分 |
| 03 · 内存层次与缓存 | 为什么同样的计算，换个循环顺序快 10 倍？ | 存储层次、局部性、cache 结构（组相联/行）、cache 友好代码、带宽 vs 延迟 | CSAPP 第 6 章 |
| 04 · 进程异常与信号 | 操作系统怎么让很多程序"同时"跑？ | 异常/中断/系统调用、进程、fork/exec/wait、上下文切换、信号的内核机制、xv6 的 trap | CSAPP 第 8 章；6.1810；R/AI Infra 11（机制部分） |
| 05 · 虚拟内存 | 每个进程怎么以为自己独占内存？ | 地址空间、页表与多级页表、TLB、缺页、COW、mmap、malloc 的实现思路 | CSAPP 第 9 章；6.1810 |
| 06 · 并发与同步 | 多个线程同时改一个变量会怎样？ | 线程、竞态、互斥锁、条件变量、信号量、死锁、原子操作与内存可见性、线程池 | CSAPP 第 12 章；6.1810；美团多线程文章 |
| 07 · 文件系统与 IO | 写进磁盘的字节怎么组织、怎么不丢？ | 文件描述符、Unix IO、inode、日志(journaling)、缓冲、xv6 文件系统 | CSAPP 第 10 章；6.1810 |
| 08 · 网络：从链路到 IP | 一个包怎么跨过半个地球？ | 分层模型、以太网/MAC/ARP、IP 与子网、路由、NAT、DNS | R/课程笔记/计算机网络；R/自学路线/09 CS144 |
| 09 · 网络：TCP 与应用层 | 不可靠的网络上怎么可靠地传数据？ | UDP、TCP 可靠传输/滑动窗口/重传/拥塞控制、握手挥手、socket 编程、HTTP/HTTPS/TLS | 同上 |
| 10 · 数据库系统 | 数据库怎么又快又不丢数据？ | 存储与页、buffer pool、B+ 树索引、查询执行与优化、事务 ACID、并发控制、恢复(WAL) | R/自学路线/15 |
| 11 · 分布式系统 | 很多台机器怎么像一台一样工作？ | 故障模型、MapReduce、RPC、复制、Raft、一致性模型、分片 | R/自学路线/14 |
（04 共 11 篇）

## 05 机器学习（3）
| 01 · 从线性回归到神经网络 | 机器怎么从数据里"学"？ | 损失函数、梯度下降、线性/逻辑回归、softmax 与交叉熵、MLP、反向传播与计算图、autograd、过拟合与正则化 | R/自学路线/10 Andrew Ng；李沐 00、04 |
| 02 · 训练深度网络与 CNN | 网络深了为什么难训，怎么办？ | 初始化、BatchNorm/LayerNorm 起源、残差、优化器 SGD→Adam（AdamW 的细节归 LLM 训练）、卷积/池化、经典 CNN、数据增强 | R/自学路线/11 CS231n；李沐 00 |
| 03 · 序列模型与注意力的起源 | 怎么处理一段话这样的序列？ | 词向量 word2vec、RNN/LSTM、seq2seq、注意力机制的起源（Bahdanau）、语言模型与困惑度 | R/自学路线/12 CS224n |

## 06 大语言模型（13）
| 01 · 分词 | 文本怎么变成模型能吃的数字？ | 字节/字符/词级、BPE 训练与编码、tokenizer 的坑 | CS336 L1；CS336 A1；Karpathy；MiniMind |
| 02 · Transformer 架构 | 一个 GPT 到底由哪些零件组成？ | self-attention、多头、因果 mask、位置编码 RoPE、FFN/SwiGLU、RMSNorm 与 pre-norm、残差流、从零写 GPT（Karpathy nanoGPT 风格）、超参数选择 | CS336 L3、A1；Karpathy；MiniMind |
| 03 · 注意力变体与 MoE | 怎么让注意力更省、模型更大却不更贵？ | MQA/GQA、MLA、稀疏/线性注意力、滑动窗口、MoE 路由与负载均衡、DeepSeek 系列（只写可核实的） | CS336 L4；概念速记 GQA；vLLM 小课堂二 |
| 04 · 资源核算与 Scaling Laws | 训练一个模型要多少算力、该多大？ | FLOPs 核算（6ND）、显存核算、算术强度、PyTorch 张量内存模型(view/contiguous)、scaling law、Chinchilla、μP | CS336 L2、L9、L11；概念速记 PyTorch 张量 |
| 05 · GPU 与 Kernel | GPU 为什么快，怎么写快的 kernel？ | SM/warp/HBM/shared memory、roofline、kernel fusion、Triton、TPU 对比、CUDA 软件栈 | CS336 L5、L6；概念速记 GPU；R/AI Infra 12 |
| 06 · FlashAttention | 注意力为什么被内存卡住，怎么解？ | online softmax、分块、重计算、FA1→FA4 | 概念速记 FA×2；CS336 L5/L6 相关段 |
| 07 · 并行训练 | 一张卡放不下怎么办？ | 集合通信、DP/ZeRO/FSDP、TP、PP、SP/CP、EP、混合精度训练、AdamW 细节、训练循环与 checkpoint | CS336 L7、L8；A1 |
| 08 · 预训练数据 | 训练数据从哪来、怎么洗？ | Common Crawl、过滤、去重、质量分类器、数据配比 | CS336 L13、L14 |
| 09 · 后训练 | 怎么把"续写机"变成助手？ | SFT、RLHF(PPO)、奖励模型、DPO、RLVR/GRPO | CS336 L15、L16；MiniMind |
| 10 · 评估 | 怎么知道模型好不好？ | 困惑度、benchmark、污染、LLM-as-judge、人工评估 | CS336 L12 |
| 11 · 推理系统 | 为什么生成慢，推理引擎怎么让它变快？ | prefill/decode、KV cache、带宽瓶颈、量化、投机采样、PagedAttention、continuous batching、vLLM 架构与接入模型、全栈推理 | CS336 L10、L18；vLLM 答疑、小课堂一 |
| 12 · 多模态 | 模型怎么看图？ | ViT、CLIP、VLM 架构 | CS336 L17 |
| 13 · RAG 与 Agent | 怎么让模型用上外部知识和工具？ | 切片、混合检索、rerank、多模态 RAG、评估、护栏、结构化输出、状态机 agent、可观测性 | R/03/生产级 RAG 00–05 |

## 不发布（素材已并入）
Python 基础 00–03、CrashCourse、CS50、MiniMind 视频稿、CS336 A1、LLM 训练清单、vLLM Semantic Router、DeepSeek-V4 分享（只取可核实部分）、所有课程页与 CS336 单讲页（并入上表）。
