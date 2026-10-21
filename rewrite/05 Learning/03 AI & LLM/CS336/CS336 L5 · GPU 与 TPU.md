---
title: CS336 L5 · GPU 与 TPU
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 5
description: GPU 内存层级、roofline、提速方法与 FlashAttention
source: B 站 BV1msTD6CE6j P5（cid 39690438196）+ 官方 lecture_05.pdf
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - GPU
  - AI-Infra
  - 学习笔记
---

# CS336 L5 · GPU 与 TPU

> **前置知识**：算术强度、memory-bound / compute-bound 与 roofline，见 [[05 Learning/03 AI & LLM/CS336/CS336 L2 · PyTorch 与资源核算|L2]]；计算机存储层次（cache、DRAM）的基本概念，可参考 [[05 Learning/01 CS 基础/课程笔记/CSAPP_完整课程笔记|CSAPP]]。Triton 实操见 [[05 Learning/03 AI & LLM/CS336/CS336 L6 · Kernel 与 Triton|L6]]，多卡互联见 [[05 Learning/03 AI & LLM/CS336/CS336 L7 · 并行 I|L7]]。

> 视频：[B 站 P5](https://www.bilibili.com/video/BV1msTD6CE6j?p=5) · 官方课件：[lecture_05.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L4 · 注意力替代方案与 MoE]] · 下一讲：[[CS336 L6 · Kernel 与 Triton]]

> [!abstract] 要点
> - GPU 由很多 SM 组成，warp = 32 线程；内存从快到慢是寄存器 → shared memory / L1 → L2 → HBM，算力增长远快于带宽
> - 带宽层级 SRAM ~20 TB/s > HBM ~3.35 TB/s > NVLink > PCIe > InfiniBand；HBM 靠 3D 堆叠 + TSV + 硅中介层做出超宽位宽
> - 六个方法：避免 control divergence、低精度、算子融合、重计算、合并访存、tiling（最重要）
> - 转置比拷贝慢是因为写端 32 字节事务只用 4 字节（12.5%），用 shared memory 转手 + `tile[32][33]` 避开 bank conflict
> - matmul 吞吐波动来自算术强度、整除对齐和 wave quantization；FlashAttention = tiling + online softmax + fusion + 反向重算，HBM 读写降约 9 倍

## 0. 三道题

### 题 1：A100 上 1792×1792 的方阵乘法，把边长加 1 变成 1793，吞吐量为什么突然掉很多？

这叫 wave quantization。matmul 按 tile 切成很多块，每块交给一个 SM 算。

```
tile 大小 = 256 × 128，A100 有 108 个 SM
N = 1792：tile 数 = (1792/256) × (1792/128) = 7 × 14 = 98      ≤ 108 → 一轮算完
N = 1793：tile 数 = ⌈1793/256⌉ × ⌈1793/128⌉ = 8 × 15 = 120     > 108 → 要两轮
第 1 轮：108 个 tile 同时算
第 2 轮：剩 120 − 108 = 12 个 tile，只用 12 个 SM，其余 96 个 SM 空等
```

计算量只多了一点点，时间却接近多了一整轮。

### 题 2：N×N 矩阵乘法，用 T×T 的 tile，全局内存（HBM）的读取次数少多少？

```
不分块：每个输入元素从全局内存读 N 次
分块：  每个输入元素从全局内存读 N/T 次，在 shared memory 里读 T 次
减少倍数 = N / (N/T) = T
例：N = 4096，T = 128 → 每个元素从 HBM 读的次数从 4096 降到 4096/128 = 32
```

### 题 3：FlashAttention 的 FLOPs 比标准 attention 还多，为什么更快？

课件第 50 页的数据（GPT-2 上的 attention）：

| | 标准 attention | FlashAttention |
| --- | --- | --- |
| GFLOPs | 66.6 | 75.2（多了约 13%） |
| HBM 读写（GB） | 40.3 | 4.4（约 1/9） |
| 运行时间（ms） | 41.7 | 7.3（约 1/5.7） |

attention 里 softmax、mask、dropout 这些步骤都是 memory-bound，时间花在读写 HBM 上。FlashAttention 用 tiling 和 recomputation，把中间的 N×N 矩阵留在 SRAM 里，HBM 读写降到原来的约 1/9，所以多算一些也更快。

---

## 1. 算力从哪来

要解决的问题：语言模型的效果随算力稳定提升（Kaplan scaling laws），算力增长靠什么？

- 1980 到 2000 年代靠 Dennard scaling：晶体管变小，时钟频率变高，单线程变快。这条路已经走到头：晶体管数量还在涨，但频率和单线程性能不再明显提高
- 之后靠并行扩展。Bill Dally（NVIDIA）在 HotChips 的演讲：单芯片推理性能 10 年涨了 1000 倍以上。分来源：数值表示（FP32 → FP16 → Int8，以及 TF32、BF16）约 16 倍，复杂指令（DP4、HMMA、IMMA）约 12.5 倍，制程（28nm → 5nm）约 2.5 倍，稀疏约 2 倍。图上的 Int8 TOPS：K20X 3.94 → M40 6.84 → P100 21.2 → V100 125 → A100 1248 → H100 4000。V100 开始有 tensor core，A100 加了 structured sparsity，H100 有 FP8 Transformer Engine。课件结论：没有 GPU 的扩展，就没有 LLM 的扩展。

---

## 2. GPU 的硬件结构

**CPU 和 GPU 的区别**

| | CPU | GPU |
| --- | --- | --- |
| 优化目标 | 延迟：每个线程尽快完成 | 吞吐量：单位时间处理的总数据量 |
| 线程 | 少量、快速的线程 | 大量线程 |
| 芯片面积 | 大块给控制单元和缓存，支持复杂分支 | 大量小的计算单元（ALU），对分支的支持少得多 |

**计算单元**：GPU 由很多个 **SM**（streaming multiprocessor）组成，每个 SM 独立执行 block（任务），可以把它看成一个核；每个 SM 里有很多 **SP**（streaming processor），并行执行线程。课件的图是 GA100 完整芯片，有 128 个 SM；实际出货的 A100 开了 108 个（第 48 页用的是 108）。

**内存：离 SM 越近越快**。L1 cache 和 shared memory 在 SM 内部；L2 cache 在芯片上（on die）；全局内存（global memory，也就是 HBM / DRAM）是 GPU 旁边的内存芯片，说 H200 有 144GB 显存指的就是它。课件第 10 页的访问延迟表：

| 内存类型 | 延迟（时钟周期） |
| --- | --- |
| 全局内存 | 290 |
| L2 cache | 200 |
| L1 cache | 33 |
| Shared memory（读 / 写） | 23 / 19 |

SRAM（shared memory 和 cache）比 DRAM 贵约 100 倍，快约 8 倍。所以芯片只能配少量 SRAM，要靠内存层级（memory hierarchy）来用好它。L1 cache 和 shared memory 的区别：cache 由硬件自动存最近访问过的数据，程序控制不了；shared memory 是可编程的，代码自己决定往里放什么、从里面取什么。

**H100 SXM 各层的容量**（NVIDIA 白皮书）：

| 层级 | 位置 | 容量 | 谁来管 |
| --- | --- | --- | --- |
| 寄存器 | 每个 SM | 256 KB（64K 个 32 位寄存器），每线程最多 255 个 | 编译器 |
| L1 / shared memory | 每个 SM | 合计 256 KB，shared 最多可配 228 KB | L1 硬件管，shared 程序管 |
| L2 cache | 全芯片共享 | 50 MB | 硬件 |
| HBM3 | 芯片旁 | 80 GB | 程序（`cudaMalloc`） |

132 个 SM × 256 KB ≈ 33 MB 片上 SRAM，而一个 4096×4096 的 bf16 矩阵就有 32 MB，所以大张量只能放在 HBM，每次搬一小块进 SM。

**课堂问答**

- V100 之前的 GPU 有没有专门的 matmul 单元：没有。那时靠大量 SM 和 ALU 获得吞吐量，V100 加的专用 matmul 电路（tensor core）改变了局面。
- L2 比 L1 慢只是因为物理距离远吗：L1 和 L2 都是 SRAM，差别主要来自物理距离和互连方式，这不是必然的。TPU 上和 L2 对应的那层内存就更快，是芯片设计上的不同取舍。
- 如果算力和内存的差距继续拉大，芯片会怎么变：推理上已经出现 prefill / decode 分离，matmul 很重的 prefill 放在一类芯片上，受内存带宽限制的 decode 放在另一类芯片上。有的中国开源模型还把 attention 层和 MLP 层分到不同加速器上。推理比训练更依赖内存，这个趋势在推理上最明显。
- 为什么不整块芯片都用 SRAM：Groq 就用了大量 SRAM，对推理这类特定任务很有效。但大多数加速器还是用层级结构。SRAM 贵的原因有三个：造价高；要靠近计算单元，信号布线难；SRAM 要持续供电才能保持数据，耗电多。

### 带宽层级（所有优化的参照系）

| 层级 | 典型带宽 | 容量 |
|---|---|---|
| 片上 SRAM（shared memory） | ~20,000 GB/s | 每 SM 几十到上百 KB |
| HBM（显存） | ~3,350 GB/s（H100） | 80–192 GB |
| NVLink | ~900 GB/s | 卡间 |
| PCIe | ~128 GB/s | 主机 ↔ 卡 |
| InfiniBand | ~50 GB/s | 节点间 |

后面所有手段都是围绕第二行展开：访存合并让每次从 HBM 取回的字节别浪费；kernel fusion 减少往返 HBM 的趟数；FlashAttention 把中间结果关在 SRAM 里；KV cache 压缩和低精度量化省 HBM 容量与带宽。

### HBM 是什么

HBM = High Bandwidth Memory，就是显存，一种具体的封装技术而非抽象概念。

传统 GDDR 把内存颗粒平铺在 PCB 上围着 GPU，带宽 = 位宽 × 频率，而位宽受引脚数限制（一般到 384 位就很难再宽），只能拼频率，功耗发热随之爆炸。HBM 改成竖着堆：

```text
 ┌──────┐ ┌──────┐
 │ DRAM │ │ DRAM │   8~12 层 3D 堆叠
 │ DRAM │ │ DRAM │   TSV（硅通孔）垂直打通
 └──┬───┘ └───┬──┘
┌───┴─────────┴───┐
│    GPU 核心 Die  │
├──────────────────┤
│ 硅中介层 Interposer│
└──────────────────┘
```

三个关键点：

1. **3D 堆叠 + TSV**：同样占地面积，容量是平铺的十几倍。
2. **硅中介层**：HBM 和 GPU 同坐一块硅片，走线做到微米级，密度远超 PCB。
3. **超宽位宽**：距离短、走线密，因此可以做到 1024 位/堆栈（GDDR 约 32 位/颗粒）。H100 有 5–6 个堆栈，总位宽 5120 位以上。位宽极宽后频率反而可以放低，每字节功耗低于 GDDR。

| 代次 | 单堆栈带宽 | 典型产品 |
|---|---|---|
| HBM2 | ~256 GB/s | V100 |
| HBM2e | ~460 GB/s | A100（80GB, 2 TB/s） |
| HBM3 | ~800 GB/s | H100（80GB, 3.35 TB/s） |
| HBM3e | ~1.2 TB/s | H200 / B200 |

全球只有 SK 海力士、三星、美光三家能做，加上台积电 CoWoS 封装产能，构成 AI 算力的实际瓶颈——不是 GPU 产能不够，是 HBM 和封装不够。

HBM 的地位：快到离谱，但相对算力仍然太慢；大到 80GB，但相对模型仍然太小。

### 对照：砍参数表的哪一行，决定伤哪种场景

- **H20**：算力被砍到 H100 的约六分之一，但保留 96GB HBM3 和完整带宽。推理 decode 阶段是 memory-bound、arithmetic intensity 只有个位数，瓶颈在 HBM 带宽而非算力，所以实测表现远好于算力数字的难看程度。
- **A800**：砍的是 NVLink（第三行），对单卡毫无影响，但多卡 tensor parallel 受伤。

所以看卡不能只看算力那一个数字，要先问目标负载卡在带宽层级的哪一行。

---

## 3. 执行模型与内存模型

要解决的问题：写 GPU 程序时，线程是怎么被组织和调度的，每个线程能访问哪些内存。

**执行模型的三个概念**

| 概念 | 是什么 | 为什么重要 |
| --- | --- | --- |
| Thread（线程） | 并行做事的最小单位。所有线程执行相同的指令，只是输入不同（SIMT） | 编程简单，但分支代价大（见第 6 节） |
| Block（块） | 一组线程。一个 block 保证在一个 SM 上运行，有自己的 shared memory | block 内的线程能共享数据，tiling 靠这个 |
| Warp | 连续编号的 32 个线程，总是一起执行 | GPU 的调度单位，减少调度开销；访存也是 32 个线程一起发 |

**内存模型**：每个线程能访问自己的寄存器（最快，存数组起止地址这类小数据）和所在 block 的 shared memory；跨 block 传数据只能读写全局内存，很慢；放不下的数据还可以放到主机内存（CPU 内存）。一旦出了 shared memory，性能明显下降，所以这一讲的核心策略是把计算组织成 block，减少全局内存的读取次数。

---

## 4. TPU：和 GPU 结构相似

要解决的问题：TPU 和 GPU 的设计有什么相同、什么不同，这一讲的方法能不能用到 TPU 上。

两者的核心结构一样：轻量的控制单元、快的（大的）matmul 单元、快的片上内存，外加一块慢的 HBM。讲师的解释：快速做 matmul、合理安排内存的办法就那么几种，所以不同团队设计出来的结构很接近。TPU TensorCore 的组成：Scalar Unit 类似 CPU，给 VPU 和 MXU 分发指令；VPU（Vector Unit）做逐元素操作（例如激活函数），把数据送进 MXU；MXU（Matrix Multiply Unit）做 matmul，决定芯片的 FLOP/s；HBM 存权重、激活值、优化器状态和新的 batch 数据。

GPU 概念到 TPU 的对应（来自 [How to Scale Your Model · GPUs](https://jax-ml.github.io/scaling-book/gpus/)）：

| GPU | TPU | H100 数量 | TPU v5p 数量 |
| --- | --- | --- | --- |
| SM | Tensor Core | 132 | 2 |
| Warp Scheduler | VPU slots | 528 | 8 |
| SMEM（L1 cache） | VMEM | 32MB | 128MB |
| Registers | Vector Registers | 32MB | 256kB |
| Tensor Core | MXU | 528 | 8 |

**名字容易混**：TPU 把类似 SM 的处理器叫 Tensor Core；GPU 把 matmul 单元叫 Tensor Core。要看上下文分辨。

**区别**：GPU 用很多个小的 matmul 单元，更灵活；TPU 用少数几个大的，只擅长大 matmul。讲师的例子：他在 TPU 上做 batch size 实验，降到 64 就停了，因为 TPU 的 matmul 单元不接受小于 64 的维度。TPU 没有 warp，只有 block，这影响 matmul 和非 matmul 操作之间的取舍。最大的差别在芯片之间怎么联网，并行那一讲再讲。单个芯片上两者都依赖快慢内存的层级、都有 matmul 单元，所以这一讲的方法在 GPU 和 TPU 上都适用。

---

## 5. matmul 硬件和内存墙

要解决的问题：为什么现在的架构离不开 matmul，为什么内存成了瓶颈。

**GPU 模型的优点**：加 SM 就能提高吞吐量（前提是内存带宽跟得上）；SIMT 编程相对简单，写一份指令在所有输入上运行；线程很轻量，某个 block 卡住时调度器马上切到另一个 block。

**matmul 有专门的硬件**：早期人们用图形着色器（programmable shader）变通实现 matmul。V100 开始有 tensor core，之后 matmul 的 FLOP/s 比其他浮点运算快 10 倍以上（课件第 17 页，H100 上 matmul 约 1000 TFLOP/s，非 matmul 约 60 TFLOP/s）。所以想靠算力扩展的架构，必须以 matmul 为主。

**算力涨得比内存快**（课件第 18 页，20 年的数据）

| 指标 | 20 年增长 | 每 2 年 |
| --- | --- | --- |
| 硬件 FLOP/s | 60000 倍 | 3.0 倍 |
| DRAM 带宽 | 100 倍 | 1.6 倍 |
| 互连带宽（PCIe、NVLink） | 30 倍 | 1.4 倍 |

早期算力和内存速度差不多，不用太在意内存。现在差距越来越大，数据送不到计算单元，计算单元就闲着。这一讲大部分优化都是在减少内存访问。

```quiz
单选：设想一种新架构，总 FLOPs 和 Transformer 一样，但主要由逐元素运算而不是 matmul 组成。在 H100 上它大概率会怎样？
- [ ] 一样快，因为 FLOPs 相同
- [ ] 更快，因为逐元素运算比 matmul 简单
- [x] 明显更慢：非 matmul 运算的峰值只有约 60 TFLOP/s，而且这类运算通常是 memory-bound
- [ ] 更快，因为逐元素运算不需要 tensor core，能用上更多 SM
> H100 上 matmul 有 tensor core，约 1000 TFLOP/s，非 matmul 约 60 TFLOP/s，差 10 倍以上；逐元素运算每读一个数只做很少的计算，还会卡在内存带宽上。所以「想靠算力扩展的架构必须以 matmul 为主」。
> FLOPs 相同不代表时间相同，关键是这些 FLOPs 能不能跑在快的硬件路径上、算术强度够不够高；运算「简单」不会让它更快，反而让它更 memory-bound。
```

---

## 6. Roofline 和六个方法

要解决的问题：课件第 20 页的方阵 matmul 吞吐量图上有很多奇怪的波动，要能解释它们，并知道怎么让代码跑到曲线顶部。

**Roofline 模型**（L2 讲过）：x 轴是算术强度（FLOPs / 字节），y 轴是吞吐量。斜线部分是 memory-bound，吞吐量受内存带宽限制；平的部分是 compute-bound，计算单元已经满了。目标是待在平的部分，办法是提高算术强度：每读一次内存，做足够多的计算。

```
可达到的 FLOP/s = min( 峰值 FLOP/s,  算术强度 × 内存带宽 )
拐点（ridge point）= 峰值 FLOP/s / 内存带宽
```

H100 SXM：bf16 稠密峰值 989 TFLOP/s，HBM 3.35 TB/s → 拐点 ≈ 295 FLOP/字节。

| 操作（bf16） | 算术强度 | 可达到的 FLOP/s | 瓶颈 |
| --- | --- | --- | --- |
| ReLU | 0.25 | `0.25 × 3.35e12 ≈ 0.84` TFLOP/s | 带宽 |
| LayerNorm | 约 3.5 | 约 12 TFLOP/s | 带宽 |
| 4096³ matmul | `2·4096³ / (3 × 4096² × 2) ≈ 1365` | 989 TFLOP/s（封顶） | 算力 |

memory-bound 的操作想变快，只能减少字节数（低精度、融合、重算）或增加每字节的计算（tiling）；compute-bound 的操作再省内存也没用，只能换更快的计算路径（tensor core、更低精度）。

```quiz
单选：H100 上一个 bf16 操作的算术强度是 30 FLOP/字节。把它从 bf16 改成 fp8（数据字节减半、FLOPs 不变），按 roofline 模型它能快多少？
- [ ] 不会变快，因为 FLOPs 没变
- [x] 约 2 倍，因为它是 memory-bound，强度翻倍到 60 仍低于拐点
- [ ] 约 4 倍，因为 fp8 的峰值算力是 bf16 的 2 倍，字节又少一半
- [ ] 约 10 倍，因为 30 离拐点 295 差了约 10 倍
> 强度 30 远低于拐点 295，可达到的 FLOP/s = 强度 × 带宽。字节减半，强度从 30 变成 60，仍在斜线段，所以速度约翻倍。
> FLOPs 不变不代表时间不变，memory-bound 时时间由字节数决定；峰值算力翻倍只对 compute-bound 的操作有用，这里根本碰不到峰值；离拐点的距离说明的是还有多少提升空间，不是一次改动能拿到的倍数。
```

六个方法（课件第 22 页）：control divergence（和内存无关）、低精度计算、算子融合、重计算、合并访存、分块（tiling）。

### 6.1 Control divergence

问题：一个 warp 里的 32 个线程必须执行同一条指令，遇到 `if` 怎么办。

```
if (threadIdx.x < 4) { A; B; } else { X; Y; }   Z;

时间 1-2：threadIdx < 4 的线程执行 A、B，其余线程等待
时间 3-4：其余线程执行 X、Y，threadIdx < 4 的线程等待
时间 5：  所有线程一起执行 Z
```

两个分支都要走一遍，每一步都有一部分线程空等。所以 GPU 代码里写 ReLU 这类操作，常用乘以 0 或 mask 代替 `if`。

```quiz
单选：把上面的条件改成 `if (threadIdx.x == 0) { A; B; } else { X; Y; }`，即一个 warp 里只有 1 个线程走 if 分支。这个 warp 执行完 A、B / X、Y 和 Z 大约要几个时间步？
- [ ] 3 步：只有 1 个线程走 if，影响可以忽略
- [x] 5 步：两个分支仍要先后各走一遍，再一起执行 Z
- [ ] 2 步：两个分支可以同时执行
- [ ] 33 步：每个线程单独执行一遍
> warp 里 32 个线程必须执行同一条指令。只要有线程走了另一个分支，两个分支就都得按顺序执行：先 A、B（31 个线程等），再 X、Y（1 个线程等），最后一起执行 Z，共 5 步。
> 走 if 的线程再少，代价也不会变小，这就是 control divergence；同一个 warp 不能同时执行两条不同指令；也不会退化成逐线程执行，没走当前分支的线程只是被 mask 掉。
```

---

## 7. 低精度计算

要解决的问题：位数少，要搬的字节就少，算术强度就高。

**ReLU 的例子**（长度为 n 的向量，`x = max(0, x)`）：

```
fp32：读 1 次 + 写 1 次，每次 4 字节 → 8 字节；1 次比较 = 1 FLOP → 8 字节 / FLOP
fp16：读 1 次 + 写 1 次，每次 2 字节 → 4 字节；1 FLOP             → 4 字节 / FLOP
```

字节 / FLOP 是算术强度的倒数，这个数减半，算术强度就翻倍。低精度加速有两个来源：memory-bound 操作靠字节变少；compute-bound 的 matmul 靠 tensor core 对低精度的专用路径，H100 上 fp8 峰值是 bf16 的 2 倍，bf16 是 tf32 的 2 倍。Tensor core 用混合精度：输入 16 位，乘积用全精度算，用 fp32 累加器累加，输出 fp32。哪些操作能用低精度（课件第 26 页）：

| 类别 | 操作 |
| --- | --- |
| 可以用 16 位存储（FP16 / BF16） | matmul；大多数逐元素操作（relu、tanh、add、sub、mul） |
| 需要更高精度（FP32 / FP16） | 小值加到大的累加和上（会有舍入误差）；归约操作（sum、softmax、normalization） |
| 需要更大范围（FP32 / BF16） | 输出远大于输入的逐元素操作（exp、log、pow）；loss 函数 |

难点在于决定每个操作用什么格式。低精度训练走到今天花了好几年，大多是一点点做实验，确定哪些操作能降精度、怎么降、怎么保持训练稳定。

```quiz
多选：按本节的表，混合精度训练里哪些操作应该用 FP32（或至少更高精度 / 更大范围的格式）？
- [x] softmax 和 normalization 这类归约操作
- [ ] matmul 的输入
- [x] `exp`、`log` 这类输出可能远大于输入的操作
- [x] loss 函数
- [ ] ReLU、add 这类大多数逐元素操作
> 归约要把很多小值加到大的累加和上，精度不够会有舍入误差；`exp`、`log` 和 loss 的输出范围可能很大，需要更大的范围。
> matmul 恰恰是最该用 16 位的地方：tensor core 输入 16 位、内部用 fp32 累加，结果精度有保障；ReLU、add 这类逐元素操作用 16 位存储也没问题，而且字节减半、算术强度翻倍。
```

### FP8 和 MXFP8

FP8 没有统一格式：E4M3（4 位指数、3 位尾数，精度更高）和 E5M2（范围更大）用在不同地方。普通 FP8 训练给整个矩阵配一个 FP32 缩放因子，因为只有 4 位指数，不缩放很快会上溢或下溢。但一个矩阵里不同位置的数值大小可能差很多，一个缩放因子不够。**MXFP8**（Blackwell）：每 32 个元素一个缩放因子，缩放因子本身是 FP8（E8M0，只有指数位，都是 2 的幂）。缩放因子多了，数据就用尾数位更多的 E4M3。

**MXFP8 带来的新问题：转置**。缩放因子按行方向的 32 个元素分组，转置后分组方向变了，要重新量化。实际做法是每个量化矩阵存两份，一份原矩阵、一份转置后单独量化的矩阵。MXFP8 训练的实际做法（arXiv 2506.08027，2025）：只有 Q、K、V、Projection、FC1、FC2 这些 matmul 用 MXFP8，LayerNorm、softmax、两个 BMM 保持 BF16。前向（FPROP）把权重和激活值从 BF16 量化成 MXFP8；反向的 DGRAD、WGRAD 用转置后再量化的副本，WGRAD 输出 FP32 给优化器更新 master weights。

### MXFP4

所有能表示的值：0、±0.5、±1、±1.5、±2、±3、±4、±6。两种 4 位格式的区别在缩放因子：NVIDIA 的 NVFP4 是每 16 个值一个 E4M3 缩放因子（L2 讲过），OCP 标准的 MXFP4 是每 32 个值一个 E8M0 缩放因子（只能是 2 的幂，更粗）。课件这页写的「16 个值 + E4M3」其实是 NVFP4 的规格。FP4 训练刚起步：讲师认为下一代模型可能会用，NVIDIA 的 Nemotron 3 Super 已经用 NVFP4 做了预训练。

**课堂问答**

- 为什么第一层和最后一层难量化：讲师对第一层没有直觉。最后一层对 loss 影响最直接，量化它容易同时出现训练不稳定和 loss 大幅上升。
- 量化只能用在 matmul 上吗：任何张量都能量化，例如激活值。但收益主要在 matmul，因为量化后 matmul 的吞吐量提升很大；其他操作量化的开销可能不值得。
- 缩放因子要训练吗：这是各个库的实现选择。可以扫一遍取最大最小值，也可以用历史统计量算缩放因子，谈不上训练。
- structured sparsity 有没有用：有很多研究（例如 Chris Ré 做的各种结构化矩阵）。计算效率的收益和表达能力的损失相互抵消，实际效果不一定好。
- 能不能先全精度训练再量化：前沿做法是把一部分量化感知训练（quantization-aware training）和训练后量化结合起来。有专门的量化 scaling law 论文研究这里的取舍，行业里也还在研究。

---

## 8. 算子融合（operator fusion）

要解决的问题：连续做好几个操作，每个操作都从 HBM 读、再写回 HBM，内存带宽成了瓶颈。

**例子：`sin²x + cos²x`**

```
不融合：sin(x)、cos(x)、sin²、cos²、相加，5 个 CUDA kernel，每个都从 HBM 读、再写回 HBM
融合：  1 个 kernel，从 HBM 读一次 x，在 SM 内算完 5 步，写回一次结果
```

这种逐元素操作的简单融合，编译器能自动做（`torch.compile`、JAX 的编译器）。复杂的融合有时要自己写 kernel（下一讲 Triton）。

```quiz
单选：`sin²x + cos²x` 不融合时是 5 个 kernel（sin、cos、平方、平方、相加）。按「每个 kernel 读输入、写输出都走 HBM」来数，不融合和融合后各要读写多少个长度为 n 的张量？
- [ ] 不融合 5 个，融合 1 个
- [ ] 不融合 10 个，融合 2 个
- [x] 不融合 11 个，融合 2 个
- [ ] 两者一样，融合只是减少了 kernel 启动次数
> 不融合：sin 读 x 写 s（2），cos 读 x 写 c（2），两次平方各读 1 写 1（4），相加读 2 写 1（3），共 11 个；融合后只读一次 x、写一次结果，共 2 个。这类逐元素运算是 memory-bound，HBM 读写少了约 5 倍，速度也接近快这么多。
> 5 和 1 数的是 kernel 个数，不是读写量；10 是漏掉了相加那一步要读两个输入；融合的主要收益正是少走 HBM，不只是少启动 kernel。
```

---

## 9. 重计算（recomputation）

要解决的问题：反向传播要用前向存下的激活值，存和读激活值本身就要访问内存。

**例子：3 个 sigmoid 叠在一起**

```
原做法（存激活值）：
  前向：读 x（1 次读）；写 s2、s1、out（3 次写）
  反向：读 s2、s1、dout（3 次读）；写 dx（1 次写）
  合计 8 次内存读写，算术强度很低

重计算（不存激活值）：
  前向：读 x（1 次读）；写 out（1 次写）
  反向：读 x、dout（2 次读），在 SM 内重新算出 s1、s2；写 dx（1 次写）
  合计 5 次内存读写
```

内存访问降到原来的 5/8，代价是多算一遍 sigmoid。当算力有富余、内存访问很贵时，重算反而更快。这和 L2 讲的 activation checkpointing 是同一个思路，L2 用它省内存容量，这里用它省内存访问。

---

## 10. 合并访存（memory coalescing）

要解决的问题：同样的数据量，读的顺序不同，速度可以差很多。

**DRAM 按 burst 读取**：地址空间被分成一段一段的 burst section。访问一个地址时，同一段里的其他地址也一起送过来。课件的简化例子是 16 字节地址、每段 4 字节；实际每段 128 字节或更多。原因是 DRAM 把一整行复制到 sense amplifier 很慢，复制完之后读这一行里的多个元素就便宜了。**合并**：一个 warp 的线程同时执行读指令，如果它们访问的地址都在同一个 burst section 里，只需要一次 DRAM 请求。

**矩阵上的例子**（行主序，4×4 矩阵）

```
内存里的顺序：M00 M01 M02 M03 | M10 M11 M12 M13 | M20 ... | M30 ...   （每一行正好是一个 burst section）

写法 A：每个线程负责一行，沿行往右走
  第 1 步：T0 读 M00，T1 读 M10，T2 读 M20，T3 读 M30   → 落在 4 个不同的 section → 4 次请求，不合并

写法 B：每个线程负责一列，沿列往下走
  第 1 步：T0 读 M00，T1 读 M01，T2 读 M02，T3 读 M03   → 同一个 section → 1 次请求，合并
```

课件的记法：行主序矩阵里，沿着行移动的线程访存不合并。关键是同一时刻 warp 里相邻线程读的地址是否相邻，不看单个线程自己往哪走。

### Case study：为什么转置比拷贝慢

转置的计算量是 0，能调的只有数据怎么搬，是最纯粹的 memory-bound 例子。

两个 kernel 长得几乎一样，都是读一个写一个，寄存器用量相同：

```python
out[row][col] = in[row][col]   # 拷贝
out[col][row] = in[row][col]   # 转置
```

**不是距离问题**：DRAM 没有磁头移动，地址远近对延迟几乎没影响，而且两者读写的总量完全一样。

**不是暂存问题**：朴素转置一行搞定，不需要任何暂存。暂存恰恰是转置的解药，见下。

真正的原因在 warp：同一个 warp 的 32 个线程同时发访存请求，硬件要看这 32 个地址落在多少个内存段里。

- 拷贝：`row` 固定、`col = 0..31`，读端和写端都是连续 32 个元素。
- 转置：读端不变仍然连续；写端 `col` 变成行号，32 个线程写 32 个不同的行。矩阵宽 4096 时，这 32 个地址彼此相隔 4096 个元素，各自落在独立的内存段。

内存事务的最小单位是 32 字节。写 1 个 float（4 字节），硬件也要处理整整 32 字节：

| | 单次事务搬运 | 其中有效 | 有效利用率 |
|---|---|---|---|
| 拷贝 | 32 B | 32 B | 100% |
| 转置的写 | 32 B | 4 B | 12.5% |

所以慢的根源不是延迟，是有效带宽被浪费了 87.5%。用 arithmetic intensity 的框架说：转置计算量为 0，是极端 memory-bound，性能完全等于有效带宽，带宽掉到八分之一速度就掉到八分之一。（实测通常慢 5–10 倍而非正好 8 倍，因为还有 cache 和写合并缓冲在缓冲。）

**解药：用 shared memory 转个手**

```text
1. 从 HBM 按行连续读进 shared memory   ← 读，连续
2. 在 shared memory 里完成转置          ← 片上，随机访问几乎免费
3. 从 shared memory 按行连续写回 HBM    ← 写，连续
```

思路是把不连续这件事从 HBM 挪到片上做。SRAM 带宽是 HBM 的 6 倍以上且对访问模式几乎不敏感，在那里随便跳代价可忽略。两端的 HBM 访问都恢复连续，有效带宽接近 100%。

配套细节：shared memory 分成 32 个 bank，32 个线程访问同一 bank 会串行化，即 bank conflict。标准做法是给 tile 补一列——声明 `tile[32][33]` 而不是 `tile[32][32]`——错开一格即可避开。

这个思路是通用的。FlashAttention 用的是同一招：朴素 attention 要把 $T\times T$ 矩阵写回 HBM、读出来做 softmax、再写回去，全是纯搬运；FlashAttention 分块塞进 SRAM，中间结果一次都不落 HBM。它没有减少一次浮点运算，纯靠少搬几趟就快了数倍。

---

## 11. 分块（tiling）

要解决的问题：matmul 里同一个元素要被读很多次，每次都从全局内存读，太慢。课件说这是最重要的一个方法。

朴素 matmul 里，每个输入元素要从全局内存读 N 次（例如 M00 被算不同输出元素的线程重复读），访存也不合并。分块的做法是把矩阵切成小的子矩阵（tile），分阶段计算：

```
以 2×2 个 tile 为例，算输出 tile P00：
1. 把 M 的 tile M00 和 N 的 tile N00 从全局内存载入 shared memory
2. 在 shared memory 里算两者的乘积，部分和累加到 P00（P00 也放在 shared memory）
3. 载入下一对 tile（M01 和 N10），继续累加
4. 所有 tile 算完后，把 P00 写回全局内存
```

好处：重复读的是 shared memory，不再是全局内存；载入 tile 时可以按合并的方式读。读取次数的推算见题 2，全局内存访问减少到 1/T。

**课堂问答**

- 模型并行和 tiling 有关系吗：有。把数据或权重沿某个轴切开放到不同设备上（data parallel、tensor parallel），和 tiling 的思路类似。
- PyTorch 的 matmul 已经分块了吗：调用 matmul 时底层会分块。只有自己写特殊操作时，才需要考虑怎么分块来重复使用数据。

```quiz
单选：8192×8192 的矩阵乘法，用 64×64 的 tile。每个输入元素从 HBM 读取的次数大约从多少降到多少？
- [ ] 从 8192 降到 64
- [x] 从 8192 降到 128
- [ ] 从 64 降到 1
- [ ] 不变，tiling 只是改变了读取顺序
> 不分块时每个输入元素要从全局内存读 N = 8192 次；分块后读 `N / T = 8192 / 64 = 128` 次，其余的 T 次重复使用发生在 shared memory 里。减少的倍数等于 tile 边长 T = 64。
> 64 是 tile 边长（也是 shared memory 里的读取次数），不是 HBM 的读取次数；tiling 改变的恰恰是「从哪里重复读」，把重复读从慢的 HBM 挪到了快的 shared memory。
```

### tiling 的两个麻烦

**1. tile 大小整除不了矩阵大小**（tile quantization）：

```
tile = 128 × 128
矩阵 256 × 256：切成 2 × 2 = 4 个 tile，正好整除
矩阵 256 × 257：要开 2 × 3 = 6 个 thread block，多出来的 2 个几乎是空的，大部分工作白做
```

tile 大小要同时考虑：合并访存、shared memory 大小、矩阵维度能否整除。`torch.compile` 的 `max-autotune` 模式会实际测试多种 tile 大小，选最快的。

**2. 内存对齐**：tile 的边界和 burst section 对齐时，载入一个 tile 读的段数最少。矩阵每行长度差一点，行的起点就错开了，同样一个 tile 要跨两个 burst section 读。这种情况要做 padding，把维度补齐到合适的倍数。讲师的例子：Karpathy 做 nanoGPT 速通时，把词表大小从 50257 补到 50304，速度明显提升。
（Karpathy 的原推文说提速约 25%。）

实际建议：tile 大小一般是底层系统决定的，除非自己写 kernel，不用管它。但自己定的矩阵维度要选能被较大的 2 的幂整除的数，例如 32 的倍数。

```quiz
多选：关于矩阵维度的选择，哪些说法正确？
- [x] 把词表大小从 50257 补到 50304（`64 × 786`）能提速，因为维度能被 tile 整除、行首和 burst 对齐
- [x] 256×257 的矩阵用 128×128 的 tile 要开 6 个 block，多出的 2 个几乎是空的
- [ ] 维度必须恰好是 2 的幂（如 4096）才能跑满，4160 这种 32 的倍数也会很慢
- [ ] 维度只要比原来大，吞吐量一定不会变差
> 关键是能被足够大的数（16、32 这样的 tile / burst 大小）整除：既不浪费 tile，读取也能合并。50257 是奇数，补成 64 的倍数就好得多；256×257 只多了一列，却要多开一整排 tile。
> 2 的幂本身没有特别之处，32 的倍数就够了；维度变大也可能变慢，比如 tile 数刚越过 SM 数时会多跑一整轮（wave quantization），或者整除性变差。
```

---

## 12. 解释 matmul 吞吐量图

要解决的问题：回到第 6 节开头那张图，把所有波动解释清楚。

1. **算术强度**：矩阵越大，每读一个字节做的计算越多，所以整体从左下往右上走（roofline 的斜线部分）
2. **Tiling 和对齐**（课件第 47 页）：按维度能被多大的数整除给点上色（K = 2、8、16、32）。能被 16 或 32 整除的点在最上面，4096 附近约 250 TF/s；整除性越差吞吐量越低，最下面一条不到 100 TF/s。16、32 本身没有特别之处，只是足够大，tile 能和 burst section 对齐，读取能合并
3. **Wave quantization**（课件第 48 页）：曲线上周期性的突然下跌，见题 1

**课堂问答**

- 维度用 64 的倍数会不会比 32 更好：这张图上不会。只要能被 block 大小整除就够了。
- GPU 和 Cerebras（晶圆级芯片）比怎么样：讲师说这不是他熟悉的领域，只知道晶圆级芯片的编译很难。

**Part 2 小结**

| 思路 | 方法 |
| --- | --- |
| 减少内存访问 | 合并访存、算子融合 |
| 把数据搬到 shared memory 重复使用 | tiling |
| 用计算或精度换内存 | 量化、重计算 |

---

## 13. FlashAttention

要解决的问题：attention 的中间矩阵是 N×N，标准实现要把它反复写进 HBM 再读出来。

课件第 50 页的图（GPT-2）：PyTorch 实现的时间按步骤分是 Matmul、Mask、Softmax、Dropout、Matmul，FlashAttention 把它们融合成一个 kernel，时间降到一小段。论文原话：用两个已有的技术（tiling 和 recomputation），让精确 attention 的 HBM 访问次数低于平方级。

attention 的计算是 `S = QKᵀ` → `softmax(S)` → 乘 `V`，三个 matmul 中间夹一个 softmax。matmul 部分直接 tiling，论文 Figure 1 就是对 QKᵀ 做分块 matmul。难点在 softmax：它要对一整行求和做归一化，跨了所有 tile，看起来没法逐块算。解决办法是 online softmax（Milakov & Gimelshein 2018，课件写作 Mikailov）：一边读一边更新最大值和归一化分母，遇到更大的最大值时，把之前的累加和乘一个修正系数。

```
普通 safe softmax：先扫一遍求最大值 m，再扫一遍求 d = Σ e^(x_j − m)，最后 y_i = e^(x_i − m) / d
online softmax：一遍同时更新 m 和 d
  m_j = max(m_(j−1), x_j)
  d_j = d_(j−1) × e^(m_(j−1) − m_j) + e^(x_j − m_j)
  最后 y_i = e^(x_i − m_V) / d_V
```

走一遍 `x = [1, 3, 2]`：

```
初始：m = −∞，d = 0
j=1，x=1：m = 1，d = 0 × e^(−∞) + e^(1−1)             = 1
j=2，x=3：m = 3，d = 1 × e^(1−3) + e^(3−3) = 0.1353 + 1 = 1.1353
j=3，x=2：m = 3，d = 1.1353 × e^0 + e^(2−3) = 1.1353 + 0.3679 = 1.5032
对照：两遍算法 d = e^(1−3) + e^(3−3) + e^(2−3) = 0.1353 + 1 + 0.3679 = 1.5032 ✓
y = [e^(−2), e^0, e^(−1)] / 1.5032 = [0.090, 0.665, 0.245]
```

这个修正项让每个 tile 的 softmax 可以单独算，只要带着 m 和 d 这两个数往下走。课件称之为 telescoping sum。

```quiz
单选：对 `x = [2, 1, 4]` 做 online softmax。读完前两个数后 `m = 2`，`d = 1 + e^(-1) ≈ 1.368`。读到 `4` 之后 d 是多少？
- [ ] `1.368 + 1 = 2.368`
- [x] `1.368 × e^(-2) + 1 ≈ 1.185`
- [ ] `1.368 × e^(2) + 1 ≈ 11.11`
- [ ] `e^(-2) + 1 ≈ 1.135`
> 新的最大值是 4，旧的 d 是以 `m = 2` 为基准算的，要乘修正系数 `e^(m_old − m_new) = e^(2−4)` 换到新基准，再加上新元素的 `e^(4−4) = 1`。对照两遍算法：`e^(-2) + e^(-3) + 1 ≈ 1.185`，一致。
> 直接相加是忘了换基准；乘 `e^2` 是把修正系数的方向弄反了；只算 `e^(-2) + 1` 是丢掉了第二个元素的贡献。
```

**合起来：前向过程**（课件第 54 页，图来自 Dao 2023，也就是 FlashAttention-2）

```
K 分成两块 K(1)、K(2)，V 分成 V(1)、V(2)；虚线框在 SRAM 里算，不写入 HBM
S(1) = Q K(1)ᵀ，A(1) = exp(S(1))，l(1) = Σ exp(S(1))
O(1) = A(1) / l(1) · V(1)
S(2) = Q K(2)ᵀ，A(2) = exp(S(2))，l(2) = l(1) + Σ exp(S(2))
O(2) = l(1)/l(2) · O(1) + A(2)/l(2) · V(2)       ← 乘 l(1)/l(2) 把旧结果换成新分母
```

用到了本讲的三个方法：S 按 tile 算（tiling）；exp 融合进同一个 kernel（fusion）；softmax 用 online 方法逐块算。反向课上没讲细节：前向不存 N×N 的注意力矩阵，只存输出 O 和每行的 logsumexp（`m + log d`，每行一个数），反向时用它们逐块重新算出 S 和 softmax（recomputation）。作业里会实现 FlashAttention，FA2 的并行划分和 GQA 支持见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention 速记]]。

**为什么 HBM 读写少这么多**：标准实现要把 `S`、`P = softmax(S)` 这些 `N × N` 矩阵写进 HBM 再读出来，读写量 `O(N²)`。FlashAttention 只读 Q、K、V、写 O，读写量 `O(N·d)` 乘以 K/V 被重复读的次数 `N·d / M`（M 是 SRAM 大小），论文给出的总量是 `O(N²·d² / M)`。d = 64、M ≈ 100 KB 时 `d² / M` 远小于 1，所以比 `N²` 少得多。

```quiz
多选：关于 FlashAttention，哪些说法正确？
- [x] 它的 FLOPs 比标准 attention 更多（GPT-2 上 66.6 → 75.2 GFLOPs）
- [x] 它算的是精确 attention，结果和标准实现一致，不是近似
- [ ] 反向传播时要从 HBM 读回前向存下的 N×N 注意力矩阵
- [ ] 它把 attention 的计算量降到了序列长度的线性
> 多出来的 FLOPs 来自反向时逐块重算；换来的是 HBM 读写从 40.3 GB 降到 4.4 GB，所以时间从 41.7 ms 降到 7.3 ms。论文原话是用 tiling 和 recomputation 让「精确 attention」的 HBM 访问低于平方级。
> 前向根本不存 N×N 矩阵，反向是重新算出来的；计算量仍是平方，省的是内存访问，不是 FLOPs。
```

---

## 自测题

> [!question]- GPU 的内存层级从快到慢怎么排？各层访问延迟大约多少个时钟周期？
> 寄存器 → shared memory / L1 cache（在 SM 内部）→ L2 cache（在芯片上）→ 全局内存（HBM）。课件给出的延迟：shared memory 读 / 写 23 / 19，L1 33，L2 200，全局内存 290。

> [!question]- thread、block、warp 各是什么？warp 有几个线程？block 为什么对 tiling 重要？
> thread 是并行做事的最小单位，所有线程执行相同指令、输入不同（SIMT）。block 是一组线程，保证跑在同一个 SM 上，有自己的 shared memory。warp 是连续编号的 32 个线程，总是一起执行，是 GPU 的调度单位。block 内的线程能通过 shared memory 共享数据，tiling 就是把 tile 放进 shared memory 让 block 内的线程重复使用；跨 block 只能走很慢的全局内存。

> [!question]- ReLU 在 fp32 和 fp16 下的字节 / FLOP 是多少？
> 每个元素读 1 次、写 1 次，做 1 次比较。fp32 每次 4 字节，共 8 字节 / FLOP；fp16 每次 2 字节，共 4 字节 / FLOP。字节 / FLOP 是算术强度的倒数，减半即算术强度翻倍。

> [!question]- 3 个 sigmoid 叠在一起，存激活值和重计算各要多少次内存读写？
> 存激活值：前向读 x、写 s2、s1、out（4 次），反向读 s2、s1、dout、写 dx（4 次），共 8 次。重计算：前向读 x、写 out（2 次），反向读 x、dout，在 SM 内重算 s1、s2，写 dx（3 次），共 5 次。

> [!question]- 4×4 行主序矩阵上，哪种线程分配方式能合并访存？
> 每个线程负责一列、沿列往下走时，第 1 步 T0–T3 读 M00、M01、M02、M03，落在同一个 burst section，只要 1 次请求，能合并。每个线程负责一行、沿行走时，第 1 步读 M00、M10、M20、M30，落在 4 个不同的 section，要 4 次请求，不合并。关键是同一时刻相邻线程读的地址是否相邻。

> [!question]- A100 上 1792 和 1793 的方阵乘法各有多少个 tile？什么是 wave quantization？
> tile 为 256 × 128。1792：7 × 14 = 98 个 ≤ 108 个 SM，一轮算完。1793：⌈1793/256⌉ × ⌈1793/128⌉ = 8 × 15 = 120 个 > 108，要两轮，第二轮只有 12 个 SM 在算，其余 96 个空等。tile 数刚超过 SM 数导致多跑一整轮、计算量只多一点时间却明显增加，这就是 wave quantization。

> [!question]- 用 `x = [1, 3, 2]` 手推 online softmax 的分母 d，并写出 FlashAttention 合并两个块的公式。
> 初始 m = −∞，d = 0。x=1：m = 1，d = 1；x=3：m = 3，d = 1 × e^(1−3) + 1 = 1.1353；x=2：m = 3，d = 1.1353 + e^(−1) = 1.5032，和两遍算法一致。合并两块：$O^{(2)} = \frac{l^{(1)}}{l^{(2)}} O^{(1)} + \frac{A^{(2)}}{l^{(2)}} V^{(2)}$，乘 $l^{(1)}/l^{(2)}$ 把旧结果换成新分母。

> [!question]- HBM、shared memory（SRAM）、NVLink、PCIe、InfiniBand 的带宽各是什么量级？
> 片上 SRAM 约 20,000 GB/s；HBM 约 3,350 GB/s（H100）；NVLink 约 900 GB/s（卡间）；PCIe 约 128 GB/s（主机和卡之间）；InfiniBand 约 50 GB/s（节点间）。

> [!question]- 为什么转置比拷贝慢？shared memory 怎么解决？
> 一个 warp 的 32 个线程同时访存。转置时读端连续，但写端 32 个线程写 32 个不同的行，地址相隔一整行，各自落在独立的内存段。内存事务最小 32 字节，写 1 个 4 字节的 float 也要处理 32 字节，有效利用率只有 12.5%。解决办法：先从 HBM 按行连续读进 shared memory，在片上完成转置，再按行连续写回 HBM，两端访问都恢复连续。

> [!question]- bank conflict 和 `tile[32][33]` 的补列写法是什么关系？
> shared memory 分成 32 个 bank，多个线程同时访问同一个 bank 会串行化，这就是 bank conflict。转置时按列访问 `tile[32][32]` 会让 32 个线程撞到同一个 bank；声明成 `tile[32][33]`，每行多一列，地址错开一格，就能避开冲突。

> [!question]- 拿到一张卡的参数表，怎么判断它被削减的那一项会影响训练还是推理？
> 看削减的是带宽层级的哪一行。H20 算力只有 H100 的约 1/6，但保留 96GB HBM3 和完整带宽；推理 decode 是 memory-bound，瓶颈在 HBM 带宽，所以推理表现比算力数字好得多。A800 砍的是 NVLink，单卡不受影响，但多卡 tensor parallel 会变慢。
