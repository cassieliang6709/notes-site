---
title: CS336 L6 · Kernel 与 Triton
course: Stanford CS336 - Language Modeling from Scratch, Spring 2026
lecture: 6
description: benchmark、profile，Triton 编程模型与融合 kernel
source: B 站 BV1msTD6CE6j P6（cid 39690438684）+ 官方 lecture_06.py
updated: 2026-10-22
tags:
  - CS336
  - LLM
  - GPU
  - Triton
  - AI-Infra
  - 学习笔记
---

# CS336 L6 · Kernel 与 Triton

> **前置知识**：GPU 的 SM、warp、内存层级和 tiling，见 [[05 Learning/03 AI & LLM/CS336/CS336 L5 · GPU 与 TPU|L5]]；Python 与 PyTorch 基础。

> 视频：[B 站 P6](https://www.bilibili.com/video/BV1msTD6CE6j?p=6) · 官方代码：[lecture_06.py](https://github.com/stanford-cs336/lectures/blob/main/lecture_06.py) · 课程总览：[[05 Learning/03 AI & LLM/CS336/CS336_2026_完整课程笔记|课程总览]] · 上一讲：[[CS336 L5 · GPU 与 TPU]] · 下一讲：[[CS336 L7 · 并行 I]]

> [!abstract] 要点
> - 先 benchmark 和 profile 找瓶颈再写 kernel：warmup、CUDA event、synchronize
> - 多个 PyTorch 操作 = 多次 HBM 读写；kernel fusion 后 naive softmax 理论上快 4 倍
> - Triton kernel 固定结构：program_id → offsets / mask → load → 计算 → store
> - 一行放不进 block 时在 block 内循环 tile、用累加器；matmul tiling 把算术强度从 O(1) 提到 O(tile_size)
> - occupancy、bank conflict、coalescing、wave quantization 在编程模型里看不出来，但决定速度

本讲从 benchmark 和 profile 讲起，再用 Triton 写 4 个难度递增的 kernel：GeLU（逐元素）、softmax（按行归约，一行放得进一个 block）、row sum（一行放不进一个 block）、matmul + ReLU（tiling）。

## 0. 三道题

### 题 1：每个 block 128 个线程、每个线程用 160 个寄存器，warp occupancy 是多少？

硬件限制：每个 SM 65536 个寄存器，每个 SM 最多同时跑 64 个 warp，每个线程最多 255 个寄存器。

```
检查：160 ≤ 255                                  ✓
每个 block 的寄存器 = 128 × 160                   = 20480
每个 SM 能放的 block = 65536 // 20480             = 3    （寄存器不够放第 4 个）
warp 数             = 3 × 128 / 32               = 12
occupancy           = 12 / 64                    = 0.1875
```

每个线程用的寄存器太多，SM 只能跑 18.75% 的 warp。occupancy 低不一定慢：如果每个线程做的活更多（thread coarsening），整体可能更快。

### 题 2：naive softmax（M 行 N 列）读写 HBM 多少次？融合成一个 kernel 能快多少？

每个 PyTorch 操作是一个单独的 kernel，每个 kernel 都要从 HBM 读、再写回 HBM。

```
步骤                         读          写
x_max = x.max(dim=1)         MN          M
x = x - x_max[:, None]       MN + M      MN
numerator = exp(x)           MN          MN
denominator = sum(dim=1)     MN          M
y = numerator / denominator  MN          MN
------------------------------------------------
合计                         5MN + M     3MN + 2M     ≈ 8MN

融合成一个 kernel：读 MN，写 MN                         = 2MN
加速 ≈ 8MN / 2MN = 4 倍
```

### 题 3：naive matmul 和 tiled matmul 的算术强度各是多少？

`C = A @ B`，A 是 M×K，B 是 K×N。

```
naive：每个 C[m, n] 对每个 k 都从 HBM 读 A[m, k] 和 B[k, n]
  读取次数 ∝ M·K·N，FLOPs ∝ M·K·N           → 算术强度 O(1)

理想：A、B 整个放进 shared memory，只读一次
  读取 = MK + KN，写 = MN                     → 算术强度 O(N)
  问题：A、B 太大，shared memory 放不下

tiling：C 切成 BLOCK_M × BLOCK_N 的 tile，每个 tile 由一个 thread block 算
  每个 tile 读 (BLOCK_M + BLOCK_N) × K 个元素
  总读取 = (M/BLOCK_M)(N/BLOCK_N)(BLOCK_M + BLOCK_N)·K = MNK·(1/BLOCK_N + 1/BLOCK_M)
  BLOCK_M = BLOCK_N = 64 时 = MNK / 32，比 naive 的 2·MNK 少 64 倍  → 算术强度 O(tile_size)
```

---

## 1. GPU 回顾：内存层级和编程模型

问题：写 kernel 之前要知道数据放在哪一层、每层有多快。

| 项目 | A100 | H100 | B200 |
| --- | --- | --- | --- |
| SM 数 | 108 | 132 | 148 |
| 寄存器（每 SM） | 256 KB | 256 KB | 256 KB |
| L1 cache + shared memory（每 SM） | 192 KB | 256 KB | 256 KB |
| L2 cache（整个芯片） | 40 MB | 50 MB | 96-126 MB |
| HBM | 80 GB | 80 GB | 192 GB |
| 寄存器带宽 | ~116 TB/s | ~401 TB/s | ~447 TB/s |
| L1 + shared memory 带宽 | ~19 TB/s | ~33 TB/s | ~40 TB/s |
| L2 带宽 | ~5-8 TB/s | ~12 TB/s | ~17 TB/s |
| HBM 带宽 | 2 TB/s | 3.35 TB/s | 8 TB/s |

越靠近计算单元越快、越小，HBM 最大、最慢。L1 cache 和 shared memory 是同一块物理内存，shared memory 由程序员控制，L1 不能。L1 / L2 带宽是粗略估计，不同来源的数字不一样。B200 还有 tensor memory（TMEM），在寄存器和 shared memory 之间，给 tensor core 用，程序员看不到。

**编程模型**：thread → thread block（也叫 CTA，concurrent thread array）→ grid。

| 层 | 对应的内存 | 说明 |
| --- | --- | --- |
| grid | HBM（全局） | 所有 thread block 的集合，启动一个 kernel 就是启动一个 grid |
| thread block | shared memory | 一组线程，共享同一块 shared memory，所以整个 block 被调度到同一个 SM 上 |
| thread | 寄存器 | 处理数据的一小部分 |

为什么要有 thread block：逐元素操作（GeLU）每个线程处理一个元素就够了。softmax、matmul 这类操作需要线程之间交换数据，走 HBM 太慢，要用 SM 本地的 shared memory，thread block 就是共用一块 shared memory 的那组线程。H100 和 B200 还有 thread block cluster，支持分布式 shared memory，本讲不展开。

Triton 直接按 thread block 来写代码。

---

## 2. 硬件细节决定性能

问题：编程模型只保证结果正确；速度对硬件非常敏感，要知道下面 5 件事。

**Warp**：block 里的线程每 32 个分成一个 warp，64 个线程的 block = 2 个 warp。同一个 warp 的 32 个线程每个周期执行同一条指令（lockstep）。control divergence：warp 里有的线程走 if A、有的走 else B，只能先跑完 A 再跑 B，所以 kernel 里要少写分支。SM 同时挂着多个 warp，一个 warp 在等 HBM 读写（几百个周期）时，SM 零成本切到别的 warp 去算，GPU 靠这个隐藏内存延迟。

**Warp occupancy**：每个线程能用 0 到 255 个寄存器，SM 的寄存器总数固定，每个线程用得越多，能同时跑的线程越少。occupancy 高不一定好，thread coarsening（一个线程处理多个元素）会降低线程数，但可能更快。计算见题 1。

**Bank conflict（shared memory）**：shared memory 分成 32 个 bank，每个 bank 4 字节宽。每个周期一个 bank 只能被一个线程访问（访问同一个地址除外），多个线程访问同一个 bank 就要排队。最坏情况：矩阵每一行正好铺满 32 个 bank，32 个线程同时读第一列，全落在同一个 bank，形成 32-way bank conflict。做 `A @ B` 要读 A 的行和 B 的列，靠调整遍历顺序避不开。解决：swizzling，重新排列 shared memory 里的布局（例如用 row xor col 算位置）。

**Memory coalescing（HBM）**：一个 warp 的 32 个线程访问 HBM 时，访问会合并成 128 字节的事务（cache line）。最好情况是 32 个线程读同一条 cache line（线程 0 读 M00、线程 1 读 M01……，32 × 4 字节 = 128 字节），一次取完；按列访问时，每条 cache line 只用到一个元素。它和 bank conflict 是两个不同的限制：一个在 HBM，一个在 shared memory。

**Block occupancy（wave quantization）**：thread block 按波调度到 SM 上。B200 有 148 个 SM，启动 160 个 block，第 1 波 148 个，第 2 波只有 12 个，其余 136 个 SM 空闲。解决：让 block 数能被 SM 数整除。

**课堂问答**

- 最后一波 block 太少时，能不能让几个 block 共享一个 SM？取决于 block 的大小。如果一个 block 已经占了 SM 上大部分资源，再放一个进去也不会更快。应该调整 block 的大小和数量，让最后一波不要只剩几个。

```quiz
多选：关于 bank conflict 和 memory coalescing，哪些说法正确？
- [x] bank conflict 发生在 shared memory：多个线程同时访问同一个 bank 要排队
- [x] memory coalescing 说的是 HBM：一个 warp 的访问合并成 128 字节的事务
- [ ] 两者是同一个问题，解决了 coalescing 就不会有 bank conflict
- [x] swizzling（例如用 row xor col 重排位置）是用来缓解 bank conflict 的
- [ ] 32 个线程读同一个地址也会造成 32-way bank conflict
> 两者是两层内存上的两个独立限制：bank conflict 看 shared memory 里 32 个 bank 有没有撞车，coalescing 看 HBM 上一个 warp 的地址能不能落进同一条 cache line。swizzling 改的是 shared memory 里的布局。
> 访问同一个 bank 里的同一个地址是例外，不算冲突；最坏的 32-way 冲突是 32 个线程访问同一个 bank 的不同地址，比如每行正好铺满 32 个 bank 时按列读。
```

---

## 3. Benchmark 和 Profile

问题：写 kernel 之前先找到瓶颈在哪。做法：benchmark + profile → 改代码 → 再 benchmark + profile。

| | Benchmark | Profile |
| --- | --- | --- |
| 回答什么 | 整体花了多长时间 | 时间花在哪些 kernel 上 |
| 用途 | 比较两种实现谁快；看时间随维度怎么变化 | 找瓶颈；看 PyTorch 底层实际调用了哪些 CUDA kernel |
| 工具 | `torch.utils.benchmark`（课上自己写了一个） | PyTorch profiler；作业里用 Nsight |

**自己写 benchmark 的要点**（对照代码里的 `benchmark()`）

1. 先 warmup：第一次运行可能包含编译等额外开销，要测的是重复运行时的稳定时间
2. warmup 后调用 `torch.cuda.synchronize()`
3. 用 CUDA event 计时：`start_event.record()` → 运行 → `end_event.record()`，避免把 CPU 开销算进去
4. 每次计时后 `torch.cuda.synchronize()`：GPU 是异步执行的，不等它算完就读时间会偏小
5. 多跑几次取平均（代码默认 1 次 warmup、3 次 trial）。要求严格时报 median 和分位数（如 P95）
6. 先测正确性再测速度：和 PyTorch 参考实现逐元素对比（`torch.allclose`，给出 atol），错的 kernel 再快也没有意义
7. 在多个 shape 上测：只在一个 shape 上调出来的 block size 换个 shape 可能变慢；端到端（整个模型一步）和单 kernel 的时间也要分开看

**matmul 的时间随维度变化**：dim 取 256 到 8192，维度小时时间基本不变，之后按三次方增长。GPU 是为大矩阵设计的，小矩阵用不满硬件。

**Profile 能看到什么**

- `a + b`（dim = 2048）：底层是一个名字很长的 `add` CUDA kernel
- `a @ b` 在 dim = 2048 和 dim = 128 时调用的是**不同**的 CUDA kernel，PyTorch 按张量形状选 kernel
- kernel 名字里有实现信息。例：`cutlass3x_sm100_simt_sgemm_f32_..._64x64x16_...`：cutlass 是 NVIDIA 的 CUDA 线性代数库，sm100 是 Blackwell 架构（B200），f32 是 float32，64x64x16 是 tile 形状（第 9 节讲）

```quiz
多选：自己写一个 GPU benchmark 函数，下面哪些做法是必要的？
- [x] 正式计时前先跑几次 warmup
- [x] 每次计时结束后调用 `torch.cuda.synchronize()` 再读时间
- [x] 用 CUDA event 记录开始和结束
- [ ] 只跑 1 次就够，GPU 上的时间是确定的
- [ ] 用 `time.time()` 包住调用即可，GPU 会算完再返回
> 第一次运行可能包含编译等额外开销，所以要 warmup；GPU 是异步执行的，CPU 发出 kernel 就继续往下走，不 synchronize 就读时间会偏小；CUDA event 在 GPU 上打点，避免把 CPU 开销算进去。
> 运行时间有波动，要多跑几次取平均，严格时看分布；`time.time()` 不 synchronize 时测的只是 CPU 发射 kernel 的时间，GPU 还没算完。
```

---

## 4. 同一个 GeLU 的三种实现

问题：三种写法算的结果一样，为什么速度差很多。

GeLU 用 tanh 近似：

```
GeLU(x) ≈ 0.5 · x · (1 + tanh(0.79788456 · (x + 0.044715 · x³)))      # 0.79788456 = √(2/π)
```

| 实现 | 写法 | kernel 数 | HBM 读写 |
| --- | --- | --- | --- |
| naive | 直接用 PyTorch 写上面的公式 | 多个（乘、加、tanh 各一个） | 每个 kernel 都读一次、写一次，没有融合 |
| builtin | `F.gelu(x, approximate="tanh")` | 1 个 CUDA kernel | 读一次、写一次（kernel fusion） |
| compiled | `torch.compile(naive_gelu)` | 1 个 Triton kernel | 读一次、写一次（kernel fusion） |

naive 慢，是因为计算图里每个基本操作都是一个 kernel：每个 kernel 把数据从 HBM 读进 SM，算完写回 HBM，下一个 kernel 再读回来。builtin 没有特殊技巧，就是有人为 GeLU 写了一个 CUDA kernel 放进标准库。`torch.compile` 分析计算图，自动生成一个融合的 Triton kernel。三个版本都用 `check_equal_1d` 检查过结果一致（`atol=1e-6`）。

**课堂问答**

- builtin 的 GeLU 是怎么实现的？是有人用 CUDA 写的 kernel。
- Triton kernel 为什么更快？在这台机器上它并不更快：编译出来的 Triton kernel 比 builtin 慢。去年跑的时候两者更接近。结果很依赖硬件，而且这些实现都没有做到高度优化，只用来说明大致情况。

```quiz
多选：关于 GeLU 的三种实现（naive、builtin、compiled），哪些说法正确？
- [x] naive 版本慢，是因为每个基本操作都是一个 kernel，每个 kernel 都要读写一次 HBM
- [x] builtin 和 compiled 都只读一次、写一次 HBM
- [ ] `torch.compile` 生成的 Triton kernel 一定比 builtin 的 CUDA kernel 快
- [ ] builtin 更快是因为它用了数学技巧减少了 GeLU 的 FLOPs
> GeLU 是逐元素操作，memory-bound，时间由 HBM 读写次数决定。naive 每一步都往返 HBM，builtin 和 compiled 把整个公式融合进一个 kernel。
> 课上那台机器上 compiled 反而比 builtin 慢，结果很依赖硬件，要实际测；builtin 没有特殊技巧，只是有人为 GeLU 写了一个融合好的 CUDA kernel，计算量和公式一样。
```

---

## 5. Triton 入门：和 CUDA 的区别

问题：CUDA 要管的细节太多，Triton 换了一个写 kernel 的单位。

| | CUDA（NVIDIA） | Triton（OpenAI） |
| --- | --- | --- |
| 写什么 | 每个 **thread** 做什么 | 每个 **thread block** 做什么 |
| 优点 | 细粒度控制，贴近硬件实际运行方式 | 不用手动同步线程、不用手动管 shared memory |
| 缺点 | 线程之间要通信时，同步和 shared memory 都要自己写 | 用不到最新硬件的全部特性 |
| 适合 | 逐元素操作两者差不多；操作越复杂 CUDA 越难写 | 入门和大部分场景够用 |

Triton 的写法固定为三步：从 HBM 读数据进片上 → 在上面做计算（这一步可以融合多个操作）→ 写回 HBM。它处在两层之间：PyTorch 一次操作整个大矩阵，CUDA 一次写一个元素，Triton 一次写一个 block。

### Block 编程模型

| 概念 | Triton 里的写法 | 对应到硬件 |
| --- | --- | --- |
| program（一个 kernel 实例） | 被 `@triton.jit` 装饰的函数，每个实例执行一遍 | 一个 thread block（CTA），调度到一个 SM 上 |
| grid | launch 时方括号里的元组，如 `[(M,)]`、`[(16, 16)]` | 启动多少个 thread block |
| 我是谁 | `tl.program_id(axis)` | CUDA 的 `blockIdx` |
| block 张量 | `tl.arange(0, BLOCK)`、`tl.load` 得到的整块数据 | 编译器把元素分给 block 里的线程，放进寄存器或 shared memory |
| 线程数 | launch 参数 `num_warps`（默认 4，即 128 线程） | block 内的 warp 数 |
| 编译期常量 | `BLOCK_SIZE: tl.constexpr` | 块大小必须编译时确定，且通常是 2 的幂 |

和 CUDA 的根本区别：CUDA 里你写的是**一个线程**的标量代码，要自己用 `threadIdx` 算下标、用 `__shared__` 声明共享内存、用 `__syncthreads()` 同步；Triton 里你写的是**一个 block** 的向量代码，`x + y` 直接作用在 `BLOCK_SIZE` 个元素上，线程怎么分工、数据放寄存器还是 shared memory、什么时候同步，都由编译器决定。

一个完整、可运行的 kernel 加 launch（需要 NVIDIA GPU 和 `triton` 包）：

```python
import torch, triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n                      # 最后一个 block 可能越界
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)            # kernel 没有返回值，输出先分配好
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
```

传进 kernel 的 `torch.Tensor` 会自动变成指向它第一个元素的指针，所以张量必须在 GPU 上，多维张量还要把 stride 作为参数传进去自己算地址。

**autotune**：最好的 `BLOCK_SIZE`、`num_warps`、`num_stages`（流水线级数，预取下一块数据的深度）随 GPU 和 shape 变化。`@triton.autotune(configs=[...], key=["n"])` 会在第一次调用时把每种配置都跑一遍，按 key（如 n）缓存最快的那个。

```quiz
多选：关于 Triton 的 block 编程模型，哪些说法正确？
- [x] 一个 kernel 实例（program）对应一个 thread block，`tl.program_id` 相当于 CUDA 的 `blockIdx`
- [x] `x + y` 在 Triton 里直接作用于整个 block 张量，线程怎么分工由编译器决定
- [ ] Triton 里要用 `tl.syncthreads()` 手动同步 block 内的线程
- [x] `BLOCK_SIZE` 要声明成 `tl.constexpr`，因为块的形状必须在编译时确定
- [ ] `num_warps` 决定启动多少个 block
> Triton 把编程单位从线程提升到 block：你写的是一整块数据上的向量运算，线程分工、寄存器和 shared memory 分配、同步都交给编译器；块形状参与代码生成，所以必须是编译期常量。
> Triton 不暴露线程级同步；block 的个数由 launch 时的 grid 决定，`num_warps` 决定的是每个 block 内有多少个 warp（线程数）。
```

---

## 6. Triton GeLU kernel（逐元素）

问题：把 GeLU 写成一个 kernel，只读一次 HBM、写一次 HBM。

**Python 侧（launch）**

```
x = torch.randn(8192)
y = torch.empty_like(x)                       # Triton 没有返回值，要先分配输出，由 kernel 写入
BLOCK_SIZE = 1024
num_blocks = triton.cdiv(8192, 1024) = 8
triton_gelu_kernel[(8,)](x, y, 8192, BLOCK_SIZE=1024)   # 方括号里是 grid 形状
```

**kernel 侧**：每个 block 都执行一次这个函数。`x_ptr`、`y_ptr` 是指针，也就是 HBM 里的地址（整数）。

```python
pid = tl.program_id(axis=0)                  # 我是第几个 block
start = pid * BLOCK_SIZE
offsets = start + tl.arange(0, BLOCK_SIZE)   # 这个 block 负责的下标
mask = offsets < num_elements                # 不读写越界的位置
x = tl.load(x_ptr + offsets, mask=mask)      # HBM → 片上
a = 0.79788456 * (x + 0.044715 * x * x * x)
exp = tl.exp(2 * a)
tanh = (exp - 1) / (exp + 1)                 # 没有 tl.tanh，用 tanh(a) = (e^2a − 1)/(e^2a + 1)
y = 0.5 * x * (1 + tanh)
tl.store(y_ptr + offsets, y, mask=mask)      # 片上 → HBM
```

**trace：mask 的作用**（假设 num_elements 改成 8000，BLOCK_SIZE = 1024）

```
num_blocks = cdiv(8000, 1024) = 8
pid = 0：start = 0，    offsets = 0..1023，     mask 全 True
pid = 1：start = 1024， offsets = 1024..2047，  mask 全 True
...
pid = 7：start = 7168， offsets = 7168..8191，  mask 在 7168..7999 为 True（832 个），8000..8191 为 False
```

官方例子是 8192 个元素，正好整除，mask 全是 True。

所有 Triton kernel 都是这个结构：确定自己是哪个 block → 算出要处理的下标 → load → 计算 → store。

```quiz
单选：`num_elements = 5000`，`BLOCK_SIZE = 1024`，用上面的 GeLU kernel。会启动几个 block？最后一个 block 的 mask 里有几个 True？
- [ ] 4 个 block，最后一个有 1024 个 True
- [x] 5 个 block，最后一个有 904 个 True
- [ ] 5 个 block，最后一个有 1024 个 True
- [ ] 5 个 block，最后一个有 120 个 True
> `cdiv(5000, 1024) = 5`。最后一个 block 的 `pid = 4`，`start = 4096`，offsets 是 4096..5119，其中 `< 5000` 的有 `5000 − 4096 = 904` 个。
> 4 个 block 只能覆盖 4096 个元素，会漏掉后面的；1024 个 True 意味着没有 mask，会越界读写；120 是 `5120 − 5000`，那是被 mask 掉的个数。
```

### PTX：Triton 编译出来的代码

Triton 编译成 PTX（parallel thread execution），GPU 的汇编语言。PTX 描述的是**每个线程**做什么，block 这一层已经被编译掉了。PTX 里 `ld.global.*` / `st.global.*` 是 HBM 和寄存器之间的读写，`%ctaid.x` / `%tid.x` 是 block 下标和线程下标，`%f*` / `%r*` 是浮点和整数寄存器。一个线程同时处理 8 个元素：编译器判断每个线程的工作太少，自动做了 thread coarsening。

**课堂问答**

- Triton 和 CUDA 写逐元素操作有什么区别？几乎一样。CUDA 可能更简单，每个线程处理一个元素；Triton 是向量化的写法，对一个 block 操作。操作比逐元素复杂时，CUDA 更难写。
- 和 tensor core 有什么关系？程序员控制不了，由编译器和硬件处理。
- 这段代码执行时，数据从 HBM 到 shared memory 再到寄存器具体怎么走？Triton 代码并不按字面执行，编译器把它转成 PTX 再运行。概念上 `x_ptr` 指向 HBM 里的一段地址，`tl.load` 把这段数据取回来；局部变量 `x` 通常在寄存器或 shared memory 里，放哪由编译器决定。
- `tl.load` 会阻塞吗？会等若干周期，但 SM 上同时挂着多个 block，等待时 SM 去跑别的 block，数据回来后再切回来。
- PTX 是每个线程各生成一份吗？只编译一次，所有线程跑同一份代码，靠 `%ctaid.x` 和 `%tid.x` 区分自己是谁。
- PTX 需要自己写吗？一般不需要。确实有人觉得自己比编译器强会手写 PTX；NVIDIA 的编译器已经比较成熟，一些较新的加速器有时还需要手动深入调。

---

## 7. Triton softmax（一行放得进一个 block）

问题：softmax 要对整行求 max 和 sum，不是逐元素操作。做法：每个 block 负责一行，行和行之间不需要通信。

```
M, N = x.shape
BLOCK_SIZE = triton.next_power_of_2(N)       # block 覆盖整行的所有列
num_blocks = M                               # 一行一个 block
triton_softmax_kernel[(M,)](x, y, x.stride(0), y.stride(0), N, BLOCK_SIZE)
```

kernel 里：`x_ptr + row_idx * x_row_stride` 找到这一行的起点，加上 `col_offsets` 读整行；越界的列填 `-inf`（exp 后是 0，不影响求和）；之后的 max、减、exp、sum、除和 naive 版本一样，只是全在片上做，最后写回一次。

**trace：官方例子** `x = [[5, 5, 5], [0, 0, 100]]`

```
N = 3 → BLOCK_SIZE = next_power_of_2(3) = 4，第 4 列被 mask，填 -inf
grid = (2,)，block 0 算第 0 行，block 1 算第 1 行

block 0：x_row = [5, 5, 5, -inf]
  减 max 5    → [0, 0, 0, -inf]
  exp         → [1, 1, 1, 0]
  sum         = 3
  除          → [1/3, 1/3, 1/3, 0]，只写回前 3 个

block 1：x_row = [0, 0, 100, -inf]
  减 max 100  → [-100, -100, 0, -inf]
  exp         → [e^-100, e^-100, 1, 0]   ≈ [0, 0, 1, 0]
  sum         ≈ 1
  除          → ≈ [0, 0, 1]
```

第 1 行说明了为什么要先减 max：不减的话要算 e^100 ≈ 2.7e43，超过 fp32 的最大值（约 3.4e38），会溢出成 inf，结果变成 inf / inf = nan。

**课堂问答**

- 列数比 block 大怎么办？下一节讲。
- 想按列做 softmax 呢？指针是自己算的，改 stride 和 offset 的算法就能按列访问。

```quiz
单选：如果 softmax kernel 里被 mask 的列错误地填了 `0.0` 而不是 `-inf`，对 `[5, 5, 5]` 这一行（BLOCK_SIZE = 4）会发生什么？
- [ ] 没有影响，被 mask 的列最后不会写回
- [x] 分母多出一项 `e^(0−5)`，前三个结果都略小于 1/3
- [ ] 会溢出成 nan
- [ ] 结果变成 `[1/4, 1/4, 1/4]`
> 填 `-inf` 是为了让 exp 之后变成 0、不影响求和。填 0 时这一列减 max 后是 `-5`，exp 得约 0.0067，被加进分母，结果约为 `1 / 3.0067 ≈ 0.3326`。如果一行全是负数，填的 0 还会变成这一行的最大值，误差更大。
> 不写回只保证不越界写，但这一列已经参与了 max 和 sum 的计算；这里不会溢出；只有填的值等于 5 时才会得到 1/4。反过来，row sum 里被 mask 的位置要填 0，填 `-inf` 才会出错。
```

---

## 8. Triton row sum（一行放不进一个 block）

问题：一行 4096 列，BLOCK_SIZE 只有 1024，一个 block 一次读不完一行。

策略：每个 block 仍然负责一行，把这一行切成 4096 / 1024 = 4 个 tile。每个线程有自己的累加器，循环遍历每个 tile，把对应位置的元素加进来；所有 tile 走完后，把 BLOCK_SIZE 个累加器加成一个数写回。

```python
row = tl.program_id(0)
acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
for start in range(0, N, BLOCK_SIZE):
    cols = start + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * N + cols, mask=cols < N, other=0.0)
    acc += x
result = tl.sum(acc, axis=0)
tl.store(out_ptr + row, result)
```

**trace**：代码注释里的设定 N = 12，BLOCK_SIZE = 4，这一行取 `[1, 2, ..., 12]`（这组数是本文为演示取的）

```
初始          acc = [0,  0,  0,  0]
start = 0：   读 [1, 2, 3, 4]      acc = [1,  2,  3,  4]
start = 4：   读 [5, 6, 7, 8]      acc = [6,  8,  10, 12]
start = 8：   读 [9, 10, 11, 12]   acc = [15, 18, 21, 24]
tl.sum(acc) = 15 + 18 + 21 + 24 = 78 = 1 + 2 + ... + 12  ✓
```

最后一步把多个线程的累加器合并，底层用 shared memory 或 warp shuffle 实现，由 Triton 自动处理。

**block 和 tile 的区别**：GeLU 里把数组切开，每一段是一个独立的 block；这里切开的每一段是 tile，一个 block 要按顺序处理完这一行的所有 tile。从这里开始和 PyTorch 的写法不一样了，因为数据没法一次全放进 shared memory。

**课堂问答**

- 累加器放在寄存器还是 shared memory？这段 Triton 代码里没有指定，由 Triton 编译器决定。一般来说 block 大到一定程度就要放 shared memory。

```quiz
单选：对一个 M 行、每行 4096 列的矩阵做 row sum，`BLOCK_SIZE = 1024`。按本节的写法，会启动多少个 block？每个 block 内部循环几次？
- [ ] `4M` 个 block，每个不循环
- [x] `M` 个 block，每个循环 4 次
- [ ] `4` 个 block，每个循环 M 次
- [ ] `M` 个 block，每个循环 1024 次
> 每个 block 仍负责一整行（grid 是 M），这一行切成 `4096 / 1024 = 4` 个 tile，在 block 内部按顺序循环 4 次，累加进同一个累加器。
> 开 `4M` 个 block 是把 tile 当成了独立的 block，但这样一行的部分和散落在不同 block 里，还要额外跨 block 合并（只能走 HBM）；1024 是每个 tile 的元素数，不是循环次数。
```

---

## 9. Triton matmul + ReLU（tiling）

问题：matmul 是深度学习里最核心的操作，naive 写法算术强度只有 O(1)。

### 从 naive 到 tiling

```
        k                n
  [ A1 A2 A3 ]     [ B1 B2 B3 ]   [ C1 C2 C3 ]
m [ A4 A5 A6 ] × k [ B4 B5 B6 ] = [ C4 C5 C6 ]
  [ A7 A8 A9 ]     [ B7 B8 B9 ]   [ C7 C8 C9 ]
```

三种做法的读写次数和算术强度见题 3。naive 的浪费在于重复读：算 C4 要读 A4、A5、A6，算 C5 又要再读一次。理想做法（A、B 全部放进 shared memory）读得最少，但 A、B 通常放不下。tiling 在两者之间：C 切成 tile，每个 tile 由一个 thread block 负责；这个 block 沿 k 方向逐块把 A 的 tile 和 B 的 tile 读进 shared memory，做一次小 matmul 累加进部分和，走完后把这个 tile 写回 HBM。整体上和 naive 一样逐块走，每一块内部和理想做法一样，读进来的数据反复用。

**附带好处（kernel fusion）**：经常要对 matmul 的结果做逐元素激活，例如 `GeLU(A @ B)`。在 tile 写回 HBM 之前直接做激活，不用再读写一次 HBM。

### kernel 结构

先复习 stride：矩阵在内存里是一维的，`index = row × stride_row + col × stride_col`。官方例子 `x = [[0, 1, 2, 3], [4, 5, 6, 7]]`，`x.stride() = (4, 1)`，row = 1、col = 2 → index = 1×4 + 2×1 = 6，值为 6。转置后 stride 会交换。

```
M = K = N = 1024
BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
grid = (cdiv(1024, 64), cdiv(1024, 64)) = (16, 16)   → 256 个 thread block，每个算 C 的一个 64×64 tile
k 方向循环次数 = 1024 / 32 = 32
```

```python
pid_m, pid_n = tl.program_id(0), tl.program_id(1)       # 我负责 C 的第 (pid_m, pid_n) 个 tile
indices_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)     # A 的哪些行
indices_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)     # B 的哪些列
indices_k = tl.arange(0, BLOCK_K)
a_ptrs = a_ptr + indices_m[:, None] * stride_am + indices_k[None, :] * stride_ak   # [BLOCK_M, BLOCK_K]
b_ptrs = b_ptr + indices_k[:, None] * stride_bk + indices_n[None, :] * stride_bn   # [BLOCK_K, BLOCK_N]
acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
for k in range(0, K, BLOCK_K):
    a = tl.load(a_ptrs, mask=..., other=0.0)            # 64×32 的 A tile
    b = tl.load(b_ptrs, mask=..., other=0.0)            # 32×64 的 B tile
    acc += tl.dot(a, b)
    a_ptrs += BLOCK_K * stride_ak                       # A 往右移一块
    b_ptrs += BLOCK_K * stride_bk                       # B 往下移一块
acc = tl.maximum(acc, 0.0)                              # ReLU，写回之前做（fusion）
tl.store(c_ptrs, acc, mask=...)
```

结构和 row sum 一样：一个累加器 + 一个循环。区别是 row sum 沿一行走 tile，这里同时沿 A 的行方向和 B 的列方向走 tile，每一步做一次小矩阵乘法 `tl.dot`。数据进了片上之后，写法和 PyTorch 一样。

**课后问答**

- 除了 Triton 还有哪些选择？每种语言都有自己的倾向，让一些事容易、另一些事难。Triton 主要是为训练 Transformer 这类任务做的，这类 kernel 写起来相对容易。极端情况可以直接写 PTX，但不建议作为第一步。还有 ThunderKittens 等 DSL，各有优劣，没法直接比较。
- 高维张量是一次全部读进来算，还是一块一块处理？要看具体计算，抽象地没法回答。

```quiz
单选：按题 3 的推导，把 tile 从 64×64 换成 `BLOCK_M = BLOCK_N = 128`，HBM 总读取量是多少？比 naive 的 `2·MNK` 少多少倍？
- [ ] `MNK / 32`，少 64 倍
- [x] `MNK / 64`，少 128 倍
- [ ] `MNK / 128`，少 256 倍
- [ ] `MNK / 16384`，少 32768 倍
> 总读取 = `MNK · (1/BLOCK_N + 1/BLOCK_M) = MNK · (1/128 + 1/128) = MNK / 64`，和 naive 的 `2·MNK` 相比少 `2 × 64 = 128` 倍，正好等于 tile 边长，这就是「算术强度 O(tile_size)」。
> `MNK / 32` 是 64×64 时的结果；`MNK / 128` 漏掉了 A、B 两项要相加；`MNK / 16384` 是错把 tile 面积 `128 × 128` 当成了减少倍数。tile 也不能无限变大，要受 shared memory 容量限制。
```

---

## 自测题

> [!question]- 每个 block 128 个线程、每个线程用 160 个寄存器，warp occupancy 是多少？
> 硬件限制：每个 SM 65536 个寄存器、最多 64 个 warp、每个线程最多 255 个寄存器。每个 block 用 128 × 160 = 20480 个寄存器，一个 SM 能放 65536 // 20480 = 3 个 block，即 3 × 128 / 32 = 12 个 warp，occupancy = 12 / 64 = 0.1875。

> [!question]- naive softmax（M 行 N 列）读写 HBM 多少次？融合后为什么快 4 倍？
> 五步：max（读 MN、写 M）、减 max（读 MN + M、写 MN）、exp（读 MN、写 MN）、sum（读 MN、写 M）、除（读 MN、写 MN）。合计读 5MN + M、写 3MN + 2M，约 8MN。融合成一个 kernel 只读 MN、写 MN，共 2MN，所以理论上快 8MN / 2MN = 4 倍。

> [!question]- Triton GeLU kernel 的 6 个步骤是什么？
> 1. `tl.program_id` 确定自己是第几个 block；2. 由 `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` 算出 offsets；3. `mask = offsets < num_elements` 防止越界；4. `tl.load` 从 HBM 读入；5. 在片上计算 GeLU（用 exp 拼出 tanh）；6. `tl.store` 写回 HBM。

> [!question]- 对 `[[5, 5, 5], [0, 0, 100]]` 跑 Triton softmax，BLOCK_SIZE 为什么是 4？第 4 列填什么？
> `BLOCK_SIZE = next_power_of_2(N)`，N = 3，所以是 4。第 4 列被 mask，填 `-inf`，exp 后为 0，不影响求和。第 0 行得到 [1/3, 1/3, 1/3]；第 1 行先减 max 100，得到 ≈ [0, 0, 1]，不减的话 e^100 会溢出成 inf，结果变成 nan。

> [!question]- N = 12、BLOCK_SIZE = 4、一行是 [1, 2, ..., 12] 时，row sum 的累加器怎么变化？
> 初始 acc = [0, 0, 0, 0]；读 [1, 2, 3, 4] 后为 [1, 2, 3, 4]；读 [5, 6, 7, 8] 后为 [6, 8, 10, 12]；读 [9, 10, 11, 12] 后为 [15, 18, 21, 24]。最后 `tl.sum(acc) = 78`，等于 1 + 2 + ... + 12。

> [!question]- naive matmul 的算术强度为什么是 O(1)，tiling 为什么是 O(tile_size)？1024×1024 用 64×64 tile 时 grid 多大？
> naive 算每个 C[m, n] 时，对每个 k 都从 HBM 读 A[m, k] 和 B[k, n]，读取次数和 FLOPs 都正比于 MKN，所以是 O(1)。tiling 让每个 thread block 负责 C 的一个 tile，读进 shared memory 的 A、B tile 被反复使用，总读取 = MNK·(1/BLOCK_N + 1/BLOCK_M)，64×64 时为 MNK/32，算术强度 O(tile_size)。grid = (1024/64, 1024/64) = (16, 16)，共 256 个 block；BLOCK_K = 32 时 k 方向循环 32 次。

> [!question]- B200 上启动 160 个 block 会出现什么 wave quantization 问题？怎么解决？
> B200 有 148 个 SM。第 1 波跑 148 个 block，第 2 波只剩 12 个，其余 136 个 SM 空闲。解决办法是让 block 数能被 SM 数整除（调整 block 的大小和数量，别让最后一波只剩几个）。
