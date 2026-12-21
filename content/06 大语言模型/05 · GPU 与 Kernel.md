---
title: GPU 为什么快，又为什么常常跑不满？
aliases: [GPU 与 Kernel]
description: 从 SM 架构与带宽墙，到 Roofline、算子融合与 Triton 编写
tags: [GPU, CUDA, Triton, roofline, kernel fusion, AI-Infra]
source: Stanford CS336 Lecture 5–6 (2026), NVIDIA H100 / A100 白皮书, CUDA C++ Programming Guide, Triton 官方教程
updated: 2026-12-21
---

TL;DR：GPU 快是因为把芯片切成了上万个简单计算单元同时干活，跑不满则是因为显存搬运数据的速度远远跟不上计算速度，芯片大部分时间在空等。

1. 显卡把上百个独立小处理器拼在同一块硅片上，按每组 32 个线程同步执行同一条指令，靠来回切换就绪线程组藏住等待显存的延迟；这组线程叫 Warp，对应的小处理器叫流式多处理器（SM）。
2. 数据从主显存搬进芯片要等几百个时钟周期，算一次乘加却只要 1 个周期。判断一段代码慢在算力还是慢在搬运，要看每搬 1 字节数据能做几次运算（叫算术强度），把算力上限和带宽上限画成边界线就是 Roofline 模型。
3. 提速的核心是少碰主显存：把几个连续步骤合成一次读写叫算子融合，把大矩阵切成小块放进片上高速缓存反复复用叫分块（Tiling），再让相邻线程同时读写相邻地址避免浪费单次传输。
4. 写底层显卡程序不用逐个线程手动排班，用 Triton 可以直接按一整块数据写逻辑，把线程分工、片上缓存和同步交给编译器，再靠自动调优挑出最快的块大小。

> 前置：[[03 · 内存层次与缓存|内存层次与缓存]]、[[04 · 资源核算与 Scaling Laws|资源核算与 Scaling Laws]]

## GPU 硬件与 SM 调度

2006 年前后，芯片工程师面对一个取舍。CPU 团队花了几十年把单个核心做快，把芯片面积用来造大缓存、分支预测和乱序执行，好让一条任务尽量少等内存。

渲染 3D 画面和后来训练神经网络的需求完全相反：屏幕上同时有几百万个像素，矩阵里同时有几百万个数，每个点做的都是同样简单的乘加。与其把面积堆给几个复杂核心，工程师直接把同一块硅片切成了成千上万个简单计算单元同时开工，把单位时间能吞吐的总数据量拉满，代价是处理复杂条件分支的能力弱得多。

计算单元越堆越多，新的物理矛盾跟着出现：芯片算一次乘法只要 1 个周期，从显存把数据搬进来却要等几百个周期。一整套 GPU 执行模型都是为了藏住这段等待时间长出来的。

一块 GPU 由许多个独立小处理器拼成，叫流式多处理器（SM）。H100 SXM5 有 132 个 SM，A100 有 108 个（GA100 完整芯片设计为 128 个，出货时开启 108 个）。写 GPU 程序时，执行单位分三层：

1. 线程（thread）：最小执行单位。所有线程跑同一份代码、处理各自的数据，这种模式叫 SIMT（单指令多线程）。
2. 线程块（thread block / CTA）：一组保证调度到同一个 SM 上的线程，可以共用该 SM 的片上共享内存；不同线程块之间无法直接通信。
3. 网格（grid）：一次核函数（kernel）启动所包含的全部线程块。

硬件真正在 SM 里排班的最小单位叫 **Warp**：编号连续的 32 个线程，每个周期执行同一条指令。每个 SM 内部拆成 4 个独立分区，每个分区自带 Warp 调度器、寄存器和计算单元，带来两个直接后果：

1. 分支发散（control divergence）：同一个 Warp 里只要有线程走 `if`、另一些走 `else`，两段代码就只能串行各跑一遍，另一侧线程空等。哪怕只有 1 个线程进了另一个分支，全组也要多跑一趟，所以 GPU 代码写 ReLU 这类操作常用乘法或 `where`，避开条件分支。
2. 延迟隐藏：H100 每个 SM 最多同时驻留 64 个 Warp。某个 Warp 发出读显存请求卡住后，调度器下个周期立刻切换到另一个已就绪的 Warp 发射指令，驻留的 Warp 越多，几百个周期的显存等待越容易藏住。

从 V100 开始，每个 SM 内部加入了专门算小矩阵乘的 **Tensor Core**。H100 SXM5 的 BF16 稠密 Tensor Core 峰值是 989 TFLOP/s，普通 FP32 CUDA 核心只有约 67 TFLOP/s，负责 `exp` 这类超越函数的特殊功能单元（SFU）吞吐更低。

→ 矩阵乘比其他运算快出一个数量级以上，这决定了 Transformer 必须把绝大部分计算放进矩阵乘里，才能吃满硬件红利。

Google 的 TPU 走的是同一条路。TPU 的处理器核（名字也叫 TensorCore，定位对应 GPU 的 SM）由标量单元、向量单元 VPU 和大型矩阵乘单元 MXU 组成，片外同样挂 HBM。区别在颗粒度：H100 有 132 个 SM、528 个小 Tensor Core，TPU v5p 每颗芯片只有 2 个 TensorCore、8 个大 MXU，没有 Warp 这一层，矩阵维度太小时用不满硬件，但「轻控制 + 大矩阵单元 + 快片上内存 + 慢 HBM」的底层结构完全一致。

## 四级存储与带宽墙

要喂饱上百个 SM、减少几百周期的片外等待，GPU 在计算单元和显存之间搭出了四级存储：离计算单元越近，速度越快，容量也越小。

![GPU SM 内部 4 分区、Warp 调度与四级存储层级图](../assets/gpu-sm-hierarchy.svg)

按 H100 SXM5 的规格（来自 NVIDIA 白皮书，L1 与 L2 带宽为业内常用估算值），四层存储的分工如下：

1. 寄存器：每个 SM 独享 256 KB（64K 个 32 位寄存器），带宽远高于下面各层，由编译器自动分配。
2. L1 缓存与共享内存（Shared Memory）：每个 SM 共用 256 KB 物理 SRAM，全卡带宽约 31–33 TB/s。L1 由硬件自动缓存，共享内存由程序显式读写，单 SM 最多可划出 228 KB 给共享内存。
3. L2 缓存：全芯片 132 个 SM 共享 50 MB，带宽约 12 TB/s，由硬件自动管理。
4. HBM3 显存：位于芯片旁，容量 80 GB，带宽 3.35 TB/s，由程序通过 `cudaMalloc` 显式管理。

写高性能核函数时，有两个硬件事实绕不开：

1. L1 和共享内存用的是同一块物理 SRAM，访问速度相同。L1 的淘汰由硬件决定，反复复用的数据块随时可能中途换出；放进共享内存的数据在当前线程块结束前一直驻留，排布格式也由程序说了算。
2. 132 个 SM 的片上 SRAM 加起来只有 30 多 MB，而单个 4096 × 4096 的 BF16 矩阵就占 32 MB。大张量只能留在 HBM，每次只能切一小块搬进 SM 处理。

为了把片外带宽拉高，芯片封装用上了 HBM：把 8 到 12 层 DRAM 颗粒竖着堆叠，靠硅通孔打通，和 GPU 一起铺在硅中介层上。每个堆栈做到 1024 位宽，H100 的 5 个堆栈合起来提供 3.35 TB/s，这是主板平铺 GDDR 做不到的物理极限。

即便如此，带宽增长依然远远落后于算力。Stanford CS336 引用的 20 年演进数据显示，芯片峰值算力涨了约 60000 倍，DRAM 带宽只涨了约 100 倍，芯片互联带宽只有约 30 倍。从 A100 到 H100 同样如此：BF16 算力从 312 涨到 989 TFLOP/s（约 3.2 倍），HBM 带宽只从 2.04 涨到 3.35 TB/s（约 1.6 倍）。

→ 每一代新显卡都比上一代更缺数据喂养，同一个算子换到新卡上，往往更容易撞上带宽墙。

```quiz
单选：H100 每个 SM 的 L1 和 shared memory 合计 256 KB。高性能 kernel 为什么要把反复使用的数据块显式放进 shared memory，而不是靠 L1 自动缓存？
- [ ] shared memory 是比 L1 更快的另一种 SRAM
- [x] L1 由硬件决定淘汰，数据可能在用完前被换出；shared memory 里的数据在 block 结束前一直在，排布也由程序决定
- [ ] shared memory 可以被所有 SM 共同访问，方便跨 block 交换数据
- [ ] L1 只缓存写操作，不缓存读操作
> 两者是同一块物理 SRAM，速度一样，差别在谁来管：显式管理保证驻留，还能按需要的格式排布数据、让 block 内线程协作加载。
> shared memory 的作用域是一个 block（一个 SM），不能跨 SM 共享；L1 正常缓存读操作，不是只缓存写。
```

## Roofline 瓶颈诊断

算力和带宽各自有硬上限，一个算子在某张卡上能跑多快，取决于它每从显存搬 1 字节数据能做多少次浮点运算，即**算术强度**（计算方法见 [[04 · 资源核算与 Scaling Laws|资源核算与 Scaling Laws]]）。**Roofline 模型**把这两个上限合成一条折线：

$$\text{可达算力} = \min\big(\text{峰值算力},\; \text{算术强度} \times \text{显存带宽}\big),\qquad \text{拐点} = \frac{\text{峰值算力}}{\text{显存带宽}}$$

拐点左侧是斜线，吞吐卡在数据搬运（memory-bound）；拐点右侧是平顶，计算单元满载（compute-bound）。用 H100 SXM5 的参数算四个典型算子：

```python
peak, bw = 989e12, 3.35e12            # H100 SXM5: BF16 dense, HBM3
print(f"ridge point = {peak / bw:.0f} FLOP/byte")
def ai_matmul(n, b=2): return 2*n**3 / (3*n*n*b)   # read A, B, write C
for name, ai in [("ReLU bf16", 1/4), ("add bf16", 1/6),
                 ("matmul 512", ai_matmul(512)), ("matmul 4096", ai_matmul(4096))]:
    att = min(peak, ai * bw)
    print(f"{name:12s} AI={ai:8.2f}  attainable={att/1e12:7.1f} TFLOP/s  ({att/peak:6.1%} of peak)")
```

```text
ridge point = 295 FLOP/byte
ReLU bf16    AI=    0.25  attainable=    0.8 TFLOP/s  (  0.1% of peak)
add bf16     AI=    0.17  attainable=    0.6 TFLOP/s  (  0.1% of peak)
matmul 512   AI=  170.67  attainable=  571.7 TFLOP/s  ( 57.8% of peak)
matmul 4096  AI= 1365.33  attainable=  989.0 TFLOP/s  (100.0% of peak)
```

在 H100 上，每从 HBM 读 1 字节要做 295 次 BF16 运算，Tensor Core 才不会闲着。ReLU 和向量加法只能吃到峰值的千分之一，卡死在带宽上。A100 的拐点是 `312 / 2.04 ≈ 153`，所以一个算术强度 200 的核函数在 A100 上属于算力受限，换到 H100 上反而退回带宽受限。

Roofline 直接指明了优化方向：

1. 带宽受限（拐点以左）：减少搬运字节数（算子融合、低精度、重算），或者提高每个字节的片上复用次数（分块）。
2. 算力受限（拐点以右）：省显存读写不会提速，要换更快的计算通路，例如切到 Tensor Core 或启用 FP8 矩阵乘。
3. 硬件选型同理：H20 的算力只有 H100 的约六分之一，但保留了 96 GB HBM3 和完整带宽。大模型推理逐词生成阶段的算术强度只有个位数（见 [[11 · 推理系统|推理系统]]），H20 跑推理的实际表现远比纸面算力高。

```quiz
单选：H100 上一个 bf16 算子的算术强度是 30 FLOP/字节。把它的数据改成 fp8（字节数减半、FLOPs 不变），按 roofline 大约能快多少？
- [ ] 不会变快，因为 FLOPs 没变
- [x] 约 2 倍：它在斜线段，强度翻倍到 60 仍低于拐点 295，吞吐随强度线性增长
- [ ] 约 4 倍：fp8 峰值是 bf16 的 2 倍，字节又少一半
- [ ] 约 10 倍：30 离拐点 295 差了约 10 倍
> memory-bound 时，时间由字节数决定，字节减半时间就减半。
> 峰值算力翻倍只对已经顶到平顶的算子有用，这里离平顶很远；离拐点的距离说明还有多少提升空间，不是一次改动能拿到的倍数。
```

## 算子融合与减少搬运

同样算一个 GeLU，用 PyTorch 按近似公式一项项拆开写，和直接调用 `F.gelu(x, approximate="tanh")`，结果误差只有 `5e-7`，在 Apple 芯片的 MPS 后端上耗时分别是 206.28 ms 和 10.63 ms，差了将近 20 倍。两段代码做的浮点计算一模一样。

差距出在显存往返次数。PyTorch 默认的 eager 模式下，每个基础运算都会单独启动一个核函数：从显存读输入、算完写回显存，下一步再把刚写好的中间结果读出来。GeLU 近似公式里的三次方、乘法、加法、`tanh` 每一步都在显存和计算单元之间来回搬运一整块张量。

![未融合算子多次 HBM 往返 vs 融合 Kernel 单次读写的搬运对比图](../assets/gpu-kernel-fusion.svg)

把相邻操作塞进同一个核函数，只读一次输入 `x`，所有中间结果留在寄存器里，算完只写回一次最终输出，这就是**算子融合（kernel fusion）**。用 64M 浮点数（256 MB）在 Apple MPS 上实测：

```python
import torch, time, math
x = torch.randn(64 * 1024 * 1024, device="mps")      # 64M floats = 256 MB
def naive_gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
def bench(f, n=20):
    for _ in range(3): f()
    torch.mps.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.mps.synchronize()      # GPU 是异步的，不同步只量到了发射 kernel 的时间
    return (time.perf_counter() - t) / n * 1e3
print(f"naive  {bench(lambda: naive_gelu(x)):6.2f} ms")
print(f"fused  {bench(lambda: torch.nn.functional.gelu(x, approximate='tanh')):6.2f} ms")
```

```text
naive  206.28 ms
fused   10.63 ms
```

`F.gelu` 底层是手写好的融合核函数；日常代码里开启 `torch.compile`，编译器会自动分析计算图，把相邻的逐元素操作合成一个融合 Triton 核函数。以 M 行 N 列的 Softmax 为例，拆成「求最大值、减最大值、求指数、求和、相除」五个核函数，共读约 `5MN`、写约 `3MN`、合计约 `8MN` 次元素搬运；融合成一个核函数只需 1 读 1 写共 `2MN`，理论上限直接快 4 倍。

测 GPU 耗时必须守住五条基准规范，否则很容易量出假数字：

1. 先做 warmup：前几次调用常夹杂编译和显存分配开销。
2. 计时前后同步：GPU 异步执行，CPU 发完指令就往下走，不调用 `synchronize` 只量到了发射耗时。
3. 多次取平均或中位数，抹平单次抖动。
4. 先用 `torch.allclose` 核对数值正确再谈速度。
5. CUDA 环境用 `torch.cuda.Event` 计时以扣掉 CPU 调度开销；动手手写核函数前，先用 PyTorch profiler 或 Nsight 找到真正占大头的算子。

除了融合，还有两条减少显存搬运的常用路：

1. 降低数值精度：同样跑 ReLU，FP32 每元素读写 8 字节，BF16 只要 4 字节，算术强度直接翻倍。对算力受限的矩阵乘，H100 的 FP8 Tensor Core 峰值是 BF16 的 2 倍；训练期如何保持数值稳定见 [[07 · 并行训练|并行训练]]。
2. 激活重算：前向不把中间激活写回 HBM，反向用到时直接从输入重新算一遍，把显存读写换成了富余的片上算力，这一招在 [[06 · FlashAttention|FlashAttention]] 里用到了极致。

```quiz
单选：`sin(x)**2 + cos(x)**2` 不融合时是 5 个 kernel（sin、cos、两次平方、相加）。按「每个 kernel 读输入、写输出都走 HBM」数，不融合和融合后各读写多少个长度为 n 的张量？
- [ ] 不融合 5 个，融合 1 个
- [ ] 不融合 10 个，融合 2 个
- [x] 不融合 11 个，融合 2 个
- [ ] 一样多，融合只是减少了 kernel 启动次数
> sin 读 1 写 1，cos 读 1 写 1，两次平方各读 1 写 1，相加读 2 写 1，共 11 个；融合后只读 x、写结果，共 2 个。逐元素运算是 memory-bound，读写量少 5 倍多，速度也接近快这么多。
> 5 和 1 数的是 kernel 个数；10 漏了相加要读两个输入；融合的主要收益正是少走 HBM，启动开销只是次要的。
```

## 合并访存与矩阵分块

搬运的总字节数相同，读写顺序不同，速度也能差出十几倍。在 CPU 上对比拷贝一个 4096 × 4096 的 FP32 矩阵和把它转置成连续布局，两者计算量都是 0，搬运字节数一模一样：

```python
import torch, time
x = torch.randn(4096, 4096)
def bench(f, n=20):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e3
print(f"clone            {bench(lambda: x.clone()):6.2f} ms")
print(f"t().contiguous() {bench(lambda: x.t().contiguous()):6.2f} ms")
```

```text
clone              2.35 ms
t().contiguous()  31.92 ms
```

CPU 上是缓存行命中率在起作用（见 [[03 · 内存层次与缓存|内存层次与缓存]]），GPU 上规则更严格。DRAM 每次按一整段突发读取，一个 Warp 的 32 个线程同时发出访存请求时，硬件会把地址合并到最少的内存事务里。如果相邻线程读相邻元素（线程 0 读 `M[0][0]`、线程 1 读 `M[0][1]`……），32 × 4 字节刚好凑成 1 条 128 字节事务，这叫**合并访存（coalescing）**。

转置写回时，32 个线程写到 32 个不同行、相邻地址跨度 4096 个元素，被迫拆成 32 次至少 32 字节的事务，每次只用到 4 字节，有效带宽掉到 12.5%。判断能否合并，看的是**同一时刻相邻线程**访问的地址是否相邻；在行主序矩阵里让「每个线程负责一行、各自往右扫」，第一步相邻线程拿的是不同行的开头，反而无法合并。

工程上做矩阵转置，会借共享内存中转：一个线程块先按行连续读一块进共享内存，在片上完成转置，再按行连续写回 HBM，读写两端都恢复合并。共享内存自身也有并发规矩：它分成 32 个宽度 4 字节的存储体（bank），多个线程同时访问同一个 bank 的不同地址就会排队，叫 **bank conflict**。

按列读 `float tile[32][32]` 时，一整列 32 个元素刚好全落在同一个 bank 里。把数组声明成 `tile[32][33]`，每行多补 1 列错开 1 个 bank，冲突立刻消失；CUTLASS 和 FlashAttention-3 则用异或运算（swizzle）打乱列地址，不浪费额外空间也能避开冲突。

把「搬进片上反复用」做到矩阵乘法里，就是**分块（Tiling）**：

1. 朴素 `N × N` 矩阵乘：每个输入元素要参与 `N` 个输出元素的计算，被迫从 HBM 重复读 `N` 次。
2. 分块矩阵乘：把输出切成 `T × T` 的小块，每个线程块负责一块，沿内积维度 `k` 每次把一对 `A`、`B` 小块搬进共享内存，算完局部累加和再搬下一对。
3. 复用收益：每个输入元素从 HBM 只读 `N / T` 次，其余 `T` 次复用全留在共享内存。以 `N = 4096`、`T = 128` 为例，每个元素从 HBM 读取的次数从 4096 降到 32，算术强度从 `O(1)` 拉升到 `O(T)`，上限由共享内存和寄存器容量决定。

分块也带来两类尺寸不整除的损耗：

1. 块尾空转：256 × 257 的矩阵套用 128 × 128 分块，需要开 `2 × 3 = 6` 个线程块，多出来的 2 个块几乎空跑。
2. 波次量化（wave quantization）：线程块按波次铺满全部 SM。A100 有 108 个 SM，用 256 × 128 分块算 1792 方阵，一共 `7 × 14 = 98` 个块，一波算完；边长加 1 变成 1793 后变成 `8 × 15 = 120` 个块，第一波跑满 108 个 SM，第二波只有 12 个 SM 干活、96 个空等，耗时逼近翻倍。

→ 自己定模型隐藏层或词表维度时，尽量取 64 或 128 的倍数。Karpathy 把 nanoGPT 的词表大小从 50257 补齐到 50304（`64 × 786`），据他报告训练直接提速约 25%。

```quiz
单选：8192×8192 的矩阵乘法，用 64×64 的 tile。每个输入元素从 HBM 读取的次数大约从多少降到多少？
- [ ] 从 8192 降到 64
- [x] 从 8192 降到 128
- [ ] 从 64 降到 1
- [ ] 不变，tiling 只改变读取顺序
> 不分块时每个元素读 N = 8192 次；分块后读 N / T = 128 次，另外 64 次复用发生在 shared memory 里。减少的倍数等于 tile 边长。
> 64 是在 shared memory 里的复用次数，不是 HBM 读取次数；tiling 改变的恰恰是「从哪里重复读」。
```

## 用 Triton 写核函数

写原生 CUDA 核函数需要按**单个线程**思考：手算 `threadIdx` 和 `blockIdx` 下标，手动声明 `__shared__` 数组，再自己插 `__syncthreads()` 同步。OpenAI 开发的 **Triton** 把编程粒度抬高到**一个线程块**：代码里直接写整块张量的向量运算，线程分工、寄存器与共享内存分配以及同步全部交给编译器，代价是最新一代显卡的底层特性支持会慢半拍。

所有 Triton 核函数都遵循同一条五步骨架：

`定位 block → 计算下标与掩码 → load → 片上计算 → store`

融合版 GeLU 的 Triton 写法如下（示意代码，需要 NVIDIA GPU 与 `triton` 包运行）：

```python
import torch, triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):   # 块形状参与代码生成，必须编译期已知
    pid = tl.program_id(axis=0)                           # 相当于 CUDA 的 blockIdx.x
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n                                       # 末尾的 block 可能越界
    x = tl.load(x_ptr + offs, mask=mask)                  # HBM -> 片上
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    e = tl.exp(2 * a)
    y = 0.5 * x * (1 + (e - 1) / (e + 1))                 # tanh 用 exp 拼出来
    tl.store(y_ptr + offs, y, mask=mask)                  # 片上 -> HBM，只写一次

def gelu(x):
    y = torch.empty_like(x)                               # kernel 没有返回值，输出先分配好
    grid = (triton.cdiv(x.numel(), 1024),)
    gelu_kernel[grid](x, y, x.numel(), BLOCK=1024)
    return y
```

`mask` 用来拦住越界访问：当 `n = 5000`、`BLOCK = 1024` 时，会启动 `cdiv(5000, 1024) = 5` 个块，其中编号 `pid = 4` 的块覆盖下标 4096 到 5119，只有前 904 个位置小于 5000，其余位置跳过读写。

写 Softmax 会遇到跨元素归约（求整行最大值和总和），按行宽分两种情况处理：

1. 整行放得进一个块：每个块负责一行，取 `BLOCK = next_power_of_2(N)`，越界列用 `other=-float("inf")` 填充，求指数后正好变成 0，不干扰分母求和。如果误填成 0，`[5, 5, 5]` 这行分母会多出一项 `e^(0-5)`，算出的每个概率会偏成约 0.3326，偏离真实的 1/3。
2. 行太宽放不进一个块（如 4096 列、块宽 1024）：依然让同一个块包揽整行，在内部循环 4 次，每次读一个小块累加进同一个寄存器累加器，循环结束后再做 `tl.sum` 归约。不能把 4 个小块拆给 4 个不同线程块，否则局部和散在不同 SM 里，还得写回 HBM 才能合并。

矩阵乘把分块循环和融合结合到一起。每个块负责输出矩阵 `C` 的一个 `BLOCK_M × BLOCK_N` 小块，沿 `k` 维度循环加载与乘加（示意代码）：

```python
acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)     # 累加器用 fp32，输入可以是 bf16
for k in range(0, K, BLOCK_K):
    a = tl.load(a_ptrs, mask=..., other=0.0)             # [BLOCK_M, BLOCK_K]
    b = tl.load(b_ptrs, mask=..., other=0.0)             # [BLOCK_K, BLOCK_N]
    acc += tl.dot(a, b)                                  # 编译器把它映射到 Tensor Core
    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
acc = tl.maximum(acc, 0.0)                               # ReLU 在写回前做，又省一次 HBM 往返
tl.store(c_ptrs, acc, mask=...)
```

每个输出块读 `(BLOCK_M + BLOCK_N) × K` 个元素，全矩阵总读取量是 `MNK × (1 / BLOCK_M + 1 / BLOCK_N)`。用 `64 × 64` 分块时总读取量为 `MNK / 32`，比朴素写法的 `2MNK` 少搬 64 倍。倒数第二行的 `tl.maximum` 顺手把 ReLU 融进了矩阵乘写回前的尾巴（epilogue），省掉一次完整 HBM 往返。

块大小没有万能默认值。块太大，单线程占用的寄存器激增，SM 上能同时驻留的 Warp 变少（即占用率 occupancy 下降），显存延迟藏不住；块太小，数据复用率又不够。例如每块 128 线程、单线程占 160 个寄存器，单 SM 的 65536 个寄存器只够放 3 个块（12 个 Warp），占用率只有 `12 / 64 = 18.75%`。

→ 占用率低未必更慢，让单线程多扛一点工作（thread coarsening）有时吞吐更高。工程上不靠手猜，直接给核函数挂 `@triton.autotune`，列出几组 `BLOCK_*`、`num_warps`、`num_stages` 候选配置，首次调用实跑一遍，按输入形状缓存最快组合。

```quiz
多选：关于 Triton 的 block 编程模型，哪些说法正确？
- [x] 一个 program 实例对应一个 thread block，`tl.program_id` 相当于 CUDA 的 `blockIdx`
- [x] `x + y` 直接作用于整个 block 张量，线程分工由编译器决定
- [ ] block 内线程要用 `tl.syncthreads()` 手动同步
- [x] `BLOCK` 要声明为 `tl.constexpr`，因为块形状必须在编译时确定
- [ ] `num_warps` 决定启动多少个 block
> Triton 把编程单位从线程提升到 block，同步、寄存器和 shared memory 分配都由编译器负责；块形状参与代码生成，所以是编译期常量。
> Triton 不暴露线程级同步；block 的个数由 launch 时的 grid 决定，`num_warps` 决定每个 block 内有多少个 warp。
```

## CUDA 软件栈与编译

从 PyTorch 代码到显卡真正跑起来，中间自底向上隔着四层软件栈：

1. 显卡驱动（Driver）：内核模块加用户态库 `libcuda`，直接操纵硬件，用 `nvidia-smi` 看 Driver Version。
2. CUDA 运行时与工具链（Runtime / Toolkit）：包含 `libcudart`（提供 `cudaMalloc` 等接口）和编译器 `nvcc`，用 `nvcc --version` 查看。
3. 加速库：cuBLAS（矩阵乘）、cuDNN（神经网络算子）、NCCL（多卡通信），以 `.so` 动态库形式提供。
4. 深度学习框架（PyTorch）：负责把 `a @ b` 分派给加速库或内置核函数，用 `torch.version.cuda` 查看绑定的运行时版本。

排查环境报错时，两条兼容规则能解释九成问题。

第一条是驱动与运行时兼容。`nvidia-smi` 右上角显示的 CUDA Version 是当前驱动**最高支持**的 CUDA 版本，不代表机器装了工具链。Linux 下通过 pip 安装的 CUDA 版 PyTorch 会把 runtime、cuBLAS、cuDNN、NCCL 打包进虚拟环境，运行时只依赖宿主机驱动；只有自己编译 CUDA C++ 扩展时才需要 `nvcc`（编译链接机制见 [[08 · 编译链接与 Python 扩展|编译链接与 Python 扩展]]）。

由此得出硬约束：程序自带的 runtime 不能比宿主机驱动新，驱动则向后兼容旧程序。Docker 容器隔离用户态但不隔离内核驱动，容器里复用的就是宿主机驱动。

第二条是跨代架构兼容。无论写 CUDA C++ 还是 Triton，代码都要经过两级编译才能落到具体硬件上：

```mermaid
flowchart LR
    Src[".cu 或 Triton 源码"] --> PTX["PTX 虚拟汇编 (compute_XY)"]
    PTX -->|"ptxas 离线编译 / 驱动 JIT"| SASS["SASS 机器码 (sm_XY)"]
```

其中的 `XY` 是计算能力版本号（compute capability）：A100 是 8.0，H100 是 9.0，B200 是 10.0。SASS 机器码只在同一主版本内向上兼容（`sm_80` 能跑在 8.6 的 RTX 3090 上，跑不到 9.0 的 H100 上）；驱动则可以在运行时把 PTX 中间汇编即时编译（JIT）成任意更新架构的 SASS。

如果可执行文件里既缺目标卡对应主版本的 SASS、又没附带 PTX，就会抛出经典的 `no kernel image is available for execution on the device`。编译自定义扩展时设置 `TORCH_CUDA_ARCH_LIST="8.0;9.0+PTX"`，既给常见显卡预编 SASS 省去启动延迟，又给未来的新卡留一份 PTX 兜底。

在 profiler 里看到的核函数名也直接暴露了底层调度，例如 `cutlass3x_sm100_..._64x64x16_...` 表示来自 NVIDIA 的 CUTLASS 模板库、面向 Blackwell（`sm100`）、分块尺寸 `64 × 64 × 16`。同一句 `a @ b`，PyTorch 在维度 128 和维度 2048 时会按张量形状分派给完全不同的核函数。

```quiz
单选：一个 CUDA 扩展只用 `-gencode arch=compute_80,code=sm_80` 编译（只有 SASS，没有 PTX）。它能在哪些卡上直接运行？
- [ ] 只能在 A100（8.0）上
- [x] A100（8.0）和 RTX 3090（8.6）可以，H100（9.0）不行
- [ ] 所有 compute capability 不低于 8.0 的卡
- [ ] H100 也可以，driver 会把 SASS 重新编译成 `sm_90`
> SASS 在同一主版本内向上兼容，8.0 的机器码能跑在 8.6 上；跨主版本不行。
> 能跨主版本的是 PTX，靠 driver JIT；这里没有嵌入 PTX，driver 也不会反编译 SASS，所以 H100 上会报 no kernel image。
```

## 延伸阅读

- [Stanford CS336 Lecture 5–6（GPU、TPU 与 Triton Kernel 课件与代码）](https://github.com/stanford-cs336/lectures)
- [NVIDIA H100 Tensor Core GPU Architecture 白皮书与 CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Triton 官方教程（vector add、fused softmax、matmul）](https://triton-lang.org/main/getting-started/tutorials/)
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)
- [How to Scale Your Model（JAX 团队）：GPU 与 TPU 章节](https://jax-ml.github.io/scaling-book/)

<details class="course-glossary">
<summary>术语速查</summary>

- `SM`：流式多处理器（Streaming Multiprocessor），GPU 芯片里可独立调度和计算的处理器模块。
- `Warp`：硬件调度的最小线程组，由 32 个编号连续的线程组成，每周期同步执行同一条指令。
- `Tensor Core`：SM 内专门做小矩阵乘加的硬件单元，吞吐远高于普通标量 CUDA 核心。
- `Shared Memory`：位于每个 SM 片上的高速 SRAM，与 L1 共用物理空间，但由程序显式管理驻留与排布。
- `算术强度`：总浮点运算次数除以总显存读写字节数，决定算子受限于显存带宽还是芯片算力。
- `Roofline 模型`：以算术强度为横轴、可达算力为纵轴的性能上限图，拐点等于峰值算力除以显存带宽。
- `算子融合`：把多个连续算子合并进单个核函数，中间结果留在寄存器，避免反复读写片外显存。
- `合并访存`：同一时刻一个 Warp 内相邻线程访问相邻显存地址，使硬件合并成最少的内存事务。
- `Bank Conflict`：共享内存按 32 个存储体分列，多个线程同时访问同一存储体的不同地址导致串行排队。
- `Tiling`：把大矩阵切成能放进片上共享内存的小块循环计算，把重复读取转移到片上完成。
- `Wave Quantization`：线程块总数略超 SM 整数倍时，多出的波次只有少量 SM 工作、其余空等造成的耗时跃升。
- `PTX / SASS`：PTX 是面向虚拟架构的 CUDA 中间汇编，可由驱动即时编译；SASS 是绑定具体显卡主版本的原生机器码。

</details>
