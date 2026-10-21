---
title: GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory
description: GPU 的 SM、warp、各级内存容量带宽与 roofline
type: 学习笔记
updated: 2026-10-22
source: NVIDIA A100 / H100 架构白皮书与 CUDA Programming Guide；FlashAttention-3 论文表 1
tags:
  - 学习笔记
  - GPU
  - AI-Infra
  - CUDA
---

# GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory

> **前置知识**：了解 CPU 的缓存层级（寄存器 → cache → 内存）会更容易理解本篇，可参考 [[05 Learning/01 CS 基础/课程笔记/CSAPP_完整课程笔记|CSAPP]] 中存储器层次结构的部分。

> [!abstract] 要点
> - GPU = 很多个 **SM**（H100 132 个）+ 全芯片共享的 **L2** + 片外 **HBM**；SM 里的 **Tensor Core** 提供绝大部分算力，算 exp 的 **SFU** 很少
> - 内存从近到远：寄存器 → shared memory / L1 → L2 → HBM，越近越快越小；H100 上 shared memory、L2、HBM 带宽约 31、12、3.35 TB/s
> - **L1 和 shared memory 是同一块片上 SRAM**：L1 由硬件管理，shared memory 由程序员管理；FlashAttention 说的 "SRAM" = shared memory + 寄存器
> - H100 每读 1 字节 HBM 要做约 **295 次** FLOPs 才不浪费算力；Tensor Core 比 exp 快约 **250 倍**
> - 高性能 kernel 做两件事：少碰 HBM；让 Tensor Core、SFU、搬运单元同时工作

---

## 1. 整体结构
```
┌──────────────────────────── GPU 芯片 ─────────────────────────────┐
│   ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐        ┌────┐                │
│   │ SM │ │ SM │ │ SM │ │ SM │ │ SM │  ...   │ SM │   ← 132 个 SM   │
│   └────┘ └────┘ └────┘ └────┘ └────┘        └────┘    (A100: 108)  │
│   ═══════════════ L2 Cache  50 MB（全芯片共享）══════════════       │
└──────────────────────────────┼─────────────────────────────────────┘
                               │  3.35 TB/s（A100 ~2 TB/s）
                ┌──────────────┴──────────────┐
                │   HBM（显存）  80 GB         │
                └─────────────────────────────┘
```
- **HBM**：显存。容量大、速度慢，模型权重、KV cache、中间张量都放这里
- **L2**：所有 SM 共享的缓存，由硬件自动管理
- **SM**（Streaming Multiprocessor）：真正做计算的单元，可以看成 132 个独立的小处理器

### A100 / H100 关键规格
| | A100 SXM4 | H100 SXM5 |
|---|---|---|
| SM 数 | 108 | 132 |
| 每 SM 寄存器 | 256 KB（64K 个 32 位寄存器） | 256 KB |
| 每 SM L1 + shared memory | 192 KB，shared 最多 164 KB | 256 KB，shared 最多 228 KB |
| shared memory 带宽 | 每 SM 每周期 128 B，全卡约 19 TB/s | 全卡约 31 TB/s |
| L2 | 40 MB | 50 MB，实测约 12 TB/s |
| HBM | 40 GB 版 1.56 TB/s；80 GB 版（HBM2e）2.04 TB/s | 80 GB HBM3，3.35 TB/s |
| BF16 Tensor Core（稠密） | 312 TFLOPs | 989 TFLOPs |
| 算力 / HBM 带宽 | ≈ 153 FLOPs/B | ≈ 295 FLOPs/B |
| 每 SM 最多驻留 | 64 个 warp（2048 线程） | 64 个 warp（2048 线程） |

- 容量从 HBM 到寄存器每级缩小 2–3 个数量级（80 GB → 50 MB → 每 SM 几百 KB），带宽每级大约快 2–4 倍（H100：3.35 → 12 → 31 TB/s），延迟每级差几倍到十几倍
- shared memory 带宽是按 32 bank × 4 B 每周期推出来的；L2 带宽 NVIDIA 没有给统一官方数字，12 TB/s 是 FA3 论文引用的实测值
- 全卡 shared memory 合计只有 20–30 MB，比 L2 还小：片上存储很快，但总量远远装不下一个 N×N 的注意力矩阵

## 2. 一个 SM 的内部
```
┌──────────────────────────── 一个 SM ─────────────────────────────┐
│  ┌─ 子分区 0 ─┐ ┌─ 子分区 1 ─┐ ┌─ 子分区 2 ─┐ ┌─ 子分区 3 ─┐     │
│  │ Warp 调度器│ │ Warp 调度器│ │ Warp 调度器│ │ Warp 调度器│     │
│  │ 寄存器 64KB│ │ 寄存器 64KB│ │ 寄存器 64KB│ │ 寄存器 64KB│     │
│  │ FP32 ×32   │ │ FP32 ×32   │ │ FP32 ×32   │ │ FP32 ×32   │     │
│  │ Tensor Core│ │ Tensor Core│ │ Tensor Core│ │ Tensor Core│     │
│  │ SFU ×4     │ │ SFU ×4     │ │ SFU ×4     │ │ SFU ×4     │     │
│  └────────────┘ └────────────┘ └────────────┘ └────────────┘     │
│  ┌──────── L1 Cache / Shared Memory（共 256 KB，可配置）─────────┐ │
│  │      其中最多 228 KB 可以划给 shared memory                   │ │
│  └───────────────────────────────────────────────────────────────┘ │
│  TMA（异步拷贝单元，Hopper 新增）                                 │
└───────────────────────────────────────────────────────────────────┘
```

| 部件 | 作用 |
|---|---|
| Warp 调度器 | 每个周期挑一个准备好的 warp，发射它的下一条指令 |
| 寄存器文件 | 最快的存储，存放线程的局部变量 |
| FP32 / INT 单元（CUDA Core） | 普通标量运算和 FMA（乘加） |
| **Tensor Core** | 专门做小矩阵乘，**GPU 绝大部分算力来自这里** |
| SFU / MUFU | 计算 exp、log、sin、rsqrt 等超越函数，数量少、吞吐低 |

---

## 3. 七种内存：各是什么、放在哪、谁能用

先区分两个维度：**物理上在哪**（片上 SRAM 还是片外 DRAM）、**编程上谁能看到**（线程、block 还是全部线程）。

```
            线程私有              block 内共享           全部线程共享
            ─────────            ────────────          ────────────
片上(快)    寄存器               Shared Memory          L2 Cache（硬件管理）
                                 L1 Cache（硬件管理）
                                 [Hopper] DSMEM：cluster 内跨 SM 共享
─────────────────────────────────────────────────────────────────────
片外(慢)    Local Memory         —                      Global Memory
            （寄存器放不下时溢出）                        Constant Memory
```

| 内存 | 物理位置 | 容量（H100） | 延迟 | 作用域 | 谁管理 |
|---|---|---|---|---|---|
| **寄存器** | SM 内 | 每 SM 256 KB（每线程最多 255 个 32 位寄存器） | ~1 周期 | 单个线程 | 编译器 |
| **Shared Memory** | SM 内 SRAM | 每 SM 最多 228 KB | ~20–30 周期 | 同一个 block | **程序员** |
| **L1 Cache** | 与 shared memory 同一块 SRAM | 256 KB 减去 shared memory 用掉的部分 | ~30 周期 | 单个 SM | 硬件 |
| **L2 Cache** | 芯片上，所有 SM 共用 | 50 MB（A100 40 MB） | ~200 周期 | 全芯片 | 硬件 |
| **Global Memory** | HBM | 80 GB | ~400–800 周期 | 全部线程，kernel 之间保留 | 程序员（`cudaMalloc`） |
| **Local Memory** | HBM（会被 L1/L2 缓存） | — | 同 HBM | 单个线程 | 编译器 |
| **Constant Memory** | HBM + 专用常量缓存 | 64 KB | 命中缓存时很快 | 全部线程，只读 | 程序员 |

- **寄存器**：线程的局部变量默认都在这里。FA 的累加器 $\tilde O$、$m$、$\ell$ 都放在寄存器里。每个线程用的寄存器越多，SM 上能同时驻留的线程就越少。
- **Local Memory**：名字里有"local"，但**物理上在 HBM**，很慢。两种情况会用到它：寄存器不够用而溢出（register spill）；线程内的数组用了运行时才知道的下标。编译输出里出现 `spill` 通常意味着性能问题。
- **Shared Memory**：用 `__shared__` 声明，同一个 block 内的线程都能读写，是线程之间协作的主要途径。下一节详细讲。
- **L1 Cache**：自动缓存当前 SM 对 global 和 local memory 的读取。**不同 SM 的 L1 之间不保持一致**：一个 SM 写入的数据，另一个 SM 的 L1 里可能还是旧值。
- **L2 Cache**：全芯片唯一的一致性缓存点，atomic 操作就在这里完成。多个 block 重复读同一份 K/V 时（FA2 的情况），大多会命中 L2。
- **Global Memory**：通常说的"显存"。PyTorch 张量的数据就在这里。一个 warp 的 32 个线程访问连续地址时，硬件会把这些访问合并成少数几次事务（**合并访存**，coalescing）；地址分散时就会浪费带宽。
- **Constant Memory**：适合"所有线程读同一个值"的场景，例如 kernel 参数。一个 warp 读同一地址时只需一次访问再广播。

补充两个新架构的内存：
- **DSMEM**（Hopper）：几个 block 组成一个 cluster，可以直接读写彼此 SM 上的 shared memory
- **TMEM**（Blackwell）：每个 SM 上专门给 Tensor Core 存放累加结果的内存，FA4 用到了它

```quiz
单选：编译 CUDA kernel 时看到大量 register spill，数据被放进了 Local Memory。为什么这通常意味着性能问题？
- [ ] Local Memory 在 SM 内部，但容量太小，会频繁替换
- [x] Local Memory 虽然名字叫 local，物理上在 HBM，访问它和访问显存一样慢
- [ ] Local Memory 是 block 内共享的，多个线程争用会产生 bank conflict
- [ ] Local Memory 是只读的，溢出的变量每次都要重新计算
> 正确：Local 指的是作用域（单个线程私有），不是物理位置。它在片外 HBM（会被 L1/L2 缓存），延迟比寄存器高两个数量级以上。
> 错项：在 SM 内、由程序员管理、block 内共享的是 shared memory；bank conflict 是 shared memory 的问题；Local Memory 可读写，溢出的变量是存进去再读回来，不是重新计算。
```

---

## 4. L1 Cache 和 Shared Memory 有什么区别

**同一块物理 SRAM，两种用法。** H100 每个 SM 有 256 KB（A100 192 KB），可以按配置划分：一部分作为 shared memory，剩下的作为 L1。默认每个 block 最多用 48 KB 静态 shared memory，要用更多需在 host 端调用 `cudaFuncSetAttribute` 申请动态 shared memory。

| | L1 Cache | Shared Memory |
|---|---|---|
| 谁决定放什么 | 硬件自动决定 | 程序员显式写代码搬入 |
| 什么时候被替换 | 硬件按策略淘汰，不可控 | 一直在，直到 block 结束 |
| 代码里怎么用 | 不用写，正常读 global memory 就会经过 | `__shared__` 声明，自己写读写逻辑 |
| 数据排布 | 按缓存行（128 字节） | 完全自定义（可以转置、swizzle） |
| 典型用途 | 不规则访问、偶尔复用的数据 | 已知会被反复使用、需要线程协作的数据块 |

类比：
- **L1** 像浏览器缓存，自动保存最近访问过的东西，但不能确定下次还在不在
- **Shared memory** 像桌上的草稿纸，写什么、写在哪、什么时候擦掉，都由使用者自己决定

**为什么高性能 kernel（包括 FlashAttention）用 shared memory 而不是靠 L1：**
1. **保证数据留在片上**：一块 K 要被 block 内所有 warp 反复使用，L1 可能中途把它淘汰
2. **线程协作加载**：128 个线程各搬一部分，合起来就是完整的一块，然后所有线程都能读到全部数据
3. **可以控制排布**：可以按 Tensor Core 需要的格式排列数据，并避免 bank conflict
4. **Hopper 的 TMA 和 WGMMA 都直接读写 shared memory**

一个最小例子（分块矩阵乘中把数据载入 shared memory）：
```cpp
__global__ void matmul_tile(const float* A, const float* B, float* C, int N) {
    __shared__ float As[32][32];          // 整个 block 共享
    __shared__ float Bs[32][32];
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.f;                      // 在寄存器里
    for (int t = 0; t < N; t += 32) {
        As[threadIdx.y][threadIdx.x] = A[row * N + t + threadIdx.x];  // 每个线程搬一个数
        Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * N + col];
        __syncthreads();                  // 等整块都搬完
        for (int k = 0; k < 32; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];   // 每个数被复用 32 次
        __syncthreads();                  // 等大家都用完再覆盖
    }
    C[row * N + col] = acc;
}
```
从 HBM 读一次，在 shared memory 里被复用 32 次，算术强度提高了 32 倍。FlashAttention 的分块也是同样的思路。

```quiz
多选：高性能 kernel（如 FlashAttention）把要反复使用的数据块显式放进 shared memory，而不是依赖 L1 自动缓存。下面哪些是真正的原因？
- [x] L1 由硬件按策略淘汰，反复要用的 K 块可能中途被换出去；shared memory 里的数据一直在，直到 block 结束
- [x] 一个 block 的线程可以各搬一部分、协作加载，之后所有线程都能读到整块数据
- [ ] shared memory 用的是比 L1 更快的另一种 SRAM
- [x] 可以自己安排数据排布（转置、swizzle），满足 Tensor Core 的格式并避开 bank conflict
- [ ] shared memory 可以被所有 SM 上的 block 共同访问，方便跨 block 通信
> 正确：可控的驻留、线程协作、可控的排布，这三点是显式管理的好处；Hopper 的 TMA 和 WGMMA 也直接读写 shared memory。
> 错项：L1 和 shared memory 是同一块物理 SRAM，只是管理方式不同；shared memory 的作用域是同一个 block，不能跨 SM 共享（Hopper 的 DSMEM 也只限 cluster 内）。
```

### Bank Conflict（为什么要 swizzle）
Shared memory 被分成 **32 个 bank**，每个 bank 宽 4 字节，地址按 4 字节依次轮流分到各个 bank。一个 warp 的 32 个线程如果各自访问不同的 bank，一个周期就能完成；如果多个线程访问同一个 bank 的不同地址，就只能排队依次完成，这叫 **bank conflict**。

典型场景：按列读取一个 `[32][32]` 的 float 数组时，同一列的 32 个元素恰好落在同一个 bank 上，形成 32 路冲突。解决办法：
- 补一列：`__shared__ float s[32][33];`，让每一行错开一个 bank
- **swizzle**：用异或打乱列地址，CUTLASS、FA3 和 TMA 都用这种方式

```quiz
单选：一个 warp 按列读取 `__shared__ float s[32][32]` 的同一列时会产生 32 路 bank conflict。把它声明成 `s[32][33]` 为什么能解决？
- [ ] 多出的一列让数组总容量更大，bank 数量也随之增加
- [x] 每行多一个 float（4 字节），同一列相邻两行的地址错开一个 bank，32 个元素落在 32 个不同 bank 上
- [ ] 第 33 列专门用来存放 bank 的锁，避免线程争用
- [ ] 33 是奇数，硬件会自动切换成广播模式
> 正确：bank 按 4 字节轮流分配，共 32 个。行宽 32 个 float 时，同一列每行恰好相差 32 个 bank，又回到同一个 bank；行宽改成 33，每行错开 1 个 bank。
> 错项：bank 数量是硬件固定的 32 个；补的那列只是占位，不存任何控制信息；广播只发生在多个线程读同一地址时，与奇偶无关。
```

---

## 5. 软件概念如何映射到硬件
```
软件                         硬件
─────────────────────────────────────────────────────
Grid（一次 kernel 启动）  →  整块 GPU
  └ Block（线程块 / CTA） →  分配到某一个 SM（一个 SM 可同时运行多个 block）
      └ Warp（32 个线程） →  调度的基本单位，由一个子分区执行
          └ Thread        →  占用若干寄存器
```
1. **Warp 是真正的执行单位**：32 个线程同时执行同一条指令（SIMT）。走了不同的分支只能先后执行（warp divergence）：例如 `if (threadIdx.x % 2)` 让同一 warp 里一半线程走 if、一半走 else，两段代码串行执行，吞吐减半。按 warp 粒度分支（如 `if (threadIdx.x / 32 == 0)`）就没有这个代价
   - 每个 SM 有 4 个子分区，各有一个 warp 调度器，每周期各发射一条 warp 指令；一个 block 最多 1024 个线程（32 个 warp）
2. **一个 block 只能留在一个 SM 上**，所以 block 内才能通过 shared memory 通信；block 之间不能直接通信
3. **靠切换 warp 隐藏延迟**：一个 warp 等 HBM 数据时，调度器立刻切换到另一个准备好的 warp。所以 SM 上要驻留足够多的 warp（H100 每 SM 最多 64 个），这个比例叫占用率（occupancy）
4. **资源相互制约**：寄存器和 shared memory 总量固定。每个线程用得越多，能驻留的 warp 越少。FA 选块大小 $B_r$、$B_c$ 主要就是在权衡这一点

```quiz
多选：关于软件概念到 GPU 硬件的映射，下面哪些说法正确？
- [x] 一个 block 只会运行在一个 SM 上，所以 block 内的线程能通过 shared memory 通信
- [ ] 一个 warp 里的线程可以各自独立执行不同指令，分支不会带来额外开销
- [x] 一个 warp 等 HBM 数据时，调度器切到另一个就绪的 warp 来隐藏延迟，所以 SM 上要驻留足够多的 warp
- [x] 每个线程用的寄存器越多，SM 上能同时驻留的 warp 越少
- [ ] 不同 block 之间可以直接读写对方的 shared memory 来交换数据
> 正确：block 固定在一个 SM 上；靠切换 warp 隐藏延迟（占用率）；寄存器和 shared memory 总量固定，用量和驻留 warp 数互相制约。
> 错项：warp 是 SIMT 执行，32 个线程同时执行同一条指令，走不同分支只能先后执行（warp divergence）；block 之间不能直接通信（Hopper 的 DSMEM 是 cluster 内的特例）。
```

---

## 6. Roofline：算力和带宽的比值
H100：BF16 Tensor Core 约 989 TFLOPs，HBM 3.35 TB/s
$$
\frac{989\times10^{12}}{3.35\times10^{12}} \approx 295\ \text{FLOPs/Byte}
$$
**每从 HBM 读 1 字节，要做约 300 次运算，Tensor Core 才不会闲着。** 每字节数据对应的运算次数叫**算术强度**。A100 的这个比值是 312 / 2.04 ≈ 153 FLOPs/Byte：H100 算力涨了约 3 倍、带宽只涨了约 1.6 倍，同一个 kernel 在新卡上更容易变成 memory-bound。

例子：fp16 的 $N\times N$ 矩阵乘读写约 $3\cdot 2N^2$ 字节，做 $2N^3$ 次运算，算术强度约 $N/3$；N=4096 时约 1365，远高于 295，是计算受限。逐元素加法每 6 字节（读 2 个 fp16、写 1 个）做 1 次运算，算术强度约 0.17，是访存受限。

- **访存受限**（memory-bound）：算术强度低于这个值。softmax、LayerNorm、逐元素操作
- **计算受限**（compute-bound）：算术强度高于这个值。大矩阵乘

标准 attention：两次矩阵乘本身是计算受限的，但中间的 softmax 要把 $N\times N$ 矩阵写进 HBM 再读回来，这一步是访存受限，拖慢了整体。

```quiz
单选：同一个算术强度约 200 FLOPs/Byte 的 kernel，分别跑在 A100（约 153 FLOPs/Byte）和 H100（约 295 FLOPs/Byte）上，它分别属于什么类型？
- [x] 在 A100 上是 compute-bound，在 H100 上是 memory-bound
- [ ] 在两张卡上都是 compute-bound，算术强度只取决于 kernel 本身
- [ ] 在 A100 上是 memory-bound，在 H100 上是 compute-bound
- [ ] 无法判断，要看 SM 数量
> 正确：判断标准是 kernel 的算术强度和硬件的算力带宽比谁大。200 高于 A100 的 153，低于 H100 的 295。
> 错项：算术强度确实只取决于 kernel，但是否受限要和具体硬件的比值比较；方向反了的选项把两张卡的比值记反了；SM 数量已经体现在峰值算力里。
```

## 7. exp 很慢
H100 单个 SM 每个时钟周期的大致吞吐：

| 单元 | 吞吐 |
|---|---|
| Tensor Core（BF16） | ~4096 FLOPs |
| FP32 单元 | 128 个 FMA = 256 FLOPs |
| SFU（exp） | ~16 次 |

**Tensor Core 比 exp 快约 250 倍。** 换成全卡数字：989 TFLOPs 对 3.9 TFLOPs（16 × 132 SM × 1.83 GHz）。 attention 中矩阵乘的计算量随 head dim $d$ 增长，而 exp 的次数与 $d$ 无关。$d=128$ 时两者耗时已在同一量级，不做重叠的话 Tensor Core 会大量等待。

```quiz
单选：在 H100 上（算力与带宽之比约 295 FLOPs/Byte），一个逐元素的 GELU 每读写几个字节只做几次运算。优化它最该从哪里入手？
- [ ] 改用 Tensor Core 计算，提高峰值算力
- [x] 它是 memory-bound，应该减少 HBM 读写，例如和前后的算子融合成一个 kernel
- [ ] 它是 compute-bound，应该减少 FLOPs
- [ ] 增大 batch size，让它变成 compute-bound
> 正确：算术强度远低于 295，时间都花在等数据上，省访存（kernel fusion、少写中间结果）才有效。
> 错项：Tensor Core 只加速矩阵乘，对逐元素操作没用，而且瓶颈本来就不在算力；增大 batch 时数据量和运算量同比增长，算术强度不变。
```

---

## 8. 对应回 FlashAttention
| 版本 | 针对的硬件问题 | 做法 |
|---|---|---|
| FA1 | HBM 慢，$N\times N$ 矩阵往返显存（§3、§6） | 分块，$S$、$P$ 留在 SRAM，不写回 HBM |
| FA2 | SM 没用满；warp 之间要通过 shared memory 交换数据（§5） | 在序列方向并行；按 Q 切分给 warp，免去通信 |
| FA3 | Hopper 有 TMA、异步 WGMMA；exp 跟不上 Tensor Core（§7） | warp 特化 + TMA 搬运；ping-pong 让 softmax 与 GEMM 重叠 |
| FA4 | Blackwell Tensor Core 再翻倍，SFU 成为最大瓶颈 | 用 FMA 多项式近似分担 exp；减少 rescale |

详见 [[05 Learning/03 AI & LLM/概念速记/FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell|FA1–4 演进]]。

---

## 相关
- [[05 Learning/03 AI & LLM/概念速记/FlashAttention · 分块 + online softmax + 重计算|FlashAttention · 分块 + online softmax + 重计算]]
- [[05 Learning/03 AI & LLM/概念速记/FlashAttention 1–4 演进 · online softmax 到 Hopper、Blackwell|FlashAttention 1–4 演进]]
- [[05 Learning/03 AI & LLM/CS336/CS336 L5 · GPU 与 TPU|CS336 L5 · GPU 与 TPU]] · [[05 Learning/03 AI & LLM/CS336/CS336 L6 · Kernel 与 Triton|CS336 L6 · Kernel 与 Triton]]
