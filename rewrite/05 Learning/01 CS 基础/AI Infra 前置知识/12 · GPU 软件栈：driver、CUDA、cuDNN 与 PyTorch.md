---
title: GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch
description: GPU 软件栈分层、版本与架构兼容、常见 CUDA 报错排查
tags:
  - AI-Infra
  - CUDA
  - PyTorch
  - Linux
updated: 2026-10-22
---

# 12 · GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch

> **前置知识**：知道什么是动态库和 ABI（[[05 Learning/01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|编译、链接与动态库]]），会用 pip 和 venv；GPU 硬件见 [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级]]，查 GPU 进程、释放显存见 [[05 Learning/01 CS 基础/AI Infra 前置知识/11 · Linux 进程、信号与资源查看|Linux 进程、信号与资源查看]]。

> [!abstract] 要点
> - 从下到上四层：**driver**（内核模块 + `libcuda`）→ **CUDA runtime / toolkit**（`libcudart`、`nvcc`）→ **cuDNN、cuBLAS、NCCL** 等库 → **PyTorch**。`nvidia-smi` 的 "CUDA Version" 是 driver **最高能支持**的 CUDA 版本；PyTorch 的 CUDA wheel 自带 runtime，只有编译扩展才需要 `nvcc`。
> - 两条兼容规则：wheel 的 CUDA 版本不能高于 driver 支持的版本；wheel 里要有这张卡架构（compute capability）的 SASS，或者有能 JIT 编译的 PTX，否则报 `no kernel image is available`。
> - 容器隔离用户态的一切，但**不隔离 driver**：driver 来自宿主机。
> - `CUDA_VISIBLE_DEVICES` 在 CUDA 初始化时读一次，并把可见的卡从 0 重新编号；要在启动进程时设，不能在用过 CUDA 之后改。
> - `CUDA out of memory` 要分清"张量真的太多"和"缓存里有空闲但碎片化"：前者降 batch / 混合精度 / checkpointing，后者试 `expandable_segments:True`。

## 1. 四层各管什么

| 层 | 是什么 | 在哪里 / 怎么看 |
|---|---|---|
| NVIDIA driver | 内核模块（直接和 GPU 硬件打交道）+ 用户态库 `libcuda.so`（CUDA driver API） | 随驱动安装；`nvidia-smi` 显示 Driver Version |
| CUDA toolkit | 编译器 `nvcc`、头文件、运行时库 `libcudart`（CUDA runtime API，程序调用的 `cudaMalloc` 等都在这里） | 通常在 `/usr/local/cuda`；`nvcc --version` |
| 加速库 | cuBLAS（矩阵乘）、cuDNN（卷积、归一化等神经网络算子）、NCCL（多卡之间的 all-reduce 等集合通信） | 各自独立的 `.so` 文件 |
| PyTorch | 调用上面的库，把 `a @ b` 变成 GPU 上的 kernel | `torch.__version__`、`torch.version.cuda` |

**driver 和 toolkit 是两样东西**：driver 让系统能用这块卡，toolkit 是开发 CUDA 程序的工具和库，一台机器可以只有 driver。`nvidia-smi` 随 driver 安装，右上角的 **CUDA Version** 是这个 driver 最高支持的 CUDA 版本；`nvcc --version` 才是 toolkit 的版本，它可以更低，也可以根本不存在。

调用链：PyTorch 调 `libcudart`（runtime API），`libcudart` 再调 `libcuda`（driver API），`libcuda` 通过内核模块操作硬件。runtime 是跟着程序走的（打包在 wheel 里），driver 是跟着机器走的，这就是下面兼容规则的来源。

```quiz
单选：一台服务器上 `nvidia-smi` 右上角显示 `CUDA Version: 12.4`，但 `nvcc --version` 报 `command not found`。下面哪个说法正确？
- [ ] driver 没装好，所以 nvcc 找不到
- [ ] 这台机器装了 CUDA 12.4 toolkit，只是不在 PATH 里
- [x] driver 最高支持 CUDA 12.4；机器上可能根本没装 toolkit，但这不妨碍运行自带 CUDA runtime 的 PyTorch wheel
- [ ] 必须先装 CUDA 12.4 toolkit，PyTorch 才能用 GPU
> `nvidia-smi` 能正常输出说明 driver 工作正常；它显示的 CUDA Version 是 driver 的能力上限，不代表装了 toolkit。
> `nvcc` 属于 toolkit，只有编译 CUDA 代码时才需要。PyTorch 的 CUDA wheel 自带 runtime 库，运行时只依赖 driver。
```

## 2. PyTorch wheel 里自带了什么

在 Linux 上用 pip 装 CUDA 版 PyTorch 时，`libcudart`、cuBLAS、cuDNN、NCCL 都会作为依赖一起装进 venv（通常是一批 `nvidia-*` 开头的 pip 包）。所以：

- `torch.version.cuda` 是这个 wheel **编译时用的、自带的** CUDA runtime 版本，不是系统 `/usr/local/cuda` 的版本。
- CUDA 版本由安装来源决定：PyTorch 官网给每个 CUDA 版本一个 wheel 索引（形如 `https://download.pytorch.org/whl/cu1xx`），这类 wheel 的 `torch.__version__` 带 `+cu1xx` 后缀。
- macOS 上的 wheel 没有 CUDA，用 Apple GPU 的后端叫 **MPS**（Metal Performance Shaders）。
- 只有编译**自己的** CUDA 扩展（`torch.utils.cpp_extension`、从源码装 flash-attn 之类的包）时才需要系统 toolkit，此时 `nvcc` 的主版本要和 `torch.version.cuda` 一致，否则编译阶段会报版本不匹配，或者链接后出现 `undefined symbol`（原因见 [[05 Learning/01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|编译、链接与动态库]]）。

## 3. 版本兼容规则

1. **driver 向后兼容**：新 driver 能运行用旧 CUDA 版本编译的程序。所以升级 driver 一般是安全的，不需要重装 PyTorch。
2. **runtime 不能比 driver 新**：程序（或 wheel）自带的 CUDA runtime 版本，必须 ≤ `nvidia-smi` 显示的 CUDA Version。反过来就会出现 `CUDA driver version is insufficient for CUDA runtime version` 一类报错，或者 `torch.cuda.is_available()` 直接返回 `False`。原因是新 runtime 会调用老 driver 里还不存在的接口。
3. **同一大版本内有余地**：CUDA 11 起有 minor version compatibility，同一大版本里较新小版本编译的程序大多也能在较老 driver 上跑，但部分新特性不可用，而且依赖 PTX JIT（第 4 节）的代码不受这条保护：老 driver 不认识新 toolkit 生成的 PTX，会报 PTX 由不支持的工具链编译一类的错误。选版本时按第 2 条最稳妥。
4. **GPU 架构也要匹配**：wheel 里的 kernel 是针对一组 GPU 架构编译的，机制见第 4 节。

选 PyTorch：先看 `nvidia-smi` 的 CUDA Version，再挑 CUDA 版本不高于它、且支持你这张卡架构的 wheel。

```quiz
单选：`nvidia-smi` 显示 `CUDA Version: 12.1`。下面哪个 PyTorch wheel 最可能出问题？
- [ ] `torch.version.cuda` 为 `11.8` 的 wheel
- [ ] `torch.version.cuda` 为 `12.1` 的 wheel
- [x] `torch.version.cuda` 为 `12.8` 的 wheel
- [ ] CPU 版 wheel 会让 driver 崩溃
> driver 支持到 12.1，wheel 自带的 runtime 是 12.8，比 driver 新。即使有同一大版本内的兼容余地，也可能有功能用不了，是三个里唯一有风险的。
> 11.8 和 12.1 都不高于 driver 支持的版本，可以运行。CPU 版 wheel 根本不调用 driver，只是用不了 GPU，不会让 driver 崩溃。
```

## 4. Compute capability、PTX / SASS 与 JIT

**compute capability**（计算能力，简称 CC）是 NVIDIA 给每代 GPU 架构的版本号 `X.Y`：主版本 X 对应一代架构，次版本 Y 是这一代里的变体。编译器里写成 `sm_XY`（SASS 目标）或 `compute_XY`（PTX 目标）。它决定这张卡支持哪些指令（比如 Tensor Core 的 bf16、FP8、Hopper 的 TMA），所以 kernel 要按它编译。

| CC | 编译目标 | 架构 | 常见卡 |
|---|---|---|---|
| 7.0 | `sm_70` | Volta | V100 |
| 7.5 | `sm_75` | Turing | T4、RTX 20 系 |
| 8.0 | `sm_80` | Ampere | A100 |
| 8.6 | `sm_86` | Ampere | A10、RTX 30 系 |
| 8.9 | `sm_89` | Ada Lovelace | L4、L40、RTX 40 系 |
| 9.0 | `sm_90` | Hopper | H100、H200 |
| 10.0 | `sm_100` | Blackwell（数据中心） | B200 |
| 12.0 | `sm_120` | Blackwell（消费级 / 工作站） | RTX 50 系 |

在 PyTorch 里：`torch.cuda.get_device_capability()` 返回当前卡的 `(X, Y)`，`torch.cuda.get_arch_list()` 返回这个 wheel 编译进去的架构列表。本机（macOS，不含 CUDA 的构建）真实运行：

```bash
$ python -c "import torch; print(torch.cuda.get_arch_list())"
[]
```

空列表说明这个构建没有编译任何 CUDA 架构；Linux CUDA 版 wheel 会返回一串 `sm_XY`（可能还带 `compute_XY`），具体内容随版本变化。

**PTX 和 SASS**：`nvcc` 编译 `.cu` 分两步：

1. 先生成 **PTX**：一种虚拟的 GPU 汇编（中间表示），针对 `compute_XY` 这个"虚拟架构"，不能直接在硬件上跑。
2. 再由 `ptxas` 把 PTX 编译成 **SASS**：某个具体架构 `sm_XY` 的真实机器码，打包成 cubin。

一个可执行文件或 `.so` 里可以同时放多份 SASS 和 PTX，这个容器叫 **fatbin**。用 `-gencode` 逐项指定：

```bash
# code=sm_XX 放 SASS（直接能跑），code=compute_XX 放 PTX（留给未来的卡 JIT）
nvcc kernel.cu -o kernel \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_90,code=compute_90

# 查看 fatbin 里实际有哪些 SASS 和 PTX
cuobjdump --list-elf --list-ptx kernel
```

**加载时怎么选**：driver 启动 kernel 时按以下顺序找：

- 有和这张卡匹配的 SASS 就直接用。SASS 在**同一主版本内向上兼容**：`sm_80` 的 SASS 能跑在 8.6、8.9 的卡上，但不能跑在 9.0 上，也不能反过来（`sm_86` 不能跑在 8.0 上）。
- 没有可用 SASS 时，找 CC 不高于这张卡的 PTX，由 driver 当场 **JIT 编译**成这张卡的 SASS。PTX 可以向任意更新的架构编译，所以带上最新架构的 PTX 是给"未来的卡"留后路。
- 两者都没有：报 `no kernel image is available for execution on the device`（第 8 节）。

**JIT 的代价**：第一次运行时要编译所有用到的 kernel，PyTorch 这种体量可能让启动慢上好几分钟；结果缓存在 `~/.nv/ComputeCache`（大小由 `CUDA_CACHE_MAXSIZE` 控制），第二次就快了。容器每次启动缓存都是空的，会重复付这个代价。另外，带 `a` 后缀的目标（如 `sm_90a`，Hopper 专有指令 wgmma 等需要它）不向上兼容，用了这类特性的 kernel 只能跑在对应的卡上。

**`TORCH_CUDA_ARCH_LIST`**：用 `torch.utils.cpp_extension` 或 `setup.py` 编译 CUDA 扩展时，指定要为哪些架构生成代码，写法是 CC 数字，加 `+PTX` 表示额外嵌入该架构的 PTX：

```bash
# 为 A100、H100 生成 SASS，并嵌入 9.0 的 PTX 给更新的卡 JIT
TORCH_CUDA_ARCH_LIST="8.0;9.0+PTX" pip install --no-build-isolation .
```

不设时按编译机上检测到的 GPU 来编译。坑：在没有 GPU 的构建机或只有 A100 的机器上编好再拿去 H100 跑，就可能缺 SASS 也缺 PTX。列的架构越多，编译越慢、二进制越大。

```quiz
单选：一个 CUDA 扩展用 `-gencode arch=compute_80,code=sm_80` 编译（只有 SASS，没有 PTX）。下面哪张卡上能直接运行？
- [ ] 只能在 A100（8.0）上运行，其他卡都不行
- [x] A100（8.0）和 RTX 3090（8.6）可以，H100（9.0）不行
- [ ] 所有 CC 不低于 8.0 的卡都可以
- [ ] H100 可以，driver 会把 SASS 重新编译成 `sm_90`
> SASS 在同一主版本内向上兼容，`sm_80` 的机器码能跑在 8.x 中更高次版本的卡上；跨主版本（9.0）不行。
> 能跨主版本向前兼容的是 PTX，靠 driver JIT；这里没有嵌入 PTX，driver 也不会反编译 SASS，所以 H100 上会报 no kernel image。
```

## 5. venv、conda、容器分别隔离哪一层

| 工具 | 隔离到哪一层 | 不隔离什么 |
|---|---|---|
| venv | Python 包，包括 torch 和 pip 装的 `nvidia-*` 库 | 系统 toolkit、driver、内核 |
| conda | Python 包 + 非 Python 的库（可以在环境里装 `cuda-toolkit`、`cudnn` 等 conda 包，包括 `nvcc`） | driver、内核 |
| 容器（Docker） | 整个用户态：系统库、toolkit、Python 环境都在镜像里 | **driver 和内核**：容器和宿主机共用一个内核，内核模块只能在宿主机上装 |

容器想用 GPU，需要宿主机装 driver 和 **nvidia-container-toolkit**。用 `docker run --gpus all ...` 启动时，它把宿主机的 GPU 设备文件（`/dev/nvidia*`）和 driver 的用户态库（`libcuda.so` 等）挂进容器。所以在容器里运行 `nvidia-smi` 看到的是**宿主机的 driver 版本**；镜像里的 CUDA 版本（比如 `nvidia/cuda:12.x` 系列基础镜像）同样不能高于这个 driver 支持的版本。容器的 CPU、内存、`/dev/shm` 限制见 [[05 Learning/01 CS 基础/AI Infra 前置知识/11 · Linux 进程、信号与资源查看|Linux 进程、信号与资源查看]] 的 cgroup 一节。

```quiz
多选：一个基于 CUDA 12.8 镜像构建的容器，放到宿主机 driver 只支持 CUDA 12.2 的服务器上跑，`torch.cuda.is_available()` 是 `False`。下面哪些说法正确？
- [x] 容器不隔离 driver，容器内用的是宿主机的 driver
- [x] 镜像里的 CUDA runtime 比宿主机 driver 支持的版本新，违反兼容规则
- [ ] 在 Dockerfile 里 `apt install` 一个新 driver 就能解决
- [x] 可以换成 CUDA 版本不高于 12.2 的镜像和 wheel，或者升级宿主机的 driver
> driver 的内核模块在宿主机上，nvidia-container-toolkit 只是把它的用户态库挂进容器，所以容器内的 CUDA 版本要服从宿主机 driver。
> 在镜像里装 driver 没有用：容器不能加载自己的内核模块，而且用户态库和内核模块版本必须一致。
```

## 6. CUDA_VISIBLE_DEVICES

**是什么**：一个环境变量，列出这个进程能看到哪几张 GPU（用 `nvidia-smi` 里的编号或 GPU UUID），逗号分隔。

**为什么**：一台 8 卡机上同时跑多个任务时，用它把每个任务限制在指定的卡上，而不用改代码里的 `cuda:N`。`torchrun`、Slurm、Kubernetes 的 GPU 分配本质上也是给每个进程设这个变量（或在容器层面只挂进指定的卡）。

**怎么工作**：

- **重新编号**：`CUDA_VISIBLE_DEVICES=2,3` 时，进程里只有两张卡，编号变成 `cuda:0`（物理 2 号）和 `cuda:1`（物理 3 号）。代码里写 `cuda:0` 就是物理 2 号卡。
- **空字符串**：`CUDA_VISIBLE_DEVICES=""` 时进程看不到任何 GPU，`torch.cuda.is_available()` 为 `False`。这和"没设置"（看到全部卡）不同，常是 shell 脚本里变量为空导致的意外。
- **只在初始化时读一次**：CUDA driver 在进程里第一次初始化（`cuInit`）时读取它，之后再改不生效。PyTorch 是懒初始化的，`import torch` 本身不初始化 CUDA；第一次分配 CUDA 张量会初始化，`torch.cuda.is_available()` 的默认实现也会（它调用 `cudaGetDeviceCount`，内部触发 `cuInit`）。而 `torch.cuda.device_count()` 在初始化前优先走 NVML 查询、不缓存结果，不会把变量"定住"。规则记不住也没关系：在启动命令里设（`CUDA_VISIBLE_DEVICES=0 python train.py`），或在脚本最开头、`import torch` 之前写 `os.environ[...]`（有些第三方库 import 时就会初始化 CUDA）。在已经初始化过 CUDA 的进程里改无效，而且不会报错。
- **编号顺序**：CUDA 默认按"最快的卡在前"排序，可能和 `nvidia-smi`（按 PCI 总线顺序）不一致。混用不同型号的卡时设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，两边编号才对得上。

`examples/linux/cuda_visible_devices.py` 用常见的"每张卡起一个子进程"写法，给每个子进程传不同的值。本机真实输出（没有 CUDA，所以设备数都是 0；它演示的是环境变量随子进程启动传进去的方式）：

```text
  CUDA_VISIBLE_DEVICES='<未设置>'  -> torch.cuda.device_count()=0
  CUDA_VISIBLE_DEVICES=''       -> torch.cuda.device_count()=0
  CUDA_VISIBLE_DEVICES='0'      -> torch.cuda.device_count()=0
  CUDA_VISIBLE_DEVICES='2,3'    -> torch.cuda.device_count()=0
```

在一台 4 卡 Linux 机器上，按 CUDA 的规则这四行应分别是 4、0、1、2。

> 坑：`nvidia-smi` 不受 `CUDA_VISIBLE_DEVICES` 影响，始终显示全部卡和物理编号。看到"我的进程跑在 2 号卡上"时，代码里它其实叫 `cuda:0`。

```quiz
单选：8 卡机器上，脚本开头先执行了 `torch.cuda.is_available()`，然后才写 `os.environ["CUDA_VISIBLE_DEVICES"] = "3"`，接着 `torch.zeros(1, device="cuda:0")`。张量在哪张物理卡上？
- [ ] 物理 3 号卡，因为环境变量已经改成了 3
- [x] 物理 0 号卡，CUDA driver 已经初始化过，后改的环境变量不生效
- [ ] 报错，因为改了 `CUDA_VISIBLE_DEVICES` 之后 `cuda:0` 不存在
- [ ] 物理 3 号卡，但要等下一次 `device_count()` 调用后才切换
> `is_available()` 默认调用 `cudaGetDeviceCount`，会触发 `cuInit`，变量在那一刻已经被读过；之后修改 `os.environ` 不会让 CUDA 重新枚举设备，也不报错，所以 `cuda:0` 仍是物理 0 号。
> 想限制到 3 号卡，要在启动命令里设，或在 `import torch` 之前设；设好后 `cuda:0` 才会指向物理 3 号。
```

## 7. 固定的诊断顺序

环境出问题时，从底层往上逐层确认，每一步都排除一层：

1. **`nvidia-smi`**：报错 → driver 层问题（没装、装坏、内核升级后模块没重新编译），上层什么都做不了。正常就记下 Driver Version 和 CUDA Version。
2. **`python -c "import torch; print(torch.cuda.is_available())"`**：`False` 时继续第 3 步。另外检查环境变量 `CUDA_VISIBLE_DEVICES`（第 6 节），它为空字符串时进程看不到任何 GPU。
3. **`torch.version.cuda`**：`None` → 装的是 CPU 版 wheel，重装 CUDA 版；有版本号 → 和第 1 步的 CUDA Version 比较，高于它就是兼容规则问题。
4. **真算一次**：GPU 上做 matmul 并和 CPU 比较。`is_available()` 为 `True` 只说明找到了设备，架构不匹配、库加载失败要到第一次跑 kernel 才暴露。
5. **分布式 / NCCL**：单卡没问题、多卡卡住或报错时，确认 `torch.distributed.is_nccl_available()`，用 `NCCL_DEBUG=INFO` 环境变量运行，看 NCCL 打印的初始化日志定位是哪一步失败（第 8 节）。

### 在本机（macOS，Apple Silicon）上真实运行

`examples/linux/gpu_diagnose.py` 按上面的顺序打印各项，CUDA 不可用时回退到 MPS 做 matmul，最后故意用一次 `device="cuda"` 看报错。

用 torch 2.14 运行的真实输出：

```text
platform              : Darwin arm64
torch.__version__     : 2.14.1
torch.version.cuda    : None
cuda.is_available()   : False
cudnn.is_available()  : False
mps.is_built()        : True
mps.is_available()    : True
matmul on mps        : max |diff| vs CPU = 0.00e+00
dist.is_available()   : True
nccl available        : False
gloo available        : True
torch.zeros(device='cuda') -> AssertionError: Torch not compiled with CUDA enabled
```

逐行解读：

- `torch.__version__` 没有 `+cu` 后缀，`torch.version.cuda` 是 `None`：这是不含 CUDA 的构建，对应第 3 步的"CPU 版 wheel"情况。
- CUDA 和 cuDNN 都不可用；强行用 `device="cuda"` 得到 `Torch not compiled with CUDA enabled`。Linux 上看到这句，说明装错了 wheel，和 driver 无关。
- MPS 可用，一次 256×256 matmul 在 MPS 上的结果和 CPU 一致，第 4 步通过。
- 分布式模块可用，但只有 gloo（CPU 上的通信后端），没有 NCCL。

**在 Linux + NVIDIA 机器上，正常的环境应该看到**：`torch.__version__` 通常带 `+cu` 后缀；`torch.version.cuda` 是一个形如 `12.x` 的字符串，且不高于 `nvidia-smi` 的 CUDA Version；`cuda.is_available()` 和 `cudnn.is_available()` 为 `True`，脚本会打印 GPU 型号和一个整数形式的 cuDNN 版本号；matmul 在 `cuda` 上运行，和 CPU 的差值很小但通常不为 0（累加顺序不同）；`mps` 为 `False`；`nccl available` 为 `True`。

```quiz
单选：Linux 服务器上 `nvidia-smi` 正常，但 `torch.version.cuda` 输出 `None`。最可能的原因是？
- [ ] driver 版本太旧
- [x] 安装的是不含 CUDA 的 PyTorch 构建，需要按 CUDA 版本重新安装
- [ ] 没有安装系统 CUDA toolkit
- [ ] `CUDA_VISIBLE_DEVICES` 设成了空
> `torch.version.cuda` 记录的是 wheel 编译时绑定的 CUDA 版本，`None` 说明这个构建里根本没有 CUDA，和 driver、toolkit、环境变量都无关。
> driver 太旧或 `CUDA_VISIBLE_DEVICES` 为空会让 `is_available()` 为 `False`，但 `torch.version.cuda` 仍有版本号；系统 toolkit 不影响自带 runtime 的 wheel。
```

## 8. 常见报错与排查

### CUDA 报错是异步的

kernel 启动是异步的：CPU 把 kernel 放进队列就继续往下执行，kernel 里出的错（越界访问、断言失败）要到之后某次同步时才报出来，所以 Python 栈指向的那一行往往不是出错的那一行。排查时设 `CUDA_LAUNCH_BLOCKING=1`，让每次 kernel 启动都同步等待，报错就会落在真正出错的调用上（会很慢，只用于调试）。

### `CUDA out of memory`

**缓存分配器**：`cudaMalloc` / `cudaFree` 很慢，而且会让 GPU 同步。PyTorch 因此自己管理显存：向 driver 申请大块显存（segment），切成小块（block）分给张量；张量释放后块回到 PyTorch 的缓存，下次同样大小的分配直接复用，不还给 driver。两个数要分清：

- `torch.cuda.memory_allocated()`：活着的张量实际占用的显存。
- `torch.cuda.memory_reserved()`：缓存分配器向 driver 要到的总量，等于 allocated 加上缓存里空闲的块。`nvidia-smi` 看到的进程显存 ≈ reserved + CUDA context 等非 PyTorch 部分，所以张量删了 `nvidia-smi` 也不会降。
- `torch.cuda.empty_cache()` 把缓存里空闲的块还给 driver，给**其他进程**用；不会让 PyTorch 自己多出可用显存，也释放不了还被引用的张量。

`examples/linux/gpu_memory_cache.py` 演示同一机制。本机没有 CUDA，用 MPS 的同类接口（`current_allocated_memory` 对应 allocated，`driver_allocated_memory` 是向 Metal 驱动要到的总量，含缓存），真实输出：

```text
allocated=    0.0 MB  reserved/driver=    0.5 MB  开始
allocated=  256.0 MB  reserved/driver= 1024.5 MB  分配 256 MB 张量后
allocated=    0.0 MB  reserved/driver= 1024.5 MB  del 之后
allocated=  256.0 MB  reserved/driver= 1024.5 MB  再分配同样大小
allocated=    0.0 MB  reserved/driver=    0.5 MB  del + empty_cache 之后
```

- `del` 后 allocated 归零，但向驱动要的 1024 MB 还在（MPS 一次要了比请求大的一块）；再分配同样大小时总量不变，说明复用了缓存。
- `empty_cache()` 后才真正还给驱动。CUDA 上 `memory_allocated` / `memory_reserved` 的变化模式相同，具体块大小不同。

**报错里各数字的含义**。报错形如（示意格式，数字是编的，用来说明怎么读）：

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 79.15 GiB of which 1.20 GiB is free. Including non-PyTorch memory, this process has 77.90 GiB memory in use. Of the allocated memory 70.10 GiB is allocated by PyTorch, and 6.30 GiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management ...
```

| 片段 | 含义 |
|---|---|
| `Tried to allocate 2.00 GiB` | 这一次失败的请求有多大 |
| `total capacity of 79.15 GiB` | 整张卡的显存 |
| `of which 1.20 GiB is free` | driver 视角下整张卡还剩多少（其他进程占的也算在已用里） |
| `this process has 77.90 GiB memory in use` | 本进程总共占了多少，含 PyTorch 之外的部分（CUDA context、cuBLAS workspace、NCCL 缓冲区等） |
| `allocated by PyTorch` | 活着的张量占用（对应 `memory_allocated`） |
| `reserved by PyTorch but unallocated` | 缓存里空着但没能用上的部分（reserved − allocated） |

这个例子里：卡上只剩 1.20 GiB，请求 2.00 GiB，所以要向 driver 再申请时失败；而缓存里明明有 6.30 GiB 空闲，却没有一块连续的 2 GiB。这就是**碎片化**：空闲块散落在不同的 segment 里，不能拼成一块大的。如果 "reserved but unallocated" 很小、allocated 接近总量，那就是张量真的太多。

**`PYTORCH_CUDA_ALLOC_CONF`**：配置缓存分配器的环境变量，格式 `选项:值,选项:值`，要在第一次分配显存前设好（通常在启动命令里）。新版 PyTorch 的主名字是 `PYTORCH_ALLOC_CONF`，`PYTORCH_CUDA_ALLOC_CONF` 作为别名保留，两者都能用。常用选项：

- `expandable_segments:True`：segment 可以按需扩展（借助虚拟内存映射，把新的物理显存接在已有地址段后面），而不是每次申请一个新的固定大小 segment。batch 大小、序列长度经常变化时能显著减少碎片。
- `max_split_size_mb:N`：大于 N MB 的块不再被切分，避免大块被切碎；官方文档建议作为碎片导致 OOM 时的最后手段。
- `garbage_collection_threshold:0.x`：显存用量超过这个比例时，主动回收缓存里没用的块，而不是等到分配失败才整体释放。

**真不够用时怎么降显存**（训练显存 = 参数 + 梯度 + 优化器状态 + 激活值）：

- **先估算**：fp32 参数 4 字节 + 梯度 4 字节 + Adam 的两个状态 8 字节 = 每个参数约 16 字节。7B 参数的模型光这些就约 112 GB，单张 80 GB 卡怎么调 batch 都放不下，要靠分片（ZeRO / FSDP）之类的方法。
- **降 batch**，用梯度累积（多个小 batch 的梯度加起来再 `step()`）保持等效 batch 不变。激活值大致和 batch × 序列长度成正比。
- **混合精度**：`torch.autocast(device_type="cuda", dtype=torch.bfloat16)` 让前向计算和保存的激活值用 16 位，约省一半激活显存，Tensor Core 也更快。
- **activation checkpointing**：`torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)` 前向时不保存这一段的中间激活，反向时重算一遍，用约多一次前向的计算换显存。
- **查泄漏**：`total_loss += loss`（没取 `.item()`）会让每个 step 的计算图都被引用、无法释放，显存随 step 线性增长；评估要放在 `torch.no_grad()` 里。`torch.cuda.memory_summary()` 打印分配器的统计，`torch.cuda.memory._record_memory_history()` 加快照能看到每块显存是哪行代码分配的。

```quiz
单选：OOM 报错里写着 `Tried to allocate 1.00 GiB`，`9.50 GiB is reserved by PyTorch but unallocated`。最先该尝试的是？
- [ ] 调用 `torch.cuda.empty_cache()` 释放出 9.5 GiB 给自己用
- [x] 设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 减少碎片
- [ ] 换一张显存更大的卡，因为显存确实不够
- [ ] 把模型改成 fp64 提高精度
> 缓存里有 9.5 GiB 空闲却分不出 1 GiB，说明空闲块不连续，是碎片问题；`expandable_segments` 让 segment 能扩展，减少这种情况。
> `empty_cache` 只是把空闲块还给 driver，之后再申请仍可能拿不到连续大块，也不会让 PyTorch 凭空多出显存；碎片场景下换卡不是第一步；fp64 会让显存翻倍。
```

```quiz
多选：一个模型在 batch size 32 时 OOM，allocated 已接近显存总量。哪些做法能降低峰值显存？
- [x] batch size 降到 8，用 4 步梯度累积保持等效 batch
- [x] 用 `torch.autocast` 做 bf16 混合精度
- [x] 对 Transformer block 用 activation checkpointing
- [ ] 每个 step 结束调用 `torch.cuda.empty_cache()`
> 小 batch 直接减少激活值；bf16 让激活值减半；checkpointing 不存中间激活、反向时重算。三者都在减少活着的张量。
> allocated 接近总量说明是张量本身太多，`empty_cache` 只释放缓存里没人用的块，对活着的张量没有作用，反而会让后续分配变慢。
```

### `no kernel image is available for execution on the device`

**含义**：程序要在这张卡上启动某个 kernel，但 fatbin 里既没有这张卡能用的 SASS，也没有能 JIT 的 PTX（第 4 节）。

**常见场景**：

- 新卡配旧 wheel：比如在 RTX 50 系（`sm_120`）上用了没编译这个架构、也没带足够新 PTX 的旧版 PyTorch。PyTorch 初始化时通常还会先打印一条警告，说这张卡的 CUDA capability 不在当前安装支持的列表里。
- 很老的卡配新 wheel：新版本会陆续去掉很老的架构。
- 自己编译的扩展（flash-attn、自定义算子）：在别的机器上编译、`TORCH_CUDA_ARCH_LIST` 没包含这张卡。这时 PyTorch 本身能跑，只有调用扩展算子时报错。

**排查**：

1. `torch.cuda.get_device_capability()` 看卡的 CC，`torch.cuda.get_arch_list()` 看 wheel 支持哪些，对照第 4 节的规则（同主版本内 SASS 向上兼容、PTX 可以 JIT 到更新的卡）。
2. PyTorch 本身不支持 → 换一个编译了该架构的版本（通常是 CUDA 版本更新的 wheel，再回头确认 driver 是否支持这个 CUDA 版本）。
3. 扩展不支持 → 用 `cuobjdump --list-elf --list-ptx 扩展.so` 看里面有哪些架构，设好 `TORCH_CUDA_ARCH_LIST` 重新编译。

```quiz
单选：在 H100 上，`import torch` 和普通的矩阵乘都正常，但调用一个从别的机器拷来的自定义 CUDA 算子时报 `no kernel image is available for execution on the device`。最可能的原因是？
- [ ] driver 版本太旧，需要升级
- [x] 这个扩展编译时没包含 `sm_90` 的 SASS，也没有可供 JIT 的 PTX
- [ ] PyTorch wheel 不支持 H100
- [ ] `CUDA_VISIBLE_DEVICES` 设错了
> PyTorch 自己的 kernel 能跑，说明 wheel 支持这张卡、driver 也正常；只有扩展失败，问题在扩展的 fatbin 里缺这张卡的代码，常见于在 A100 等机器上编译、没设 `TORCH_CUDA_ARCH_LIST`。
> driver 太旧通常表现为 runtime 版本不兼容的报错或 `is_available()` 为 `False`；`CUDA_VISIBLE_DEVICES` 错了是看不到卡，而不是找不到 kernel。
```

### `NCCL timeout`

**含义**：分布式训练里，all-reduce、broadcast 这类**集合通信**要求所有 rank 都调用同一个操作才能完成。只要有一个 rank 没来，其他 rank 就一直等。PyTorch 的 NCCL 进程组有一个 watchdog 线程，某个集合操作超过超时时间还没完成，就判定超时：中止通信并让进程崩溃退出（而不是永远挂着），日志里形如 `Watchdog caught collective operation timeout: WorkNCCL(SeqNum=..., OpType=ALLREDUCE, ...) ran for ... milliseconds before timing out`（示意，具体字段随版本变化）。

超时时间由 `torch.distributed.init_process_group(timeout=...)` 设置，NCCL 后端默认 10 分钟（其他后端 30 分钟）。

**超时本身只是结果，原因在"那个没跟上的 rank"**：

- **某个 rank 已经报错退出或卡死**：比如 rank 3 OOM 崩了，其他 rank 在下一次 all-reduce 上等满 10 分钟才报超时。所以要看**所有 rank 的日志里时间最早的那条错误**，而不是超时那条。
- **各 rank 走了不同的代码路径**：只在 rank 0 上做的评估或保存里调用了集合操作；`if loss > x:` 这种依赖本地数据的分支让不同 rank 调用的集合操作次数不同。
- **数据不均**：各 rank 分到的 batch 数不同（没用 `DistributedSampler`，或 `drop_last=False` 时最后一个 batch 不齐），先跑完的 rank 退出循环，别人还在等它做 all-reduce。
- **某个 rank 太慢**：rank 0 保存一个很大的 checkpoint 或跑评估超过了超时时间，其他 rank 在下一次通信里等不到它。这种情况才适合调大 `timeout`，其他情况调大只是让它挂得更久。
- **网络问题**：NCCL 选错了网卡、InfiniBand 配置有误，初始化或通信极慢。

**排查工具**：

- `NCCL_DEBUG=INFO`：NCCL 打印初始化信息（用了哪块网卡、哪种传输方式、拓扑）和警告；`NCCL_DEBUG_SUBSYS=COLL` 等可以进一步打印每次集合调用。
- `TORCH_DISTRIBUTED_DEBUG=DETAIL`：PyTorch 额外检查各 rank 发起的集合操作是否一致，能把"代码路径不一致"变成明确的报错（有性能开销，只在调试时开）。
- PyTorch 的 NCCL **flight recorder**：`TORCH_NCCL_TRACE_BUFFER_SIZE` 设成大于 0 时，在环形缓冲里记录最近的集合操作；配合 `TORCH_NCCL_DUMP_ON_TIMEOUT=1`，超时时把各 rank 最近做过哪些集合操作导出，对比就能看出哪个 rank 停在哪一步。
- 卡住时对每个 rank 跑 `py-spy dump --pid PID`，看各自停在哪行 Python 代码；看起来停在 all-reduce 的是"在等"的一方，停在别处的那个就是没跟上的。

```quiz
单选：8 卡训练跑了几小时后，7 个 rank 报 NCCL watchdog timeout，rank 5 的日志在超时前 10 分钟有一条 `CUDA out of memory`。正确的处理是？
- [ ] 把 `init_process_group` 的 `timeout` 调大到 1 小时
- [x] 超时是结果，根因是 rank 5 OOM 退出，其他 rank 在集合通信上等它；去解决 rank 5 的显存问题
- [ ] 设置 `NCCL_DEBUG=INFO` 后重跑，问题就会消失
- [ ] 换一个网络后端，NCCL 不稳定
> 集合通信需要所有 rank 参与，rank 5 崩了之后其他 rank 等到默认 10 分钟超时才报错；时间最早的那条错误才是根因。
> 调大超时只会让其他 rank 挂得更久；`NCCL_DEBUG=INFO` 是诊断手段，不会修复问题；没有证据指向网络。
```

## 自测题

> [!question]- `nvidia-smi` 上的 CUDA Version 和 `nvcc --version` 的版本有什么区别？
> 前者是 driver 最高支持的 CUDA 版本，由 driver 决定；后者是系统里安装的 CUDA toolkit 的版本。两者可以不同，toolkit 也可以不装。

> [!question]- 为什么升级 driver 一般不需要重装 PyTorch，而换一个 CUDA 版本更高的 wheel 可能导致 GPU 用不了？
> driver 向后兼容，新 driver 能运行用旧 CUDA 编译的程序；但 wheel 自带的 CUDA runtime 不能高于 driver 支持的版本，wheel 太新就超出了 driver 的能力。

> [!question]- 什么时候必须在系统里装 CUDA toolkit？
> 需要编译 CUDA 代码的时候，比如写 PyTorch 的 CUDA 扩展、从源码安装带 CUDA kernel 的包，此时要用 `nvcc`，且主版本应和 `torch.version.cuda` 一致。只运行 PyTorch 不需要。

> [!question]- 为什么发布 CUDA 程序时常在最新架构上额外嵌入一份 PTX？
> SASS 只能跑在同一主版本、次版本不低于它的卡上；PTX 可以由 driver JIT 编译到任何更新的架构。带上 PTX，未来出的新卡也能运行（代价是首次启动要 JIT）。

> [!question]- 训练时 `nvidia-smi` 显示显存几乎占满，但 `torch.cuda.memory_allocated()` 只有一半，为什么？
> PyTorch 的缓存分配器把释放的块留在缓存里复用，`nvidia-smi` 看到的是 reserved（加上 CUDA context 等），不是 allocated。差值是缓存中暂时空闲的块，可能复用，也可能因碎片用不上。
