---
title: Linux 进程、信号与资源查看
description: 进程与信号、/proc、strace、cgroup 与容器资源限制
tags:
  - AI-Infra
  - Linux
  - Shell
updated: 2026-10-22
---

# 11 · Linux 进程、信号与资源查看

> **前置知识**：会在终端运行命令、知道管道 `|`（[[05 Learning/01 CS 基础/课程笔记/MIT Missing Semester 2026|MIT Missing Semester 2026]] Lecture 1）；Python 多进程见 [[05 Learning/01 CS 基础/AI Infra 前置知识/04 · Python 并发：GIL、线程、进程与 asyncio|Python 并发]]。

> [!abstract] 要点
> - 每个运行中的程序是一个**进程**，有 PID 和父进程 PPID；`&` / `Ctrl+Z` 管理的作业挂在当前终端上，SSH 一断会收到 SIGHUP，长任务放进 `tmux` 或用 `nohup`。
> - 停进程先 **SIGTERM**（可捕获，程序能存 checkpoint），不退再 **SIGKILL**（不可捕获）；被信号 n 杀死时退出码是 `128+n`，137 = SIGKILL，最常见的来源是 OOM killer。
> - `/proc/PID/` 是内核实时生成的进程信息：`status` 看内存和状态，`fd/` 看打开的文件，`maps` 看实际加载了哪些 `.so`，`limits` 看资源上限。
> - 进程"卡住"或"找不到文件"时，`strace -f -p PID` 直接看它停在哪个系统调用、打开的是哪个路径。
> - 容器的 CPU / 内存限制由 **cgroup** 实现，`nproc`、`free`、`os.cpu_count()` 多半看不到这些限制；超过 `memory.max` 就被 SIGKILL（137），`/dev/shm` 太小会让 DataLoader 报错。

例子在 `examples/linux/`，均在 macOS 上真实运行；`free`、`ss`、`strace`、`/proc`、cgroup、`nvidia-smi` 是 Linux / NVIDIA 专有，只说明读法，给出的格式都标注为示意。

## 1. 进程与父子关系

**进程**（process）= 正在运行的程序，带着自己的内存、打开的文件和状态。内核给它编号 **PID**，并记录创建它的父进程 **PPID**。Unix 上新进程都是父进程 `fork()` 出一个副本、再 `exec()` 换成新程序得到的，所以进程天然组成一棵树；shell 里敲的命令都是 shell 的子进程。`01_parent_child.sh` 启动两个 `sleep` 后用 `ps -o` 查看：

```text
  PID  PPID STAT COMMAND
63071 63070 S    /bin/bash ./01_parent_child.sh
63074 63071 S    sleep 30
63075 63071 S    sleep 30
```

两个 `sleep` 的 PPID 就是脚本的 PID。`STAT` 列：`S` 睡眠（等事件，不占 CPU）、`R` 运行或可运行、`T` 暂停、`D` 不可中断睡眠（多半在等磁盘或网络文件系统，连 SIGKILL 都要等它返回才生效）、`Z` zombie。

**zombie**：子进程退出后，内核保留它的 PID 和退出码，等父进程调用 `wait()` 取走；取走前它就是 zombie。zombie 不占内存和 CPU，只占一个 PID 表项，`kill` 对它无效（它已经死了）。大量 zombie 说明父进程没有回收子进程；父进程退出后，孤儿进程被 PID 1（`init` / `systemd`，容器里是入口进程）收养并回收。

`ps aux | grep train.py` 一次性列出再过滤，常看 `%CPU`、`%MEM`、`RSS`（实际占用的物理内存）；`top` 实时刷新；`htop` 是另装的增强版，`F5` 看进程树。

## 2. 前台、后台与 SSH 断线

**作业**（job）是 shell 管理的一条命令。`02_jobs.sh` 用 `script` 分配伪终端跑交互式 bash，按键效果和手敲一样（`^Z` = Ctrl+Z，`^C` = Ctrl+C；节选）：

```text
$ sleep 100
^Z
[1]+  Stopped                 sleep 100
$ bg %1
[1]+ sleep 100 &
$ sleep 200 &
[2] 64711
$ jobs
[1]-  Running                 sleep 100 &
[2]+  Running                 sleep 200 &
$ fg %2
sleep 200
^C
$ kill %1
$ jobs
[1]+  Terminated: 15          sleep 100
```

`&` 放后台；`Ctrl+Z` 发 SIGTSTP 暂停前台作业；`bg` 让它后台继续，`fg` 拉回前台。忘加 `&` 时 `Ctrl+Z` 再 `bg` 就能拿回终端。

后台作业仍属于当前终端会话。SSH 断开时会话里的进程收到 **SIGHUP**（hang up），默认动作是退出。`05_nohup.sh` 手动发 SIGHUP 模拟断线（节选）：

```text
PID 63844 已经退出
PID 63845 还活着
(第一个是普通 sleep，第二个是 nohup sleep)
```

- `nohup python train.py > train.log 2>&1 &`：忽略 SIGHUP，输出写进日志；之后没法再回到那个终端交互。
- `tmux`（terminal multiplexer）：会话由后台的 tmux 服务器持有，SSH 只是连上去看。`tmux new -s train` 新建 → 启动训练 → `Ctrl+b` 再按 `d` 脱离 → 下次 `tmux attach -t train` 接回。能看实时输出，一般首选它。

```quiz
多选：在远程服务器上启动一个要跑两天的训练，哪些做法能让它在 SSH 断开后继续运行？
- [ ] `python train.py &`
- [x] `nohup python train.py > train.log 2>&1 &`
- [x] 在 `tmux` 会话里运行，然后 detach
- [ ] 运行后按 `Ctrl+Z`
> `nohup` 让进程忽略 SIGHUP；tmux 让会话由 tmux 服务器持有，断线不触发挂断。
> 只加 `&` 的作业仍在这个终端会话里，照样收到 SIGHUP；`Ctrl+Z` 只是暂停，训练不会推进，断线后同样被挂断。
```

## 3. 信号与优雅退出

**信号**（signal）是内核递给进程的一个编号通知。进程可以为多数信号注册**处理函数**（handler），否则走默认动作（多半是退出）。

| 信号 | 来源 | 能捕获 | 含义 |
|---|---|---|---|
| SIGINT (2) | `Ctrl+C` | 能 | 用户打断 |
| SIGTERM (15) | `kill PID` 默认；`docker stop`、Slurm、Kubernetes 停任务时先发 | 能 | 请程序收尾退出 |
| SIGKILL (9) | `kill -9 PID`；OOM killer | **不能** | 内核直接结束进程 |

STOP / TSTP 等的编号在 macOS 和 Linux 上不同，脚本里写名字（`kill -TERM`）更可移植。

集群抢占或超时时通常先 SIGTERM、宽限期后再 SIGKILL。`train_with_ckpt.py` 利用这段时间存 checkpoint：

```python
def on_sigterm(signum, frame):
    # 信号可能在一个 step 中间到达，此时参数可能只更新了一半；
    # 所以只设标志位，等 step 完整结束再存盘
    global stop_requested
    stop_requested = True

signal.signal(signal.SIGTERM, on_sigterm)
while step < 300:
    train_one_step(); step += 1
    if stop_requested:
        save_checkpoint(step); sys.exit(0)
```

`03_signals.sh` 对它分别发三种信号（节选）：

```text
===== kill -TERM
[train] 收到信号 SIGTERM，当前 step 结束后保存
[train] 已保存 checkpoint: step=10
退出码: 0
===== kill -INT
[train] KeyboardInterrupt at step=9，不保存直接退出
退出码: 130
===== kill -KILL
./03_signals.sh: line 16: 64237 Killed: 9               $PY train_with_ckpt.py
退出码: 137
checkpoint: 没有
```

SIGTERM 被接住并存盘；SIGINT 在 Python 里变成 `KeyboardInterrupt`；SIGKILL 到不了 Python 代码。Python 的 signal handler 只在主线程、两条字节码之间执行，如果主线程正卡在一个很长的 C 调用里（比如一次大的 GPU 同步），handler 要等它返回才跑。

> 坑：非交互 bash 会让 `&` 启动的后台命令忽略 SIGINT，脚本里要 `set -m` 打开作业控制，`kill -INT` 才能送达。

**为什么先 TERM 再 KILL**：直接 `kill -9` 相当于拔电源：写到一半的 checkpoint 会损坏，子进程没人清理。`08_term_then_kill.sh` 对一个故意忽略 SIGTERM 的进程每秒检查一次，3 秒后升级（节选）：

```text
第 3s：发了 SIGTERM，进程 65271 还活着
超时，改发 SIGKILL
退出码: 137
```

`docker stop`（默认等 10 秒）做的也是这件事。

```quiz
单选：训练脚本注册了 SIGTERM handler 来保存 checkpoint，运维执行了 `kill -9 PID`，会怎样？
- [ ] handler 照常执行，保存后退出
- [ ] Python 抛出 `KeyboardInterrupt`，可以在 `except` 里保存
- [x] 进程立即结束，handler 不运行，checkpoint 不会保存
- [ ] 信号被忽略，进程继续训练
> `-9` 是 SIGKILL，不能捕获也不能忽略，内核直接结束进程，实验里 KILL 那一轮没有 checkpoint。
> handler 只对它注册的 SIGTERM 生效；`KeyboardInterrupt` 对应的是 SIGINT。
```

## 4. 退出码

进程结束时交给父进程一个 0–255 的**退出码**（exit code），shell 里用 `$?` 读取。`04_exit_codes.sh`（节选）：

```text
true          -> 0
false         -> 1
sys.exit(3)   -> 3
未捕获异常     -> 1
命令不存在     -> 127
false 之后走了 || 分支
```

- 0 = 成功，非 0 = 失败，具体数字由程序决定（同样是目录不存在，macOS 的 `ls` 返回 1，GNU `ls` 返回 2）。
- 被信号 n 杀死时 shell 报 `128+n`：130 = SIGINT，137 = SIGKILL，143 = SIGTERM。`subprocess` 里则是 `returncode = -n`。
- `a && b` 只在 a 成功时跑 b，`||` 相反。脚本出错必须非 0 退出，否则调度系统会当成功。

任务以 137 退出，先想"被 SIGKILL 了"。Linux 上最常见的是内存耗尽：**OOM killer** 是内核在内存分配无法满足、回收也腾不出空间时启动的机制，按 `/proc/PID/oom_score` 挑一个（通常是占内存最多的）进程发 SIGKILL。证据在内核日志里：`dmesg` 或 `journalctl -k` 里有 `Out of memory` / `Killed process PID` 字样的行。容器内存超限时同理，见第 8 节。

```quiz
单选：Kubernetes 上的训练 Pod 退出码是 137，最可能的原因是？
- [ ] 脚本调用了 `sys.exit(137)`
- [ ] Python 抛出了未捕获的异常
- [x] 进程被 SIGKILL 结束，常见原因是内存超限
- [ ] 找不到 `python` 命令
> 137 = 128 + 9，9 是 SIGKILL，内存超限时内核直接 SIGKILL，不给收尾机会。
> 未捕获异常退出码是 1，找不到命令是 127；手写 `sys.exit(137)` 可能但不常见。
```

## 5. CPU、内存、磁盘、网络

`07_disk.sh`（磁盘，两个平台通用；du 部分只列最大的两项）：

```text
Filesystem        Size    Used   Avail Capacity iused ifree %iused  Mounted on
/dev/disk3s1s1   228Gi    11Gi    36Gi    25%    453k  377M    0%   /
 72M	.../site-packages/sympy
582M	.../site-packages/torch
```

- `df -h`：各文件系统的容量、已用、剩余。遇到 `No space left on device` 先看它；容量没满却报这个错，用 `df -i` 看 inode（文件个数上限）是否用光，海量小文件会耗尽 inode。
- `du -sh 目录/* | sort -h`：找出哪个子目录最大。常见大头：checkpoint、`~/.cache/huggingface`、pip / conda 缓存。

`06_lsof_port.sh` 起一个本地 HTTP 服务后反查端口：

```text
COMMAND     PID     USER   FD   TYPE             DEVICE SIZE/OFF NODE NAME
python3.1 63860 liangyue    3u  IPv4 0x191cd70ff23eb7a0      0t0  TCP 127.0.0.1:8765 (LISTEN)
```

`lsof -nP -i :端口` 显示谁在监听；报 `Address already in use` 时用它找上次没退干净的进程（lsof = list open files，连接在 Unix 里也算文件）。

Linux 专有命令，只说明读法：

- `free -h`：列为 `total / used / free / shared / buff/cache / available`。看 **available**（还能给新程序多少）；`free` 小不代表紧张，内核会把空闲内存拿去做文件缓存，需要时让出。数据来自 `/proc/meminfo`。
- `ss -tlnp`：监听中的 TCP 端口（`-t` TCP、`-l` 只看监听、`-n` 不解析名字、`-p` 显示进程，看别人的进程需 root），看 `Local Address:Port` 和 `users:(("python",pid=...))` 两处。

## 6. /proc：内核实时生成的进程信息

**是什么**：`/proc` 是一个虚拟文件系统，里面的文件不在磁盘上，读的时候由内核当场生成。`/proc/PID/` 对应一个进程，`/proc/self/` 指向读它的那个进程自己；`/proc/meminfo`、`/proc/cpuinfo` 是整机信息。

**为什么**：`ps`、`top`、`free`、`lsof` 在 Linux 上基本都是读 `/proc` 再排版。直接读它能拿到这些工具不显示的字段，而且在精简容器里没有这些工具时也能用 `cat`。

**常用文件**（字段含义，不是某次运行的输出）：

| 文件 | 内容 | 典型用途 |
|---|---|---|
| `/proc/PID/status` | 文本，一行一个字段：`State`（同 `ps` 的 STAT）、`PPid`、`Uid`、`Threads`（线程数）、`VmRSS`（当前物理内存）、`VmHWM`（RSS 峰值，high water mark）、`VmSize`（虚拟地址空间大小）、`VmSwap`、`voluntary_ctxt_switches` / `nonvoluntary_ctxt_switches`、`Cpus_allowed_list`（允许跑在哪些 CPU 上） | 看峰值内存用 `VmHWM`；线程数暴涨说明线程池没设上限 |
| `/proc/PID/cmdline` | 完整命令行，参数之间用 `\0`（NUL 字节）分隔 | `tr '\0' ' ' < /proc/PID/cmdline` 看进程到底带了哪些参数 |
| `/proc/PID/environ` | 进程**启动时**的环境变量，同样 NUL 分隔；只有同一用户或 root 能读 | 确认训练进程拿到的 `CUDA_VISIBLE_DEVICES`、`LD_LIBRARY_PATH`；进程启动后自己改的 `os.environ` 不会反映在这里 |
| `/proc/PID/fd/` | 目录，每个打开的文件描述符一个符号链接，指向文件路径、`socket:[inode]` 或 `pipe:[inode]` | `ls /proc/PID/fd \| wc -l` 数打开了多少；查日志写到了哪个文件 |
| `/proc/PID/maps` | 每行一段内存映射：地址范围、权限（`r-xp` 等）、偏移、设备、inode、路径 | `grep -E 'libcudart\|libnccl\|libcudnn' /proc/PID/maps` 看进程**实际加载**的是哪份库，排查"装了两个版本，用的是哪个" |
| `/proc/PID/limits` | 各项资源的 soft / hard 上限：`Max open files`、`Max processes`、`Max locked memory` 等 | 报 `Too many open files` 时确认上限 |
| `/proc/meminfo` | 整机内存：`MemTotal`、`MemFree`、`MemAvailable`（`free` 的 available 列）、`Buffers`、`Cached`、`Shmem`（含 `/dev/shm`）、`SwapTotal`、`HugePages_*` | 判断内存余量 |
| `/proc/cpuinfo` | 每个逻辑 CPU 一段：`processor`（编号）、`model name`、`physical id` / `core id`（判断超线程）、`flags`（指令集，如 `avx2`、`avx512f`） | `grep -c ^processor /proc/cpuinfo` 数逻辑 CPU；确认 CPU 支持某指令集 |

**soft / hard 上限**：soft 是当前生效值，进程可以自己调高到 hard；hard 只有 root 能调高。子进程继承父进程的上限，所以在 shell 里 `ulimit -n 65536` 后启动的程序都用新值。

macOS 没有 `/proc`，`09_fd_limits.sh` 用 `lsof -p`（对应 `/proc/PID/fd`）和 `ulimit`（对应 `/proc/PID/limits`）做同一件事，再把打开文件数的 soft 上限降到 20 触发报错（真实输出，路径已缩短）：

```text
--- lsof -p 85183（只看数字 FD，即进程自己打开的文件）
COMMAND     PID     USER   FD   TYPE DEVICE SIZE/OFF                NODE NAME
python3.1 85183 liangyue    0r   REG   1,14      140           174155082 /private/var/tmp/sh-thd-1792619648
python3.1 85183 liangyue    1w   REG   1,14       72           174155051 /private/tmp/.../boxzz4ptm.output
python3.1 85183 liangyue    2w   REG   1,14       72           174155051 /private/tmp/.../boxzz4ptm.output
python3.1 85183 liangyue    3u   REG   1,14        0           174155084 /private/var/folders/.../T/tmpgg0n5k1k
python3.1 85183 liangyue    4u   REG   1,14        0           174155085 /private/var/folders/.../T/tmp4ed4og7x
python3.1 85183 liangyue    5u   REG   1,14        0           174155086 /private/var/folders/.../T/tmp5hqzi1s5
--- 当前 shell 的打开文件数上限
soft: 1048576  hard: unlimited
--- 把 soft 上限降到 20 后再开 50 个文件
打开到第 17 个时失败: errno=24 Too many open files
```

- FD 0、1、2 是 stdin / stdout / stderr（这里 stdin 是 heredoc 生成的临时文件，stdout / stderr 被重定向到同一个文件），3–5 是脚本自己开的三个临时文件；`u` 表示读写打开。
- 上限 20，已有 0–2 三个，最多再开 17 个，第 18 次 `open` 失败。errno 24 就是 `EMFILE`。
- 在 AI 训练里，`Too many open files` 常见于 DataLoader worker 很多、每个 worker 又打开大量数据文件或共享内存句柄。先看 `/proc/PID/limits` 和 `/proc/PID/fd` 的数量，再决定调高 `ulimit -n`，还是改成 `torch.multiprocessing.set_sharing_strategy("file_system")`。

> 坑：`/proc/PID/environ` 只反映 `exec` 那一刻的环境。Python 里 `os.environ["X"] = ...` 改的是进程内存里的副本，`environ` 文件看不到，但之后启动的子进程能继承到。

```quiz
单选：训练进程启动后，脚本里执行了 `os.environ["NCCL_DEBUG"] = "INFO"`。此时 `cat /proc/PID/environ` 会看到什么？
- [ ] 能看到 `NCCL_DEBUG=INFO`，`environ` 是实时的
- [x] 看不到这次修改，`environ` 只记录进程 `exec` 时的初始环境
- [ ] 文件读取失败，因为环境变量被改过
- [ ] 能看到，但要等进程退出后才更新
> `/proc/PID/environ` 展示的是进程启动时内核放进它地址空间的那份初始环境，进程后来自己修改的变量不会写回这里。
> `/proc` 里大多数文件（如 `status`）确实是实时生成的，所以容易误以为 `environ` 也会变；修改后启动的子进程倒是会继承新值。
```

## 7. strace / ltrace：看进程在做哪些系统调用

**是什么**：`strace` 打印一个进程发出的每一个**系统调用**（system call，进程请求内核做事的入口：`openat` 打开文件、`read` / `write`、`connect` 建立网络连接、`futex` 线程等待锁、`clone` 创建线程或进程……）、参数和返回值。`ltrace` 打印的是对**动态库函数**的调用（`malloc`、`strlen`、库里的 API）。

**为什么**：程序报"找不到文件"却不说找的是哪个路径、或者看起来卡住不动又不打印任何日志时，看系统调用是最直接的证据：它最后在等哪个文件描述符、试过哪些路径、连的是哪个 IP 和端口，都写在参数里。不需要源码，也不需要重新启动程序（可以 attach 到正在运行的进程）。

**怎么工作**：两者都基于内核的 **ptrace** 接口（调试器 gdb 也用它）。tracer 用 ptrace 附着到目标进程后，目标每次进入和离开系统调用都会停下来，内核通知 tracer，tracer 读出寄存器里的调用号和参数再让它继续。ltrace 则在目标调用动态库函数的跳转表（PLT）上插断点（动态链接见 [[05 Learning/01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|编译、链接与动态库]]）。代价是每个调用都要多两次进程切换，系统调用密集的程序会慢几倍甚至更多，所以只用于排查，不要挂在生产任务上长期跑。

**典型用法**（Linux；macOS 没有这两个工具，对应的 `dtruss` 需要关闭 SIP，这里不演示）：

```bash
# 附着到正在运行的进程；-f 同时跟踪它的子进程和线程（PyTorch 有很多线程和 DataLoader worker）
strace -f -e trace=openat,connect -p PID

# 从头启动并跟踪：只看文件相关调用，写到文件里慢慢看
strace -f -e trace=file -o trace.log python train.py

# -tt 每行加微秒时间戳，-T 显示每个调用耗时，-s 200 字符串参数最多显示 200 字节（默认很短）
strace -f -tt -T -s 200 -p PID

# -c 不打印逐条调用，退出时汇总各调用的次数和耗时，先看大头在哪
strace -c -f python train.py

# 看动态库调用（只对动态链接的程序有效）
ltrace -p PID
```

`-e trace=` 后面可以是具体调用名，也可以是类别：`file`（所有带路径参数的调用）、`network`、`process`（`clone` / `execve` / `wait4` 等）。

**怎么读**：每行是 `调用名(参数...) = 返回值`，失败时返回 `-1` 加 errno 名字和说明。形如（示意格式，不是本机运行结果）：

```text
[pid  4242] openat(AT_FDCWD, "/data/shard_00.bin", O_RDONLY) = 7
[pid  4242] openat(AT_FDCWD, "/opt/conda/lib/libfoo.so", O_RDONLY|O_CLOEXEC) = -1 ENOENT (No such file or directory)
[pid  4243] connect(9, {sa_family=AF_INET, sin_port=htons(29500), sin_addr=inet_addr("10.0.0.2")}, 16) = -1 ECONNREFUSED (Connection refused)
[pid  4244] futex(0x7f..., FUTEX_WAIT_PRIVATE, 0, NULL <unfinished ...>
```

- **找不到文件**：搜 `ENOENT`。会看到程序依次尝试过的所有路径（加载 `.so` 时会按搜索路径一个个试，前几个失败是正常的，要看最后有没有一个成功）。`EACCES` 是权限不够。
- **连不上**：看 `connect` 的目标地址和端口；`ECONNREFUSED` 是对方端口没人监听，`ETIMEDOUT` 或长时间不返回多半是防火墙或地址错。分布式训练连不上 master 时能直接看到它连的是哪个 IP。
- **卡住**：attach 上去后只有一行停在那里不返回（显示 `<unfinished ...>` 或光标不动），那个调用就是它在等的东西：`read(fd, ...)` 等管道或网络数据，`futex(... FUTEX_WAIT ...)` 等另一个线程放锁（死锁时所有线程都停在 futex），`wait4` 等子进程。拿到 fd 号后去 `/proc/PID/fd/` 看它指向什么。
- 如果 `strace` 几乎没有输出但 CPU 100%，说明它在用户态死循环或纯计算，系统调用看不到问题，这时换 `py-spy dump --pid PID` 看 Python 调用栈更有用（见 [[05 Learning/01 CS 基础/AI Infra 前置知识/05 · Python 性能分析：先测量再优化|Python 性能分析]]）。

**常见坑**：

- `strace -p` 报 `Operation not permitted`：普通用户默认只能 trace 自己的子进程，attach 到已运行的进程受 `/proc/sys/kernel/yama/ptrace_scope` 限制，需要 root 或调低这个设置；容器里还需要 `--cap-add=SYS_PTRACE`。
- 一个进程同一时刻只能被一个 tracer 附着，已经在 gdb 里的进程 strace 不上去。
- 忘了 `-f`：Python 多线程、多进程程序的系统调用大多发生在主线程之外，只看主线程会以为它什么都没干。
- `ltrace` 对静态链接的程序无效，对部分不经过 PLT 的调用（如用 `-fno-plt` 编译）也看不到；排查时先用 strace。

```quiz
单选：一个训练脚本启动后一直没有日志，CPU 占用接近 0。`strace -f -p PID` 显示所有线程都停在 `futex(..., FUTEX_WAIT_PRIVATE, ...)` 上不返回。最合理的判断是？
- [ ] 进程在疯狂读磁盘，I/O 太慢
- [x] 线程都在等锁或条件变量，很可能是死锁或在等一个永远不会来的事件
- [ ] strace 让进程停住了，去掉 strace 就正常
- [ ] 系统调用失败了，应该搜 `ENOENT`
> `futex` 是 Linux 上实现锁和条件变量的系统调用，`FUTEX_WAIT` 表示线程在睡眠等待别人唤醒；所有线程都在等且 CPU 为 0，说明没人能往前推进。
> 读磁盘会停在 `read` 等调用且通常会返回；strace 会让程序变慢但不会让它永久阻塞；`ENOENT` 是找不到文件，这里没有调用失败，只是没返回。
```

## 8. cgroup 与容器资源限制

**是什么**：**cgroup**（control group）是 Linux 内核给一组进程设资源上限和做统计的机制。Docker、Kubernetes、Slurm 限制 CPU、内存都是靠它；容器 = namespace（隔离"看到什么"：PID、网络、挂载点）+ cgroup（限制"能用多少"）。现在主流发行版用 **cgroup v2**：一棵挂在 `/sys/fs/cgroup/` 的目录树，每个目录是一个组，里面的文件就是该组的配置和统计。

**为什么**：多个任务共用一台机器时，不加限制的话一个任务吃光内存会让整机的进程都被 OOM killer 波及。cgroup 把影响圈在组内：超了只杀这个组里的进程。

**怎么工作**（cgroup v2 的关键文件，在容器里通常就是 `/sys/fs/cgroup/` 下）：

| 文件 | 格式 / 含义 |
|---|---|
| `memory.max` | 内存硬上限（字节），`max` 表示不限。组内进程的内存（含它们产生的 page cache、tmpfs 如 `/dev/shm` 里的数据）超过它且回收不出来时，内核在组内触发 OOM killer，发 SIGKILL |
| `memory.current` | 当前用量 |
| `memory.events` | 计数器，`oom_kill` 一行表示组内被 OOM 杀掉的进程数，是"是不是 OOM"的直接证据 |
| `cpu.max` | `配额 周期`，单位微秒。`200000 100000` 表示每 100 ms 里最多用 200 ms CPU 时间，相当于 2 个 CPU；`max 100000` 表示不限 |
| `cpuset.cpus.effective` | 允许使用的 CPU 编号（来自 `--cpuset-cpus` 这类绑核设置） |

`cpu.max` 是**配额**而不是"给你几个核"：进程可以同时跑在 64 个核上，只是用完这个周期的配额后整组被暂停（throttle）到下一个周期。所以开 64 个线程跑在 `--cpus=2` 的容器里，会频繁被暂停，往往比开 2 个线程更慢。

**Docker 的对应参数**：

```bash
# --memory → memory.max；--cpus → cpu.max；--gpus 由 nvidia-container-toolkit 处理，把指定的 GPU 设备挂进容器
docker run --memory=32g --cpus=8 --gpus '"device=0,1"' --shm-size=16g image python train.py

# --gpus all 给全部 GPU；--gpus 2 给任意两张。容器里的 GPU 从 0 重新编号
docker run --gpus all image nvidia-smi
```

- cgroup **不限制显存**：`--gpus` 只决定容器能看到哪几张卡，看到的卡上的显存全部可用（要切分单卡显存需要 MIG 等 GPU 侧的机制）。
- 内存超限：容器主进程被 SIGKILL，容器退出码 137，`docker inspect` 的 `State.OOMKilled` 为 `true`，Kubernetes 显示 `OOMKilled`。如果被杀的是 DataLoader worker 而不是主进程，PyTorch 主进程会报 worker 被信号 `Killed` 的错误，容器不一定退出。

**为什么容器里 `nproc`、`free` 看到的不是限制值**：

- `free`、`top` 读 `/proc/meminfo`，而 `/proc/meminfo` 默认不按 cgroup 隔离，显示的是**宿主机**的内存。容器限制 32 GB、宿主机 1 TB 时，`free` 显示约 1 TB。真正的上限要读 `/sys/fs/cgroup/memory.max`。
- `os.cpu_count()` 返回机器的逻辑 CPU 总数，不看任何限制；GNU `nproc` 和 `len(os.sched_getaffinity(0))` 考虑 CPU 亲和性（`--cpuset-cpus` 会体现），但都不看 `cpu.max` 配额（`--cpus` 不会体现）。
- 后果：按 `os.cpu_count()` 设 DataLoader `num_workers` 或 OpenMP / torch 线程数，在 `--cpus=8` 的容器里可能开出上百个线程，被 throttle 得很慢，worker 太多还会把内存撑爆。线程数应按 `cpu.max` 算，或显式设 `OMP_NUM_THREADS`、`torch.set_num_threads()`。

`10_cpu_count.py` 把这几种问法放在一起，在 Linux 上还会读 cgroup 文件。本机（macOS，非容器）真实输出：

```text
os.cpu_count()            : 8
os.process_cpu_count()    : 需要 Python 3.13+
len(sched_getaffinity(0)) : 非 Linux，无此函数
torch.get_num_threads()   : 4
cgroup cpu.max            : 不存在（非 Linux 或不是 cgroup v2）
cgroup memory.max         : 不存在（非 Linux 或不是 cgroup v2）
```

本机有 4 个性能核 + 4 个能效核，`os.cpu_count()` 报 8，torch 默认只开 4 个线程，说明"有几个 CPU"和"该开几个线程"本来就是两件事。在 `--cpus=4` 的 Linux 容器里，`cpu.max` 一行会是 `400000 100000`，前三行仍然是宿主机的数字（Python 3.13 起的 `os.process_cpu_count()` 同样只看亲和性）。

**`--shm-size` 与 DataLoader**：`num_workers > 0` 时，worker 进程把做好的 batch 张量放进**共享内存**交给主进程，Linux 上就是 `/dev/shm`（一个基于内存的 tmpfs）。Docker 默认只给容器 64 MB 的 `/dev/shm`，batch 稍大就写不下，报 bus error 并提示 shared memory (shm) 不足一类的错误，或 worker 直接被 SIGBUS 杀掉。解决：`docker run --shm-size=16g`（或 `--ipc=host` 直接用宿主机的），Kubernetes 里把一个 `medium: Memory` 的 `emptyDir` 挂到 `/dev/shm`。`/dev/shm` 里的数据计入容器的内存用量，开得再大也受 `memory.max` 约束。

```quiz
多选：一个容器用 `docker run --memory=16g --cpus=4` 启动，宿主机有 128 个逻辑 CPU、1 TB 内存。容器里哪些说法正确？
- [x] `free -h` 显示的 total 接近 1 TB
- [x] `os.cpu_count()` 返回 128
- [ ] `nproc` 返回 4，因为 `--cpus` 会改变可用 CPU 列表
- [x] `/sys/fs/cgroup/cpu.max` 的内容是 `400000 100000`
- [ ] 进程用到 16 GB 以上时会收到 SIGTERM，可以存完 checkpoint 再退出
> `free` 读的 `/proc/meminfo` 不按 cgroup 隔离；`os.cpu_count()` 不看任何限制；`--cpus=4` 写成 cgroup 的配额，即每 100000 微秒周期内 400000 微秒。
> `--cpus` 只设配额，不改亲和性，所以 `nproc` 仍是 128（`--cpuset-cpus` 才会影响它）；内存超限是 OOM killer 发 SIGKILL，不可捕获，退出码 137。
```

```quiz
单选：容器里训练，`num_workers=8` 时 DataLoader 报 bus error 并提示 shared memory 不足，`num_workers=0` 正常。最直接的修复是？
- [ ] 调大 `--memory`
- [x] 启动容器时加 `--shm-size=16g` 或 `--ipc=host`
- [ ] 调大 `ulimit -n`
- [ ] 把 batch 放到 GPU 上再传给主进程
> worker 通过 `/dev/shm` 把 batch 传给主进程，Docker 默认的 64 MB 太小；`num_workers=0` 时数据在主进程里加载，不走共享内存，所以正常。
> `--memory` 只是总上限，不改变 `/dev/shm` 的大小；`ulimit -n` 管的是文件描述符个数，对应的报错是 `Too many open files`；worker 里使用 CUDA 本身就容易出问题，也绕不开进程间传数据。
```

## 9. GPU 进程与被占着的显存

`nvidia-smi` 随 NVIDIA driver 安装（版本关系见 [[05 Learning/01 CS 基础/AI Infra 前置知识/12 · GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch|GPU 软件栈]]）。上半部分每卡一行，看 `Memory-Usage`（已用 / 总显存）和 `GPU-Util`（采样周期内有 kernel 在跑的时间比例，不是算力利用率：一个很小的 kernel 一直在跑也能显示 100%）；下半部分 Processes 表列出每个进程的 `PID`、进程名和显存。`watch -n 1 nvidia-smi` 持续刷新。显存本身见 [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级]]。

训练"已经停了"但显存还被占着：

1. 用 Processes 表的 PID 跑 `ps -o pid,ppid,user,command -p PID`。常见残留：DataLoader worker、`torchrun` 子进程、忘关的 Jupyter kernel。
2. 确认是自己的进程后，先 `kill PID`，等几秒不退再 `kill -9`。整组子进程可以 `kill -TERM -- -PGID`（负号表示进程组）。
3. Processes 表为空但显存仍被占：容器里常看不到其他 PID 命名空间的进程，到宿主机查，或用 `lsof /dev/nvidia*`、`fuser -v /dev/nvidia*` 找打开 GPU 设备文件的进程。
4. 进程停在 `D` 状态、`kill -9` 也不退：多半卡在 driver 里，只能等它返回，或重置 GPU / 重启机器。

```quiz
多选：`nvidia-smi` 显示显存已用 70 GB，但训练脚本已经 `Ctrl+C` 退出。哪些步骤合理？
- [x] 用 Processes 表的 PID 跑 `ps`，查命令行、父进程和所属用户
- [x] 确认是自己的残留进程后，先 SIGTERM，不退再 SIGKILL
- [ ] 直接 `kill -9` 表里所有 PID
- [x] 容器里看不到 PID 时，用 `lsof /dev/nvidia*` 或到宿主机上查
> Ctrl+C 之后，worker 和分布式子进程不一定都能干净退出，残留进程会继续持有显存；先确认身份，再按 TERM → KILL 停。
> 不看就 `kill -9` 全部可能杀掉别人的任务，也跳过了收尾机会。
```

## 自测题

> [!question]- `kill PID` 不带参数发什么信号？和 `kill -9` 的本质区别？
> 发 SIGTERM（15），程序可以捕获并收尾后自己退出；`kill -9` 发 SIGKILL，不能捕获或忽略，内核直接结束进程，用户代码不再执行。

> [!question]- SIGTERM handler 里为什么通常只设标志位，而不直接保存 checkpoint？
> 信号可能在一个 step 进行到一半时到达，此时模型和优化器状态可能不一致。等当前 step 完整结束再保存，存下的才是一致的状态。

> [!question]- `free -h` 的 free 只有几百 MB，内存是不是快用完了？
> 不一定。Linux 把空闲内存用作文件缓存（`buff/cache`），需要时会释放；判断还能用多少要看 `available`。在容器里还要注意 `free` 显示的是宿主机的数字，上限看 `/sys/fs/cgroup/memory.max`。

> [!question]- 怎么确认一个训练进程实际加载的是哪个版本的 `libnccl`？
> 读 `/proc/PID/maps` 并 `grep libnccl`，映射行最后一列就是被加载的文件的完整路径。它是进程真正映射进内存的文件，比看 `LD_LIBRARY_PATH` 或 pip 列表可靠。

> [!question]- 程序报 "file not found" 但不说是哪个文件，怎么查？
> 用 `strace -f -e trace=file` 运行它（或 `-p` 附着），搜 `ENOENT`，看失败的 `openat` / `stat` 调用的路径参数；按搜索路径依次尝试时前几次失败是正常的，要看最终有没有一次成功。
