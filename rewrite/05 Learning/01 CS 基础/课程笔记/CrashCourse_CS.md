---
title: Crash Course Computer Science 完整课程笔记
description: 40 集计算机全景：从晶体管、CPU 到操作系统、网络、安全与 AI
course: Crash Course Computer Science
source: https://thecrashcourse.com/topic/computerscience/
updated: 2026-10-22
tags:
  - 计算机基础
  - CrashCourse
  - 学习笔记
---

# Crash Course Computer Science 完整课程笔记

> **前置知识**：无。深入编程见 [[05 Learning/01 CS 基础/课程笔记/CS50_2024_完整课程笔记|CS50 2024 完整课程笔记]]，深入系统见 [[05 Learning/01 CS 基础/课程笔记/CSAPP_完整课程笔记|CSAPP 完整课程笔记]]，深入网络见 [[05 Learning/01 CS 基础/课程笔记/计算机网络|计算机网络]]

> [!abstract] 要点
> - 计算机是一层层抽象搭起来的：电压与晶体管 → 逻辑门 → ALU / 寄存器 / 内存 → CPU 取指-译码-执行 → 指令集 → 编译器 → 操作系统 → 文件 / 网络 / GUI → 应用与 AI 系统。每一层给上一层提供接口、隐藏实现；出了性能、正确性、安全问题，就沿层级往下查。
> - 一串 bit 本身没有含义，类型和编码决定它是整数、字符、浮点数还是指令；有限位宽带来溢出和精度误差。
> - 程序性能 = 算法复杂度 × 每步在 CPU 上的代价 × 内存访问是否命中 cache，三者缺一不可。
> - 操作系统用 user / kernel mode、虚拟内存和权限把进程隔离开；网络和安全建立在分层协议、加密和最小权限上。
> - 课程录制于 2017 年，硬件参数和 AI 部分要结合今天重新判断。

| 项目 | 内容 |
|---|---|
| 课程 | Crash Course Computer Science，40 集，每集约 10 分钟 |
| 链接 | [官方课程页](https://thecrashcourse.com/topic/computerscience/) · [YouTube 播放列表](https://www.youtube.com/playlist?list=PL8dPuuaLjXtNlUrzyH5r6jN9ulIgZBpdo) · [Bilibili 中文精校版](https://www.bilibili.com/video/BV1EW411u7th) |
| 前置 | 无 |

---

## 1. 早期计算与电子计算（Ep.1–2）

这一部分重在两条线索：计算设备为何从机械结构转向电子开关；硬件结构和程序怎样逐渐分离。人物和年份不必背。

### Ep.1 Early Computing

计算设备的发展来自稳定记录数据、重复执行规则和减少人工错误的需要。

| 设备或方案  | 能完成的工作      | 主要限制             |
| ------ | ----------- | ---------------- |
| 算盘     | 辅助十进制计算     | 运算步骤仍由人控制        |
| 机械计算器  | 用齿轮完成加减等运算  | 磨损、速度和复杂度受机械结构限制 |
| 差分机设想  | 自动计算并打印数表   | 加工精度和成本过高        |
| 分析机设想  | 存储、运算和可编程控制 | 当时未完整建成          |
| 穿孔卡制表机 | 批量统计结构化数据   | 程序能力有限，依赖专用设备    |


Charles Babbage 的分析机设计已经包含运算、存储、控制流和输入输出。Ada Lovelace 进一步认识到，只要信息能够编码，机器处理的对象就不必局限于数值。这是通用计算的重要思想。"第一台计算机"是谁没有唯一答案，取决于你要求它是电子的、通用的还是可编程的。

### Ep.2 Electronic Computing

机械继电器可以用低电流控制另一个电路，但切换慢并存在机械磨损。真空管没有机械触点，速度更快，但体积大、耗电高、发热严重。晶体管进一步降低了体积和功耗，并提高可靠性。

数字电路通常选用两个稳定电压区间表示两种逻辑状态：

```text
低电压区间 → 逻辑 0
高电压区间 → 逻辑 1
```

`0` 和 `1` 是对物理信号的抽象。实际电压不是理想数学值，电路通过阈值和噪声容限把一段电压解释为同一个逻辑状态。

采用二值逻辑的原因：

- 两个状态容易在存在噪声时稳定地区分。
- 晶体管适合实现开关和信号放大。
- 布尔代数提供了完整的数学体系。
- 它是可靠性、成本和制造复杂度之间的工程选择，而不是唯一可能方案。

课程里提到的 1947 年 Harvard Mark II 继电器里夹着飞蛾的故事是真的，但"bug"指工程故障的说法在那之前就有了，这件事只是让这个词更出名。

---

## 2. 布尔逻辑与信息表示（Ep.3–4）

### Ep.3 Boolean Logic & Logic Gates

#### 布尔运算

| A | B | NOT A | A AND B | A OR B | A XOR B |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 0 | 1 | 1 |
| 1 | 1 | 0 | 1 | 1 | 0 |

- `NOT` 反转输入。
- `AND` 仅在两个输入都为 `1` 时输出 `1`。
- `OR` 在至少一个输入为 `1` 时输出 `1`。
- `XOR` 在输入不同时输出 `1`。

晶体管可以让控制端的电压决定另一条电流路径是否导通。多个晶体管按特定结构连接，可以实现逻辑门。逻辑门描述输入输出关系，并不等于某一种固定的晶体管电路。

#### 组合逻辑与时序逻辑

- **组合逻辑**：输出只由当前输入决定，例如加法器、选择器和译码器。
- **时序逻辑**：输出还取决于先前状态，例如寄存器、计数器和状态机。

如果只有组合逻辑，电路可以计算，但不能记住之前发生的状态。

#### 功能完备性

只使用 NAND 或只使用 NOR，也能组合出任意布尔函数：

```text
NOT A   = A NAND A
A AND B = NOT(A NAND B)
A OR B  = (NOT A) NAND (NOT B)
```

这表示 NAND 在逻辑上功能完备，不表示现代芯片只使用 NAND 门。实际设计还要考虑延迟、面积、功耗和布线。

德摩根律可用于变换和化简逻辑：

```text
NOT(A AND B) = (NOT A) OR (NOT B)
NOT(A OR B)  = (NOT A) AND (NOT B)
```

### Ep.4 Representing Numbers and Letters with Binary

#### bit、byte 与位宽

- **bit**：一个二进制位，值为 `0` 或 `1`。
- **byte**：通常为 8 bits。
- **位宽**：用于表示一个值的 bit 数量。
- `n` bits 可以形成 `2^n` 种不同位模式。

`8 bits` 有 256 种组合。组合本身没有含义，必须结合类型或编码解释。

#### 整数

```text
二进制：1 0 1 1
位权：  8 4 2 1
数值：  8 + 0 + 2 + 1 = 11
```

`w` 位无符号整数范围为 `0` 到 `2^w - 1`。`w` 位补码整数范围为 `-2^(w-1)` 到 `2^(w-1)-1`。

8 位补码中的 `-3`：

```text
 3          00000011
按位取反    11111100
加 1        11111101
```

同一个加法电路因此可以处理正负数。但 C 的**有符号整数溢出属于未定义行为**；无符号运算才按模 `2^w` 回绕。不能把硬件现象直接当作语言保证。

**十六进制**：二进制太长，常用十六进制书写，每个十六进制位正好对应 4 个 bit：`0b1111_1101 = 0xFD = 253`。内存地址、颜色值（`#FF8800`）、哈希值都习惯用十六进制写。

#### 浮点数

**是什么**：用科学计数法的二进制版本表示实数。IEEE 754 单精度（32 位）分为：

```text
sign | exponent | fraction
 1 位    8 位       23 位
值 = (-1)^sign × 1.fraction × 2^(exponent - 127)
```

双精度（64 位，Python 的 `float`、C 的 `double`）是 1 / 11 / 52 位。指数让它能表示极大和极小的数，代价是**有效数字位数固定**：单精度约 7 位十进制有效数字，双精度约 15–16 位。

**为什么会有误差**：`0.1` 在二进制里是无限循环小数 `0.000110011001100…`，只能截断保存最接近的值。单精度存的 `0.1` 实际是 `0.100000001490116…`，双精度存的是 `0.1000000000000000055…`。误差在运算中累积：

```python
0.1 + 0.2 == 0.3  # 通常为 False
0.1 + 0.2         # 0.30000000000000004
```

**常见坑**：
- 比较浮点数用 `abs(a - b) < 1e-9` 或 `math.isclose`，不要用 `==`。
- 钱不要用浮点数存，用整数"分"或十进制库（Python 的 `decimal`）。
- 大数加小数会"吃掉"小数：单精度下 `1e8 + 1` 仍是 `1e8`，因为有效位数不够。
- 这不是"计算机算错了"，而是有限位宽下的确定、可预期的舍入。

#### 字符编码

- **ASCII**：7 位，给 128 个字符编号：`A` = 65（`0x41`），`a` = 97，`0` = 48。只覆盖英文。
- **Unicode**：给全世界每个字符分配一个编号，叫 **code point**，写作 `U+6C49`（"汉"）。它只是编号，不规定怎么存。
- **UTF-8**：把 code point 存成 1–4 个 byte 的编码方式，也是今天网页和文件的主流编码。规则是编号越大用的字节越多，并且兼容 ASCII：

| code point 范围 | 字节数 | 例子 |
|---|---|---|
| `U+0000`–`U+007F` | 1 | `A` → `41` |
| `U+0080`–`U+07FF` | 2 | `é`（`U+00E9`）→ `c3 a9` |
| `U+0800`–`U+FFFF` | 3 | `汉`（`U+6C49`）→ `e6 b1 89` |
| `U+10000` 以上 | 4 | `😀`（`U+1F600`）→ `f0 9f 98 80` |

所以 byte 不等于"一个字符"：`len("汉")` 在 Python 里是 1（字符数），`len("汉".encode())` 是 3（字节数）。用错编码读文件就会出现乱码：把 UTF-8 的 `e6 b1 89` 按另一种编码解读，会得到完全不同的字符。

#### 图像、音频、视频

- **位图**：图像 = 像素矩阵，每个像素若干颜色通道。常见的 RGB 每通道 8 bit（0–255），一个像素 3 字节，但这只是常见格式，HDR 会用 10 bit 或更多。
- **数字音频**：按 **sample rate**（采样率）每秒取若干次振幅，按 **bit depth** 把振幅量化成整数。CD 是 44.1 kHz、16 bit、双声道：每秒 `44100 × 2 字节 × 2 = 176400` 字节，约 1.4 Mbps。
- **视频**：连续图像 + 音频 + 时间信息。未压缩数据量巨大，所以几乎都要压缩（见 Ep.21）。

同一串 `01000001` 可以解释为整数 `65`、ASCII 字符 `A`，也可以是更大结构的一部分。binary 是表示方式，不是某种文件类型；含义来自格式和程序上下文。

**自测题**

> [!question]- AND、OR、NOT、XOR 分别在什么时候输出 1？
> `NOT` 反转输入：输入 0 输出 1。`AND` 只有两个输入都为 1 时输出 1。`OR` 至少一个输入为 1 时输出 1。`XOR` 两个输入不同时输出 1。

> [!question]- 组合逻辑和时序逻辑有什么区别？
> 组合逻辑的输出只由当前输入决定，例如加法器、选择器、译码器。时序逻辑的输出还取决于先前的状态，例如寄存器、计数器、状态机。只有组合逻辑的电路能计算，但记不住之前发生过什么。

> [!question]- 为什么 `n` 个 bit 有 `2^n` 种组合？
> 每个 bit 独立取 0 或 1 两种值，`n` 个 bit 的组合数是 `2 × 2 × … × 2 = 2^n`。例如 8 bits 有 256 种位模式。位模式本身没有含义，要结合类型或编码来解释。

> [!question]- 无符号整数、补码整数和浮点数有什么区别？
> `w` 位无符号整数表示 `0` 到 `2^w - 1`。`w` 位补码整数表示 `-2^(w-1)` 到 `2^(w-1) - 1`，负数等于对应正数按位取反再加 1，因此同一个加法电路能处理正负数。浮点数（IEEE 754）由 `sign | exponent | fraction` 三部分组成，用有限 bits 近似实数，像 `0.1` 这样的值只能保存邻近值。

> [!question]- Unicode code point 和 UTF-8 有什么区别？
> Unicode 给每个字符分配一个编号，即 code point。UTF-8 是把 code point 编码成 1–4 个 bytes 的具体方式。一个是“字符的编号”，一个是“编号怎样存成字节”，所以一个字符可能占多个 bytes。

```quiz
单选：内存里有一个 8 位位模式 `11111101`。下面哪个说法是对的？
- [ ] 它一定表示 `-3`，因为最高位是 1
- [ ] 它一定表示 `253`，因为二进制本来就是无符号的
- [x] 当作无符号整数是 `253`，当作 8 位补码整数是 `-3`，具体是哪个由类型决定
- [ ] 这不是合法的整数位模式，只能是某个字符
> 位模式本身没有含义。按无符号解释：`128+64+32+16+8+4+1 = 253`；按补码解释：正文里 `3` 取反加 1 正好得到 `11111101`，所以是 `-3`。程序用什么类型读它，它就是什么值。
> "最高位是 1 就是负数"只在把它当有符号数时成立；二进制只是表示方式，不自带有无符号；8 位的 256 种组合都是合法的位模式。
```

```quiz
单选：Python 中 `s = "汉A"`，`len(s)` 和 `len(s.encode("utf-8"))` 分别是多少？
- [ ] 2 和 2
- [x] 2 和 4
- [ ] 4 和 4
- [ ] 2 和 6
> `len(s)` 数的是字符（code point）个数，是 2。编码成 UTF-8 后，`汉`（`U+6C49`）在 `U+0800–U+FFFF` 区间占 3 字节，`A` 是 ASCII 占 1 字节，合计 4。
> "2 和 2"把一个字符等同于一个字节；"4 和 4"把字节数当成了字符数；"2 和 6"误以为每个字符都占 3 字节，但 UTF-8 兼容 ASCII，英文字母只占 1 字节。
```

---

## 3. ALU、存储与 CPU（Ep.5–9）

### Ep.5 How Computers Calculate — the ALU

半加器把两个 1-bit 输入相加：

```text
sum   = A XOR B
carry = A AND B
```

全加器还接受低位进位 `Cin`：

```text
sum  = A XOR B XOR Cin
Cout = (A AND B) OR (Cin AND (A XOR B))
```

多个全加器可以连接成多位加法器。最简单的 ripple-carry adder 必须等待进位逐级传播；实际处理器会用更复杂的结构降低延迟。

ALU 接收操作数和控制码，执行整数加减、逻辑运算、移位和比较，并可能产生 zero、carry、overflow、negative 等状态。具体 flags 由 ISA 规定。

**Carry 与 signed overflow**

```text
8-bit unsigned: 255 + 1 → 0，并产生 carry-out
8-bit signed:   127 + 1 → 位模式 10000000，发生 signed overflow
```

carry 常用于无符号运算；signed overflow 表示补码结果超出有符号范围。两者不能混为一谈。

### Ep.6 Registers and RAM

锁存器和触发器能保存一个 bit；寄存器保存一组 bits，并由控制信号决定何时加载新值。

- **latch**：通常对电平敏感。
- **flip-flop**：通常在时钟边沿更新。
- **register**：CPU 可以直接读取和写入的一组状态。

| 类型 | 基本特征 | 常见用途 |
|---|---|---|
| SRAM | 快、面积大、成本高 | CPU cache |
| DRAM | 需刷新、密度高 | 主内存 |

因此“RAM 是大量锁存器”只描述抽象功能，不能准确描述现代 DRAM 的实现。

内存可以抽象为按地址编号的 bytes。读取 32-bit 整数通常访问连续 4 bytes。多字节值的排列顺序由端序决定：little-endian 把最低有效 byte 放在最低地址，big-endian 相反。

例：把 `0x12345678` 存到地址 `0x100` 开始的 4 个字节：

```text
地址            0x100  0x101  0x102  0x103
little-endian    78     56     34     12     （x86-64、绝大多数 ARM 设备）
big-endian       12     34     56     78     （网络协议头规定的"网络字节序"）
```

所以写网络程序时要用 `htonl` / `ntohl` 之类的函数在主机字节序和网络字节序之间转换。

```text
寄存器 → L1 → L2 → L3 → DRAM → SSD/HDD
快、小、贵                    慢、大、便宜
```

层次结构依赖程序的时间局部性和空间局部性。“随机访问”表示可以按地址直接访问，并不代表所有访问延迟相同。

### Ep.7 The Central Processing Unit

简化 CPU 的主要组成：

- PC：下一条指令地址。
- instruction register：当前指令。
- register file：通用寄存器集合。
- ALU：执行计算和地址运算。
- control unit：根据指令产生控制信号。
- memory interface：读写指令和数据。

#### Fetch–Decode–Execute

```text
1. Fetch：从 PC 指向的地址读取指令
2. Decode：识别 opcode、寄存器、立即数等字段
3. Read operands：读取寄存器或内存
4. Execute：ALU 运算或地址计算
5. Memory：必要时读写数据内存
6. Write back：结果写入目标寄存器
7. Update PC：顺序前进或转到分支目标
```

`if`、`while` 和 `for` 最终都通过比较和改变 PC 的控制流指令实现。

时钟协调同步电路更新状态。`3 GHz` 是每秒约 30 亿个周期，不等于每秒完成 30 亿条指令：一条指令可能跨多个周期，一个周期也可能完成多条指令。

```text
CPU time = instruction count × cycles per instruction × cycle time
```

### Ep.8 Instructions & Programs

机器指令是具有规定格式的位模式，可能包含 opcode、寄存器编号、立即数和寻址信息。ISA 定义软件可见的契约，包括指令语义、寄存器、数据类型和异常行为。x86-64、ARM64 与 RISC-V 是不同 ISA。

```asm
LOAD  R1, [0x2000]
LOAD  R2, [0x2004]
ADD   R3, R1, R2
STORE [0x2008], R3
```

存储程序计算机把指令和数据都保存在可寻址存储中。位模式本身不会声明“我是代码”；执行路径、文件格式、装载器和页权限共同决定怎样解释它。现代 OS 通常使用读、写、执行权限降低错误和攻击风险。

### Ep.9 Advanced CPU Designs

#### Cache

**为什么**：CPU 一个周期不到 1 ns，而访问 DRAM 要 60–100 ns 左右，如果每次都等内存，CPU 大部分时间在空转。cache 是 CPU 旁边的小块 SRAM，存放最近用过的数据。

**怎么工作**：CPU 按 **cache line**（常见 64 字节）在存储层级之间搬运数据。读一个 `int` 时，它所在的整行 64 字节都被搬进 cache。一次访问可能在 L1（约 1 ns）、L2、L3 命中，也可能一路落到 DRAM。

**局部性**：
- **时间局部性**：刚访问过的数据很可能马上再用（循环变量）。
- **空间局部性**：访问了某地址，附近地址很可能也要用（顺序遍历数组）。

**例子**：C 语言二维数组按行存储，下面两段代码做的加法完全一样，但大数组上按行遍历通常快好几倍：

```c
// 按行：连续地址，一条 cache line 里的 16 个 int 都被用上
for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
        sum += a[i][j];

// 按列：每次跳过一整行，几乎每次访问都换一条 cache line
for (int j = 0; j < N; j++)
    for (int i = 0; i < N; i++)
        sum += a[i][j];
```

cache 是否有效取决于访问模式，而不只是数据总量；链表这种节点散落在内存各处的结构，往往比数组慢得多。

#### Pipelining

```text
Cycle 1: I1-F
Cycle 2: I1-D  I2-F
Cycle 3: I1-E  I2-D  I3-F
```

流水线主要提高吞吐量，不会自动同比缩短单条指令延迟。它会遇到：

- data hazard：后续指令依赖尚未产生的结果。
- control hazard：分支结果尚未确定。
- structural hazard：指令竞争同一硬件资源。

处理方法包括 forwarding、stall、branch prediction 和 speculative execution。

#### Superscalar、Out-of-Order 与多核

- superscalar：一个周期发射或完成多条指令。
- out-of-order execution：准备好的指令可先执行。
- retirement：按程序顺序确认结果，维持可见语义。
- multicore：多个核心并行执行多个 thread。

这些技术提高性能，也增加复杂度、功耗和安全风险（2018 年公开的 Spectre / Meltdown 就是利用推测执行在 cache 里留下的痕迹窃取数据）。多核不会自动加速串行程序；软件必须暴露并行性并正确处理共享状态。

**自测题**

> [!question]- carry 和 signed overflow 有什么区别？
> carry 用于无符号运算：8-bit 无符号 `255 + 1` 得 0，并产生 carry-out。signed overflow 表示补码结果超出了有符号范围：8-bit 有符号 `127 + 1` 得到位模式 `10000000`（即 -128）。两者是不同的 flag，含义不能混用。

> [!question]- SRAM、DRAM、cache 和 register 有什么区别？
> register 是 CPU 能直接读写的一组状态，位于存储层次最顶端。SRAM 快、面积大、成本高，常用来做 CPU cache。DRAM 需要定期刷新、密度高，用作主内存。cache 是位于寄存器和 DRAM 之间、按 cache line 搬运数据的存储层级，和 register 不是同一种存储结构。

> [!question]- 描述一条指令的 fetch–decode–execute 过程。
> Fetch：从 PC 指向的地址读取指令。Decode：识别 opcode、寄存器、立即数等字段。Read operands：读取寄存器或内存。Execute：ALU 运算或地址计算。Memory：必要时读写数据内存。Write back：把结果写入目标寄存器。Update PC：顺序前进，或转到分支目标。

> [!question]- branch 指令怎样改变程序的执行路径？
> 正常情况下，PC 在每条指令执行后顺序前进。分支指令根据比较结果把 PC 改成分支目标地址，下一次 fetch 就从新地址取指令。`if`、`while`、`for` 最终都是靠比较加改变 PC 的控制流指令实现的。

> [!question]- ISA 和微体系结构有什么区别？
> ISA 是软件可见的契约，规定指令语义、寄存器、数据类型和异常行为，例如 x86-64、ARM64、RISC-V。微体系结构是某个处理器实现这份契约的内部设计，例如 pipeline、cache、superscalar、out-of-order。同一个 ISA 可以有不同的微体系结构，只要程序看到的结果符合 ISA 语义。

> [!question]- 什么是 pipeline hazard？分支预测和乱序执行解决什么问题？
> 流水线让多条指令的不同阶段重叠执行，提高吞吐。hazard 是阻碍重叠的情况：data hazard（依赖尚未产生的结果）、control hazard（分支结果未定）、structural hazard（争用同一硬件资源）。处理方法包括 forwarding、stall、branch prediction（先猜分支方向继续取指）和 speculative execution。out-of-order execution 让准备好的指令先执行，再由 retirement 按程序顺序确认结果，所以程序看到的结果不会乱序。

```quiz
多选：关于 CPU 性能，下面哪些说法是对的？
- [x] `3 GHz` 表示每秒约 30 亿个时钟周期，但每秒完成的指令数不一定是 30 亿
- [x] pipeline 主要提高吞吐量，不保证单条指令的延迟按比例缩短
- [x] 由 `CPU time = 指令数 × CPI × 周期时间` 可知，只看时钟频率无法判断哪个 CPU 更快
- [ ] 开启 out-of-order execution 后，程序看到的结果也可能乱序
- [ ] 换成多核 CPU，单线程的串行程序会自动变快
> 一条指令可能要多个周期，一个周期也可能完成多条指令，所以频率只是公式里的一项。流水线让多条指令重叠执行，提高的是单位时间完成的指令数。
> 乱序执行后，retirement 会按程序顺序确认结果，程序可见的语义不变；多核只有在软件暴露出并行性时才有用，串行程序只会跑在一个核上。
```

---

## 4. 程序、语言与软件工程（Ep.10–17）

### Ep.10 Early Programming

早期程序通过插接板、开关或穿孔卡输入，修改程序可能意味着重新布线或准备物理介质。存储程序架构让指令和数据进入同一存储系统，程序可以被装载、复制和修改。

Grace Hopper 推动了编译器和更接近人类表达的编程方式。核心不是让机器直接“理解自然语言”，而是用翻译工具把高级表示系统地转换为机器可执行表示。

### Ep.11 The First Programming Languages

| 层级 | 示例 | 与硬件的关系 |
|---|---|---|
| 机器码 | 二进制指令 | 由 ISA 直接规定 |
| 汇编 | `mov`、`add`、`jmp` | 基本对应机器指令 |
| 高级语言 | C、Python、Java | 提供变量、函数、类型和抽象 |

汇编器把助记符转成机器码。编译器把高级语言转换为低层表示或目标代码。解释器执行源程序或中间表示。现代 Runtime 常混用 AOT、bytecode interpretation 和 JIT，因此“编译型/解释型语言”不是严格二分。

以 C 为例：

```text
source
  ↓ preprocessing：处理宏和 include
expanded source
  ↓ compilation：检查并生成低层代码
assembly / IR
  ↓ assembling：产生 object file
object files
  ↓ linking：解析符号并合并库
executable
```

### Ep.12 Programming Basics — Statements & Functions

- variable：给值或存储位置命名。
- assignment：改变程序状态。
- expression：计算一个值。
- condition：根据布尔结果选择路径。
- loop：重复执行控制流。
- function：具有输入、输出和局部状态的可复用单元。

```python
def count_positive(values):
    count = 0
    for value in values:
        if value > 0:
            count += 1
    return count
```

scope 决定名字在哪里可见；lifetime 决定对象存在多久。函数调用通常创建 stack frame，记录参数、局部变量、保存的寄存器和返回位置。递归调用会创建多个 frame。

### Ep.13 Intro to Algorithms

算法是对输入执行有限、明确步骤并产生输出的过程。至少要评价：

- correctness：是否对合法输入给出正确结果。
- time complexity：步骤怎样随输入增长。
- space complexity：需要多少额外存储。
- constraints：输入是否有序、是否可修改、数值范围多大。

| 复杂度 | 典型例子 |
|---|---|
| `O(1)` | 数组按下标访问 |
| `O(log n)` | 有序数组二分查找 |
| `O(n)` | 线性扫描 |
| `O(n log n)` | merge sort |
| `O(n²)` | 简单成对比较 |
| `O(2^n)` | 枚举所有子集 |

Big-O 描述增长趋势，不是精确秒数。常数、cache、输入分布和实现语言仍会影响实际性能。

**例子：二分查找为什么是 `O(log n)`**。在有序数组里找目标值，每次和中间元素比较，就能扔掉一半：

```python
def binary_search(a, target):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == target:
            return mid
        if a[mid] < target:
            lo = mid + 1   # 目标只可能在右半边
        else:
            hi = mid - 1   # 目标只可能在左半边
    return -1
```

100 万个元素，线性扫描最坏要比较 100 万次；二分查找每次减半，`log2(10^6) ≈ 20`，最多约 20 次。前提是数组**已排序**，否则二分的结论不成立。

### Ep.14 Data Structures

| 数据结构 | 主要性质 | 常见代价 |
|---|---|---|
| array | 连续存储、按下标访问 | 下标 `O(1)`，中间插入常为 `O(n)` |
| linked list | 节点通过指针连接 | 随机访问 `O(n)` |
| stack | LIFO | push/pop 通常 `O(1)` |
| queue | FIFO | enqueue/dequeue 通常 `O(1)` |
| hash table | hash 定位 bucket | 平均查找 `O(1)`，最坏可退化 |
| balanced tree | 维护有序关系 | 查找通常 `O(log n)` |
| graph | 节点与边表示关系 | 遍历常为 `O(V+E)` |

不存在对所有操作都最优的数据结构。选择取决于主要操作、是否要求有序、内存预算和并发方式。

**哈希表怎么做到平均 `O(1)`**：用 hash 函数把 key 变成整数，再对数组长度取模得到下标（bucket），直接跳到那个位置，不用逐个比较。

- **冲突**：两个 key 落到同一个 bucket。常见处理是**链地址法**（每个 bucket 挂一个链表）或**开放寻址**（往后找空位）。
- **负载因子** = 元素数 / bucket 数。超过阈值（如 0.75）就把数组扩大一倍并重新放置所有元素，保证每个 bucket 平均只有常数个元素。单次扩容是 `O(n)`，但摊到每次插入上仍是 `O(1)`。
- **最坏情况**：所有 key 都撞进同一个 bucket，查找退化成 `O(n)`。攻击者如果能构造大量冲突的 key，可以拖垮服务器，所以很多语言的字符串 hash 带随机种子。
- **代价**：不保持顺序。需要"按顺序遍历"或"找大于 x 的最小 key"时，用平衡树。

延伸：[[05 Learning/02 算法/_待合并/Stack_栈.md|Stack 栈]]、[[05 Learning/02 算法/_待合并/Trie_字典树.md|Trie 字典树]]、[[05 Learning/02 算法/_待合并/Tree_Recursion_DFS.md|Tree / Recursion / DFS]]。

### Ep.15 Alan Turing

图灵机是计算模型，不是现代 CPU 结构图。它包含有限控制状态、可读写纸带和读写头，可以表达一般计算过程。

停机问题说明：不存在一个通用算法，能够对任意程序和输入都正确判断程序是否最终停止。这与“机器现在不够快”不同，而是说明某类要求不存在通用算法。

证明思路是反证：假设存在 `halts(p, x)` 总能正确回答"程序 `p` 在输入 `x` 上会不会停"。构造一个程序 `D(p)`：如果 `halts(p, p)` 说会停，`D` 就进入死循环；否则 `D` 立即停止。现在问 `D(D)`：如果它停，按构造它应该死循环；如果它不停，按构造它应该停止。两种情况都矛盾，所以 `halts` 不可能存在。实际影响是：编译器、静态分析工具只能对**部分**程序给出"一定会终止"或"一定有 bug"的结论，不可能做到对所有程序都完美判断。

图灵测试讨论机器在对话中的表现是否可与人区分。它不是智能、理解或意识的完整定义。

### Ep.16 Software Engineering

软件工程关注多人、长期、持续变化的软件怎样保持可理解和可验证：

- requirement：明确系统应做什么。
- design：定义模块、接口、数据和失败方式。
- implementation：实现约定。
- testing：验证行为与边界。
- version control：记录和合并变化。
- review：检查设计、正确性和风险。
- deployment/operation：交付并观察真实运行状态。

好 API 应明确输入输出、成功失败条件、状态变化、性能约束和前置条件。AI 提高了生成速度，但没有取消接口、测试、review 和可观测性。

### Ep.17 Integrated Circuits & Moore's Law

集成电路把大量晶体管制造在同一芯片上，降低单个逻辑功能的成本，并提高速度和可靠性。

Moore's Law 是晶体管数量长期增长趋势的观察（大约每两年翻一番），不是物理定律，也不等于单线程性能同比增长。大约 2005 年后，时钟频率基本停在 3–5 GHz：频率再高功耗和发热就压不住（Dennard 缩放失效）。所以现代性能越来越依赖多核、SIMD、GPU/NPU、cache、先进封装、编译优化和能效。"3 nm"这样的制程名称也不再等同于某个晶体管物理尺寸。

**自测题**

> [!question]- 以 C 为例，源码变成可执行文件要经过哪些步骤？
> preprocessing 处理宏和 include → compilation 检查并生成汇编或 IR → assembling 产生 object file → linking 解析符号、合并库，得到 executable。

> [!question]- 在 `count_positive` 函数里，哪些部分分别是状态、分支、循环和函数调用？
> `count = 0` 和 `count += 1` 是赋值，改变程序状态。`if value > 0` 是分支，根据布尔结果选择路径。`for value in values` 是循环。`def count_positive(values)` 定义了一个有输入（`values`）、输出（`return count`）和局部状态的函数，调用它时通常会创建一个 stack frame。

> [!question]- correctness、time complexity 和 space complexity 分别评价什么？
> correctness：对合法输入是否给出正确结果。time complexity：步骤数怎样随输入规模增长。space complexity：需要多少额外存储。Big-O 描述的是增长趋势，不是精确秒数。

> [!question]- 怎样根据主要操作选择数据结构？
> 频繁按下标访问用 array（`O(1)`），但中间插入常为 `O(n)`。后进先出用 stack，先进先出用 queue。按 key 快速查找用 hash table（平均 `O(1)`，最坏可能退化）。需要维护有序关系用 balanced tree（`O(log n)`）。表示实体之间的关系用 graph。没有对所有操作都最优的结构，还要考虑是否要求有序、内存预算和并发方式。

> [!question]- 停机问题的结论是什么？
> 不存在一个通用算法，能对任意程序和输入都正确判断程序最终是否停止。这不是“机器还不够快”，而是这类问题在原理上就没有通用算法。

> [!question]- AI 能生成代码了，为什么接口、测试和版本控制仍然重要？
> 软件工程要解决的是多人、长期、持续变化的软件怎样保持可理解、可验证。接口明确输入输出、失败条件和前置条件；测试验证行为与边界；版本控制记录和合并变化。AI 提高了生成速度，但代码能运行不等于正确或设计合理，这些环节一个也省不掉。

```quiz
单选：算法 A 是 `O(n log n)`，算法 B 是 `O(n^2)`。在 `n = 10` 的小输入上实测，B 反而比 A 快。最合理的解释是？
- [ ] B 的复杂度一定分析错了，它其实也是 `O(n log n)`
- [x] Big-O 只描述输入变大时的增长趋势；输入很小时，常数、cache 和实现细节可能让 B 更快
- [ ] 说明 B 在所有输入规模下都比 A 快
- [ ] Big-O 是按秒计算的，测量结果和它矛盾就说明测量有误
> Big-O 忽略常数因子和低阶项，只说明规模增长时谁增长得更慢。小输入下，A 的常数开销可能更大；当 `n` 足够大时，`O(n^2)` 终究会比 `O(n log n)` 慢。
> 小规模实测结果并不能推翻复杂度分析，也不能外推到大规模；Big-O 本来就不表示精确运行时间，两者并不矛盾。
```

---

## 5. 操作系统、存储与文件（Ep.18–22）

### Ep.18 Operating Systems

操作系统不只是桌面界面，它的核心是**内核**：管理 CPU、内存和设备，并向应用提供受控接口。普通应用在 user mode 运行，不能直接执行特权操作；它通过 system call 请求创建进程、映射内存、读写文件或使用网络。

**system call 怎么工作**：CPU 有一个模式位。user mode 下执行特权指令（直接访问设备、改页表）会触发异常。应用要读文件时，把系统调用编号和参数放进约定的寄存器，执行一条特殊指令（x86-64 上是 `syscall`），CPU 切换到 kernel mode 并跳到内核预先登记的入口；内核检查权限、完成操作，再切回 user mode 返回结果。Python 的 `open()`、C 的 `printf` 最终都落到这类调用上。

- **program**：文件中的代码和数据。
- **process**：程序的一次运行实例，有虚拟地址空间和执行状态。
- **thread**：进程中的一条执行流；同进程线程通常共享地址空间。

调度器选择运行哪个 thread。context switch 保存和恢复寄存器、PC、栈指针等状态。多核可以真正并行执行多个 thread；单核并发主要来自交错执行。concurrency 与 parallelism 不相同。

**抢占式调度**：硬件定时器每隔几毫秒产生一次中断，CPU 被强制交回内核，调度器决定是继续当前线程还是换一个。所以一个死循环的程序不会让整台电脑卡死，别的程序照样能分到时间片。线程等待 I/O（读磁盘、等网络）时会主动让出 CPU，调度器把它挂起，等数据到了再唤醒。

#### Virtual Memory

每个进程看到独立虚拟地址空间。页表把虚拟页映射到物理页，并记录读、写、执行权限。

```text
virtual address
  → page-table translation
physical address
  → cache / DRAM
```

虚拟内存提供隔离、统一地址视图、按需分配、文件映射和共享内存。它不等于 swap；swap 只是页面在内存不足时可能使用的一种后备机制。

**翻译例子**：页大小 4 KiB = `2^12` 字节，所以虚拟地址的低 12 位是页内偏移，其余是虚拟页号。虚拟地址 `0x12345` → 页号 `0x12`、偏移 `0x345`。页表说页 `0x12` 映射到物理页 `0x7A`，物理地址就是 `0x7A345`。如果页表项标记"不在内存"或"只读却要写"，CPU 产生 **page fault**，交给内核处理：可能是按需分配一页、从磁盘读回来，也可能是非法访问，直接杀掉进程（就是 C 程序常见的 segmentation fault）。

### Ep.19 Memory & Storage

| 存储 | 断电后 | 主要用途 |
|---|---|---|
| register/cache/DRAM | 通常丢失 | 当前执行状态与工作数据 |
| SSD/HDD | 保留 | 文件与持久化数据 |
| firmware flash | 保留 | 启动与设备固件 |

HDD 通过旋转磁盘记录数据，随机小块访问受寻道和旋转等待影响。SSD 使用 NAND flash，需要按 page 读写、按更大的 erase block 擦除；控制器负责地址映射、wear leveling、garbage collection 和坏块管理。

TRIM 告诉 SSD 哪些逻辑块不再使用。由于重映射和预留空间，传统覆写不能保证可靠清除所有旧数据；敏感数据应采用设备安全擦除或加密密钥销毁。

- latency：一次操作需要多久。
- bandwidth：单位时间传输多少数据。
- IOPS：每秒完成多少次 I/O。

### Ep.20 Files & File Systems

文件是由文件系统管理的字节序列及元数据。类 Unix 文件系统可抽象为：

```text
directory entry: name → inode number
inode: metadata + pointers to data blocks
data blocks: file contents
```

路径解析会逐级读取目录项。程序调用 `open` 后通常得到 file descriptor；`read`、`write` 和 `close` 针对这个句柄操作，内核维护当前偏移、访问模式和底层对象。

例：打开 `/home/a/notes.txt` 时，内核从根目录的 inode 出发，在根目录的数据块里找到 `home` 对应的 inode 号，再在 `home` 里找 `a`，再找 `notes.txt`，最后拿到文件的 inode。每个进程启动时已经打开 0（stdin）、1（stdout）、2（stderr），所以第一次 `open` 通常返回 3。

```python
import os
fd = os.open("notes.txt", os.O_RDONLY)  # 返回一个小整数，比如 3
data = os.read(fd, 100)                 # 从当前偏移读最多 100 字节，偏移随之后移
os.close(fd)
```

文件名不在 inode 里，而在目录项里，所以一个 inode 可以有多个名字（**硬链接**），inode 记录有几个目录项指向它。删除文件（`rm`、`unlink`）只是移除一个目录项、把链接计数减 1；计数为 0 且没有进程还打开着它时，数据块才被回收。何时能够恢复取决于文件系统、日志、SSD TRIM、加密和后续写入，不能统一理解为“数据一定原封不动保留”。

### Ep.21 Compression

无损压缩必须恢复完全相同的数据，适合程序、文本和数据库：

- run-length encoding：编码连续重复值及次数。
- dictionary coding：用短引用替代重复片段。
- Huffman coding：高频符号使用较短编码。

**例子**：
- RLE：`AAAABBBCC` → `4A3B2C`，9 个字符变 6 个。对没有连续重复的数据（`ABCD`）反而变长。
- Huffman：字符串 `AAAABBC` 中 A 出现 4 次、B 2 次、C 1 次。固定长度编码每个字符 2 bit，共 14 bit。Huffman 让最常见的 A 用 1 位：`A=0`、`B=10`、`C=11`，共 `4×1 + 2×2 + 1×2 = 10` bit。任何编码都不是另一个编码的前缀（没有一个以 `0` 开头的其他码），所以解码时不需要分隔符也不会歧义。

有损压缩允许删除对使用场景不重要的信息，常用于图片、音频和视频，通常结合变换、量化、预测和熵编码。压缩率、失真、编码时间和解码成本需要权衡。已压缩或接近随机的数据很难再次明显压缩。

### Ep.22 Keyboards & Command Line Interfaces

键盘控制器产生 scan code；OS 结合布局、修饰键和输入法，把事件转换为字符或命令。按键、字符和 Unicode code point 不是同一层。

shell 解析命令、参数、重定向和管道，再启动程序：

```bash
rg "virtual memory" notes/ | sort > results.txt
```

`|` 连接前一个程序的 stdout 与后一个程序的 stdin；`>` 把最终输出写入文件。命令行的价值在于命令可以组合、记录和自动执行。shell 本身是运行在 user mode 的普通程序，不是内核；它通过 `fork` / `exec` 之类的系统调用启动其他程序。

**自测题**

> [!question]- kernel mode 和 user mode 有什么区别？
> 内核在 kernel mode 运行，管理 CPU、内存和设备。普通应用在 user mode 运行，不能直接执行特权操作，要通过 system call 请求内核创建进程、映射内存、读写文件或使用网络。

> [!question]- program、process 和 thread 有什么区别？
> program 是文件里的代码和数据。process 是程序的一次运行实例，有自己的虚拟地址空间和执行状态。thread 是进程中的一条执行流，同一进程的线程通常共享地址空间。

> [!question]- virtual address 怎样映射到 physical address？
> 每个进程看到独立的虚拟地址空间。页表把虚拟页映射到物理页，并记录读、写、执行权限。访问内存时，虚拟地址先经页表翻译成物理地址，再去 cache / DRAM 取数据。

> [!question]- latency、bandwidth 和 IOPS 有什么区别？
> latency：一次操作需要多久。bandwidth：单位时间传输多少数据。IOPS：每秒完成多少次 I/O。

> [!question]- 目录项、inode 和数据块是什么关系？
> 目录项把文件名映射到 inode number。inode 保存元数据，以及指向数据块的指针。数据块里存放文件内容。路径解析就是逐级读取目录项找到 inode 的过程。

> [!question]- lossless 和 lossy compression 有什么区别？
> 无损压缩必须能恢复出完全相同的数据，适合程序、文本和数据库，常见方法有 run-length encoding、dictionary coding、Huffman coding。有损压缩会删掉对使用场景不重要的信息，常用于图片、音频和视频，要在压缩率、失真和编解码成本之间权衡。

```quiz
多选：关于进程、线程和虚拟内存，下面哪些说法是对的？
- [x] 同一进程里的多个 thread 通常共享同一个地址空间
- [x] 两个进程可以使用同一个虚拟地址，但它们被映射到不同的物理页
- [ ] 虚拟内存就是把内存数据换到硬盘上的 swap
- [ ] shell 是内核的一部分，所以能直接执行特权操作
- [ ] 在单核 CPU 上，多个 thread 是真正同时执行的
> 线程是进程中的执行流，共享进程的地址空间。每个进程有独立的虚拟地址空间，页表各自把虚拟页映射到物理页，所以同一个虚拟地址在两个进程里可以指向不同的物理内存，这正是隔离的来源。
> swap 只是内存不足时可能用到的后备机制，虚拟内存还提供隔离、按需分配、文件映射等；shell 是运行在 user mode 的普通程序，要通过 system call 请求内核；单核上的并发来自交错执行，不是并行。
```

---

## 6. 图形界面与个人计算（Ep.23–27）

### Ep.23 Screens & 2D Graphics

framebuffer 保存要显示的像素值，显示控制器按刷新率读取并输出。若每个像素使用 32 bits：

```text
1920 × 1080 × 4 bytes ≈ 7.9 MiB / frame
```

这不包括多缓冲、深度缓冲等资源。raster graphics 保存像素；vector graphics 保存线、曲线和形状参数，显示时再栅格化。抗锯齿通过估计像素覆盖率等方法减弱边缘阶梯。

### Ep.24 The Cold War and Consumerism

战争和政府科研投入推动雷达、半导体、实时控制和网络；商业市场推动计算机降低成本、缩小体积并进入企业和家庭。技术发展受到资金、制造、标准、市场和政治共同影响，不是单条路线自然演进的结果。

### Ep.25 The Personal Computer Revolution

微处理器把 CPU 主要功能集成到单芯片，降低了计算机成本。个人计算机还依赖标准化总线、外设、操作系统、应用软件和面向消费者的软件分发。硬件平台与软件生态相互强化；开放标准和封闭集成有不同取舍。

### Ep.26 Graphical User Interfaces

现代 GUI 通常采用 event-driven programming：

```text
input event
  → event queue
  → handler updates state
  → layout / paint
  → compositor
  → display
```

关键概念包括 event loop、focus、input routing、layout、repaint、compositor 和 accessibility tree。窗口和按钮不是直接等于像素，而是经组件树、布局与图层生成最终画面。

**event loop 的坑**：界面线程一直在循环"取事件 → 处理 → 重绘"。60 Hz 屏幕每帧只有约 16.7 ms，如果某个事件处理函数里做了耗时操作（同步网络请求、读大文件），这一轮循环就停在那里，后面的点击和重绘都排着队，界面就"卡死"了。所以耗时工作要放到后台线程或异步任务里，完成后再通知界面更新。

### Ep.27 3D Graphics

```text
model vertices
  → world/view/projection transforms
  → clipping
  → rasterization
  → fragment shading
  → depth test / blending
  → framebuffer
```

- vertex：三维位置及属性。
- triangle：GPU 常处理的基本表面单元。
- projection：三维坐标转为屏幕空间。
- rasterization：确定三角形覆盖哪些像素。
- shader：在 GPU 上计算顶点或像素结果。
- depth buffer：决定哪个表面位于前方。

GPU 适合对大量元素执行相似运算。机器学习使用 GPU，是因为矩阵计算高度并行，而不是因为 GPU 只用于图形。

**自测题**

> [!question]- 一帧 1920 × 1080、每像素 32 bits 的未压缩 framebuffer 有多大？
> 32 bits = 4 bytes，所以 `1920 × 1080 × 4 bytes ≈ 7.9 MiB`。这还不包括多缓冲、深度缓冲等额外资源。

> [!question]- raster graphics 和 vector graphics 有什么区别？
> raster graphics 直接保存像素。vector graphics 保存线、曲线和形状的参数，显示时再栅格化成像素。

> [!question]- 一次输入事件是怎样变成屏幕更新的？
> input event 进入 event queue → handler 更新状态 → layout / paint → compositor 合成图层 → display 显示。这就是 GUI 的 event-driven programming 模型。

> [!question]- 3D rendering pipeline 有哪些主要阶段？
> model vertices → world/view/projection 变换 → clipping → rasterization（确定三角形覆盖哪些像素）→ fragment shading → depth test / blending → framebuffer。

> [!question]- 为什么 GPU 适合并行数值计算？
> GPU 擅长对大量元素执行相似的运算。机器学习里的矩阵计算高度并行，正好符合这种模式，所以机器学习使用 GPU 并不是因为 GPU“只用于图形”。

---

## 7. 网络、Web 与安全（Ep.28–33）

各层协议的完整机制（以太网、ARP、子网、路由、TCP 握手与拥塞控制、DNS、TLS 握手）见 [[05 Learning/01 CS 基础/课程笔记/计算机网络|计算机网络]]。

### Ep.28 Computer Networks

| 层次 | 主要问题 | 常见协议或对象 |
|---|---|---|
| link | 同一链路怎样传输 frame | Ethernet、Wi-Fi、MAC |
| internet | packet 怎样跨网络转发 | IP、router |
| transport | 进程之间怎样传输 | TCP、UDP、port |
| application | 应用怎样解释消息 | HTTP、DNS、SMTP |

packet switching 让不同 packet 共享链路并经过多个 router。网络不保证所有 packet 走相同路径，也不保证按顺序到达。

- MAC address：本地链路传输。
- IP address：跨网络路由。
- port：标识主机上的通信端点。
- domain name：由 DNS 解析的名称。

### Ep.29 The Internet

Internet 是许多独立网络通过共同协议形成的 network of networks。IP 提供 best-effort delivery：packet 可能丢失、重复、乱序或延迟。

| TCP | UDP |
|---|---|
| connection-oriented byte stream | message-oriented datagrams |
| 可靠、有序、重传 | 本身不保证可靠和有序 |
| flow/congestion control | 开销较低，应用决定处理方式 |

“UDP 更快”不是无条件结论。HTTP/3 使用构建在 UDP 上的 QUIC，由 QUIC 自行提供可靠传输、安全和连接迁移。

DNS 不只是“域名转 IP”，还包含 MX、TXT、CNAME 等记录。解析通常涉及本地缓存、recursive resolver 和 authoritative nameserver。

### Ep.30 The World Wide Web

Web 运行在 Internet 之上，不等于 Internet：Internet 是传输 packet 的网络基础设施，Web 是其上用 HTTP 传输、用 URL 互相链接的文档和应用；邮件、SSH、在线游戏也用 Internet，但不是 Web。

```text
URL parsing
  → DNS lookup
  → transport connection
  → TLS authentication / key agreement
  → HTTP request and response
  → browser parse / execute / render
```

HTTP 请求包含 method、target、headers 和可选 body；响应包含 status、headers 和 body。HTTPS 是通过 TLS 传输 HTTP，以获得机密性、完整性和服务器身份验证。

浏览器还要解析 HTML、计算 CSS、执行 JavaScript、layout、paint、composite，并执行同源策略、权限和进程隔离。

### Ep.31 Cybersecurity

安全需要围绕资产、威胁、攻击面和风险设计控制：

- confidentiality：未授权主体不能读取信息。
- integrity：信息不能被未授权修改。
- availability：授权用户能够使用系统。
- authenticity：确认对象或数据来源。

authentication 解决“你是谁”（密码、指纹、短信验证码）；authorization 解决“你能做什么”（普通用户不能删别人的帖子）。

**多因素认证（MFA）**：组合"你知道的"（密码）、"你拥有的"（手机、硬件密钥）、"你本身的"（指纹）中的两种以上。密码泄露时，攻击者还缺另一个因素。

**密码怎么存**：密码应使用 Argon2、scrypt、bcrypt 等专门 password hashing function 和随机 salt 保存，而不是明文或普通快速 hash。
- **为什么要 salt**：给每个用户生成一段随机值（salt），和密码拼在一起再 hash，salt 与结果一起存。这样两个用户都用 `123456`，存下来的 hash 也不同；攻击者也没法预先算好一张"常见密码 → hash"的大表（彩虹表）直接查。
- **为什么要慢**：SHA-256 这类 hash 设计得很快，GPU 每秒能算数十亿次，泄露的数据库可以被暴力穷举。专门的密码 hash 故意设计成慢、耗内存，并且可以调节代价参数，让每次验证花几十毫秒：对正常登录无感，对暴力破解是数量级的阻碍。

least privilege 要求用户、程序和服务只获得完成任务所需的最小权限。例如一个只负责读报表的服务，数据库账号就只给 `SELECT` 权限；它被攻破时，攻击者也删不了数据。

### Ep.32 Hackers & Cyber Attacks

常见攻击：

| 攻击 | 怎么做 | 主要防御 |
|---|---|---|
| phishing（钓鱼） | 伪造登录页或邮件骗你输入密码 | MFA、硬件密钥、核对域名 |
| credential stuffing（撞库） | 用别处泄露的账号密码批量尝试登录 | 不重复用密码、MFA、登录限速 |
| malware / ransomware | 恶意程序窃取数据，或加密文件勒索 | 及时更新、最小权限、离线备份 |
| injection（注入） | 把输入拼进 SQL / 命令，让数据被当成代码执行 | 参数化查询、不拼接命令 |
| memory corruption | 缓冲区溢出等覆盖内存，劫持控制流 | 内存安全语言、边界检查、ASLR / 栈保护 |
| privilege escalation | 拿到低权限后利用漏洞提权 | 最小权限、打补丁 |
| denial of service | 用大量请求耗尽资源 | 限流、CDN、弹性扩容 |
| supply-chain attack | 在依赖库或构建工具里植入恶意代码 | 锁定版本、校验签名、审查依赖 |

**SQL 注入例子**：

```python
# 危险：用户输入 name = "x' OR '1'='1" 时，WHERE 条件恒为真，返回所有用户
cur.execute("SELECT * FROM users WHERE name = '" + name + "'")

# 安全：参数化查询，数据库把 name 当成纯数据，永远不会当作 SQL 语法解析
cur.execute("SELECT * FROM users WHERE name = ?", (name,))
```

防御需要完整过程：

```text
prevent → detect → contain → recover
```

- 安全默认值和最小权限。
- 输入验证与参数化查询。
- 更新依赖和系统。
- 日志、监控和告警。
- 备份与恢复演练。
- incident response。

### Ep.33 Cryptography

- symmetric encryption：同一密钥加解密，适合大量数据。
- asymmetric cryptography：公钥与私钥用于密钥协商、签名和身份验证。
- hash：生成固定长度摘要，不是 encryption。
- MAC：用共享密钥验证完整性和密钥持有者。
- digital signature：私钥签名，公钥验证来源和完整性。

**hash 的性质**：同样输入永远得到同样输出；输入改一点，输出面目全非；不能从输出反推输入；很难找到两个不同输入得到同一输出（抗碰撞）。

```text
SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
SHA-256("abd") = a52d159f262b2c6ddb724a61840befc36eb30c88877a4030b65cbe86298449c9
```

下载软件时网站给出的 SHA-256 值，就是让你校验文件没被改过。

**公钥密码怎么用**：每人一对密钥，公钥公开、私钥自己保管。
- **加密**：Alice 想给 Bob 发秘密，用 **Bob 的公钥**加密，只有 Bob 的私钥能解开。
- **签名**：Bob 用**自己的私钥**对消息签名，任何人用 Bob 的公钥都能验证"确实是 Bob 签的、内容没被改"。
- 公钥运算比对称加密慢几个数量级，所以实际系统用公钥手段协商出对称密钥，再用对称加密传大量数据。

**容易混淆的三种操作**：encoding（如 Base64）只是换一种表示，任何人都能还原，不提供安全性；encryption 有密钥才能还原；hashing 单向，不能还原。

TLS 综合使用证书、公钥密码、密钥协商、对称加密和消息认证。CA 对域名和公钥绑定签名，客户端验证证书链、域名和有效期。HTTPS 保护的是传输过程，不保证网站内容本身可信。不要自己设计加密算法或协议，用经过审查的标准库，历史上大量漏洞来自"自己发明的加密"。

**自测题**

> [!question]- MAC address、IP address、port 和 domain name 分别用来做什么？
> MAC address 用于本地链路传输。IP address 用于跨网络路由。port 标识主机上的通信端点（哪个进程）。domain name 是给人用的名字，由 DNS 解析。

> [!question]- 一个 packet 从本机到远端大致经过怎样的路径？
> 应用层消息（如 HTTP）交给 transport 层（TCP/UDP，用 port 区分进程），再由 internet 层封装成 IP packet，经 link 层（Ethernet、Wi-Fi）以 frame 的形式发到本地链路。沿途 router 根据 IP 地址逐跳转发。不同 packet 可能走不同路径，也不保证按顺序到达。到达目标主机后，按 port 交给对应进程。

> [!question]- TCP、UDP 和 QUIC 分别扮演什么角色？
> TCP 是面向连接的字节流，提供可靠、有序、重传以及流量/拥塞控制。UDP 是面向消息的数据报，本身不保证可靠和有序，开销低，由应用决定怎样处理。QUIC 构建在 UDP 之上，自己提供可靠传输、安全和连接迁移，HTTP/3 就用它。

> [!question]- 追踪一次 HTTPS 请求的过程。
> URL parsing → DNS lookup 得到 IP → 建立 transport connection → TLS 认证服务器并协商密钥 → 发送 HTTP request（method、target、headers、可选 body），收到 response（status、headers、body）→ 浏览器解析、执行并渲染。

> [!question]- authentication 和 authorization 有什么区别？
> authentication 解决“你是谁”，authorization 解决“你能做什么”。两者不能互换。

> [!question]- encryption、hash、MAC 和 signature 有什么区别？
> symmetric encryption 用同一密钥加解密，保护机密性。hash 生成固定长度摘要，它不是加密。MAC 用共享密钥验证完整性和密钥持有者。digital signature 用私钥签名、公钥验证，证明来源和完整性。

```quiz
单选：用 HTTPS 访问一个网站，浏览器显示证书有效。由此可以得出哪个结论？
- [ ] 这个网站的内容可信，不会是钓鱼网站
- [x] 传输中的数据不能被中间人读取或篡改，并且服务器身份经过了 CA 签名的证书验证
- [ ] 用户已经通过了 authentication，可以访问网站的所有功能
- [ ] 数据到达服务器后也会一直保持加密存储
> HTTPS 是通过 TLS 传输 HTTP，提供的是传输过程中的机密性、完整性和服务器身份验证：客户端检查了证书链、域名和有效期。
> 它保护的是传输，不保证网站内容本身可信，钓鱼网站也可以申请有效证书；验证的是服务器的身份，不是用户的身份或权限；数据到了服务器以后怎么存，HTTPS 管不到。
```

```quiz
单选：一个网站要保存用户密码，下面哪种做法是正确的？
- [ ] 明文保存，方便用户找回密码
- [ ] 用 Base64 编码后保存，这样别人看不懂
- [ ] 用 SHA-256 这类普通快速 hash 计算一次后保存
- [x] 用 Argon2、scrypt、bcrypt 这类专门的 password hashing function，加随机 salt 后保存
> 专门的 password hashing function 被设计得故意很慢，配合随机 salt，即使数据库泄露，攻击者也很难批量破解。
> Base64 是 encoding，不是加密，任何人都能还原；普通快速 hash 的问题在于"快"，攻击者每秒能尝试海量密码；明文保存一旦泄露就全部暴露。
```

```quiz
单选：Alice 想发一条消息给 Bob，让 Bob 能确认这条消息确实是 Alice 发的、内容没被改过。她应该怎么做？
- [ ] 用 Bob 的公钥加密这条消息
- [x] 用 Alice 自己的私钥对消息签名，Bob 用 Alice 的公钥验证
- [ ] 用 Alice 自己的公钥签名，Bob 用 Alice 的私钥验证
- [ ] 对消息做一次 SHA-256，把 hash 和消息一起发
> 只有 Alice 持有她的私钥，所以只有她能产生能被 Alice 公钥验证通过的签名，这证明了来源和完整性。
> 用 Bob 的公钥加密保证的是机密性（只有 Bob 能读），不能证明是谁发的，任何人都能拿 Bob 的公钥加密；私钥从不交给别人；单纯的 hash 谁都能算，中间人改了消息再重新算一个 hash 就行，证明不了来源。
```

---

## 8. AI、人机交互与未来计算（Ep.34–40）

> [!warning] 时代补充
> 视频录制于 2017 年，之后出现了 Transformer（2017 年底）、大语言模型和生成式 AI，这一部分的产品形态和规模已经明显变化。

### Ep.34 Machine Learning & Artificial Intelligence

几个词的范围从大到小：**AI**（让机器表现出智能行为的所有方法，包括手写规则）⊃ **machine learning**（从数据中学习参数）⊃ **deep learning**（用多层神经网络学习）；**generative AI** 指生成文本、图像等新内容的模型，大多基于深度学习。

传统程序由开发者明确写规则；machine learning 从数据中优化模型参数，使模型在任务上降低 loss。

**最小例子**：用 `y = w·x` 拟合数据点 `(1, 2)`、`(2, 4)`。loss 取均方误差 `L = 平均((w·x − y)^2)`。从 `w = 0` 开始，每步按 `w ← w − η · dL/dw` 往让 loss 变小的方向挪一点（η 是学习率），几十步后 `w` 接近 2。神经网络是同样的流程，只是参数有几百万到几千亿个，梯度用反向传播计算。

```text
data
  → model prediction
  → loss compares prediction with target
  → optimizer updates parameters
  → evaluate on unseen data
```

- supervised learning：数据包含目标标签。
- self-supervised learning：从数据本身构造学习信号。
- reinforcement learning：agent 根据 reward 学习策略。

训练误差低不代表对新数据有效。必须检查 overfitting、data leakage、class imbalance、distribution shift 和不同群体上的系统误差。

现代 LLM 通常通过 token prediction 预训练，再用 instruction tuning、preference optimization 等方法改善交互。输出来自条件概率分布，不是确定事实。完整系统还需要 retrieval、tools、权限、日志、evaluation 和人工确认；数据质量、延迟、内存 / 显存、成本和失败恢复同样决定系统能否上线。

### Ep.35 Computer Vision

computer vision 把图像或视频映射为结构化结果：

- classification：整张图的类别。
- object detection：类别与 bounding box。
- segmentation：为像素分配类别或实例。
- tracking：跨帧维持对象身份。

现代模型常使用 CNN 或 Vision Transformer。性能受训练数据、分辨率、标注和部署环境影响；光照、遮挡、视角和分布偏移仍会造成失败。

### Ep.36 Natural Language Processing

文本经 tokenizer 转为 token IDs，再映射为向量。token 不等于单词：汉字、子词、空格和标点都可能形成 token。

Transformer 使用 attention 建模 token 间关系，并经多层参数变换形成上下文表示。模型能力来自结构、目标、数据和计算规模共同作用。

主要边界：

- 可能生成事实错误。
- prompt 中的恶意内容可能改变行为。
- context window 有限。
- 对未见分布和精确计算未必可靠。
- 输出可能继承训练数据偏差。

语言流畅度不能作为正确性的证据。

### Ep.37 Robots

```text
sensors → perception/state estimation → planning/control → actuators
                         ↑                         ↓
                         └────── feedback ────────┘
```

机器人必须处理传感噪声、延迟、动力学约束和安全边界。仿真中的成功不能直接证明真实环境可靠；机器人也不只是 AI 模型，还包含控制和物理系统。

### Ep.38 Psychology of Computing

人机交互关注系统怎样匹配人的感知、注意、记忆和决策能力：

- system status 应及时可见。
- 操作结果应提供明确 feedback。
- 减少必须记忆的信息。
- 保持概念和交互一致。
- 防止错误并提供恢复路径。
- accessibility 是接口质量的一部分。

dark pattern 利用注意、默认选项或信息不对称诱导用户作出不利决定。转化率上升不自动等于设计更好。

### Ep.39 Educational Technology

教育技术可以提供模拟、练习、反馈和个性化路径，但工具本身不能保证学习。有效学习仍依赖主动回忆、间隔练习、具体反馈、迁移和独立完成一部分困难思考。

AI tutor 可以解释和生成练习；如果它直接替代推理，会让“完成任务”和“真正掌握”分离。应把 AI 用于提示、对比和检查，而不是永久跳过思考。

### Ep.40 The Future of Computing

未来技术应分开判断：

1. **已经工程化但仍有限制**：云计算、可穿戴设备、生成式 AI、部分自动驾驶能力。
2. **正在研究且边界明显**：脑机接口、通用机器人、可靠自主 agent。
3. **高度推测**：精确 AGI 时间表、不可控 intelligence explosion 等。

面对 demo 继续追问：

- 在什么输入分布上有效？
- 失败率和失败后果是什么？
- 需要多少计算、能源和人工维护？
- 谁控制数据、模型和基础设施？
- 能否独立复现和评估？

**自测题**

> [!question]- 为什么训练误差低还不够，必须在没见过的数据上评估模型？
> machine learning 是在训练数据上优化参数、降低 loss。模型可能只是拟合了训练数据，对新数据并不有效。所以流程最后要在 unseen data 上评估，并检查 overfitting、data leakage、class imbalance、distribution shift 和不同群体上的系统误差。

> [!question]- overfitting、data leakage 和 distribution shift 分别是什么？
> overfitting：模型过度贴合训练数据，训练误差低，新数据上表现差。data leakage：评估或目标信息混进了训练过程，让评估结果虚高。distribution shift：部署时的数据分布和训练数据不同，模型效果下降。三者都会导致“训练分数高但部署不可靠”。

> [!question]- token、模型输出和事实来源有什么区别？
> token 是 tokenizer 切出的单元，不等于字符或单词，汉字、子词、空格和标点都可能成为 token。模型输出来自条件概率分布，不是确定事实，语言流畅也不能证明正确。需要可验证的事实时，完整系统要靠 retrieval、tools 等外部来源，并配合 evaluation 和人工确认。

> [!question]- 机器人的 perception–planning–control loop 是怎样的？
> sensors 采集数据 → perception / state estimation 估计环境和自身状态 → planning / control 决定动作 → actuators 执行，执行结果再通过 feedback 回到感知。整个回路要处理传感噪声、延迟、动力学约束和安全边界。

> [!question]- 怎样从 feedback、error recovery 和 accessibility 评价一个界面？
> feedback：系统状态是否及时可见，操作结果是否有明确反馈。error recovery：是否能防止错误，出错后是否有恢复路径。accessibility：是否照顾到不同能力的用户，它本身就是接口质量的一部分。另外还要看是否减少了用户必须记忆的信息、概念和交互是否一致。

> [!question]- 怎样区分一项技术已经具备的产品能力和关于未来的叙事？
> 先分类：已经工程化但有限制、正在研究且边界明显、高度推测。然后对 demo 追问：在什么输入分布上有效？失败率和失败后果是什么？需要多少计算、能源和人工维护？谁控制数据、模型和基础设施？能否独立复现和评估？

```quiz
单选：一个分类模型在测试集上准确率达到 99%，后来发现测试集里很多样本和训练集重复。这个问题最准确的名称是？
- [ ] overfitting
- [x] data leakage
- [ ] distribution shift
- [ ] class imbalance
> 测试集的信息混进了训练过程，模型等于提前见过考题，评估结果虚高，这就是 data leakage。
> overfitting 的典型表现是训练好、测试差，而这里测试分数本身就不可信；distribution shift 指部署时的数据和训练数据分布不同；class imbalance 指各类别样本数量悬殊。三者都可能让模型部署后表现不好，但成因不同。
```

---

## 9. 全课程主线

```text
电压与晶体管
  → logic gate
  → combinational / sequential circuit
  → ALU、register、memory
  → CPU data path 与 control
  → ISA / machine instruction
  → compiler / runtime
  → process / virtual memory / system call
  → file、network、GUI
  → application 与 AI system
```

### 综合自测题

> [!question]- 一行高级语言代码是怎样变成硬件状态变化的？
> 编译器（或 runtime）把它翻译成符合 ISA 的机器指令。CPU 按 fetch–decode–execute 执行这些指令：读取寄存器或内存中的操作数，ALU 计算，结果写回寄存器或内存，PC 前进或跳转。底层这些都是晶体管组成的逻辑门和时序电路在时钟驱动下更新状态。

> [!question]- 数据的位模式、类型和编码是什么关系？
> 位模式只是一串 0/1，本身没有含义。类型或编码决定怎样解释它：同一串 `01000001` 可以是整数 `65`、ASCII 字符 `A`，也可以是更大结构的一部分。含义来自格式和程序上下文。

> [!question]- 遇到一个问题，怎样判断它属于应用、Runtime、OS、network 还是 hardware？
> 沿着主线逐层定位：每一层都给上一层提供接口、隐藏实现。先确认应用逻辑和接口约定，再看 runtime / 编译后的行为，然后是 OS 提供的 process、virtual memory、system call 和权限，再看网络协议（IP、transport、DNS、HTTP、TLS），最后是 CPU、内存等硬件。出现性能、正确性或安全问题时，就沿层级往下查。

> [!question]- 为什么程序性能同时受算法、CPU 和 memory access 影响？
> 算法决定步骤随输入增长的趋势（Big-O）。CPU 决定每一步的代价：`CPU time = instruction count × CPI × cycle time`，流水线、乱序执行和多核也会影响。memory access 决定数据能否命中 cache：访问模式好、局部性高，就少等 DRAM。Big-O 相同的两个程序，常数、cache 和实现仍可能让实际性能差很多。

> [!question]- 进程、内存和权限是怎样形成隔离的？
> 应用在 user mode 运行，特权操作只能通过 system call 请求内核完成。每个进程有独立的虚拟地址空间，页表把虚拟页映射到物理页，并记录读、写、执行权限。least privilege 要求用户、程序和服务只获得完成任务所需的最小权限。

> [!question]- 浏览器访问一个 HTTPS 服务，完整链路是怎样的？
> 解析 URL → DNS 解析（本地缓存、recursive resolver、authoritative nameserver）→ 建立 transport connection（TCP 或基于 UDP 的 QUIC）→ TLS 验证证书链、域名和有效期，并协商密钥 → 发送 HTTP 请求、接收响应 → 浏览器解析 HTML、计算 CSS、执行 JavaScript，再 layout、paint、composite。其间，IP packet 由 router 逐跳转发。

> [!question]- AI 模型能力和完整 AI 系统能力有什么区别？
> 模型能力指模型本身在任务上的效果。完整系统还需要 retrieval、tools、权限、日志、evaluation 和人工确认，并且受数据质量、延迟、内存/显存、成本和失败恢复的约束。模型效果好不等于系统能用。

> [!question]- 遇到一项新技术时，怎样判断它改变的是哪一层？
> 把它放到“晶体管 → 逻辑门 → ALU/寄存器/内存 → CPU → ISA → compiler/runtime → OS → file/network/GUI → 应用与 AI 系统”这条主线上，看它替换或改进的是哪一层的接口或实现。例如 QUIC 改变的是 transport 层，GPU/NPU 改变的是硬件计算层。再用 Ep.40 的问题判断它是已部署能力、研究原型还是推测。
