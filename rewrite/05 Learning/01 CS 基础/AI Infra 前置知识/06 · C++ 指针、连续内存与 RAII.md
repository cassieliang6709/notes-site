---
title: C++ 指针、连续内存与 RAII
description: 指针与引用、连续内存、栈与堆、RAII、vector、span 与 UB
updated: 2026-10-22
tags:
  - C++
  - AI-Infra
  - 内存
---

# C++ 指针、连续内存与 RAII

> **前置知识**：会写简单的 C / C++ 函数和循环；了解 tensor 的 shape 和 stride 更好（见 [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]）。虚拟内存与 `malloc` 的实现见 [[05 Learning/01 CS 基础/课程笔记/CSAPP_完整课程笔记|CSAPP]] 第 9 章。

> [!abstract] 要点
> - 指针是"存着地址的变量"，引用是"已有对象的别名"；指针 `+1` 前进一个元素的字节数，多维数组是一条连续数据，靠 stride 换算下标
> - 栈对象随作用域结束自动析构；堆对象（`new`）活到被 `delete` 为止。RAII 把资源的释放写进析构函数，资源生命周期 = 对象生命周期
> - 越界、悬垂指针是**未定义行为**，可能不崩而是安静地算错；`-fsanitize=address` 让它当场报错
> - `std::vector` 是 24 字节的三根指针 + 堆上一段连续元素；扩容会搬家，旧指针 / 引用 / 迭代器全部失效，已知大小就先 `reserve`
> - `std::span` 是不拥有数据的"指针 + 长度"，适合做函数参数；它不延长数据寿命，数据被释放或搬家后就悬空

例子在 `examples/cpp/06-*/`，每个目录一个 `run.sh`。输出是 macOS（Apple Silicon，Apple clang 21 + libc++，`clang++ -std=c++20`）上的实际结果，地址每次运行都会变。

## 1. 值、地址、指针、引用

内存是一排编了号的字节，号码就是**地址**。`&a` 取出变量 `a` 的起始地址。

- **指针**（pointer）：存着另一个对象地址的变量。`*p` 表示顺着地址去访问，叫解引用（dereference）。
- **引用**（reference）：`int& r = a;` 让 `r` 成为 `a` 的别名，定义时必须绑定，之后不能改绑。

```cpp
void add_one_by_value(int x) { x += 1; }      // 改的是副本
void add_one_by_pointer(int* p) { *p += 1; }
void add_one_by_ref(int& r) { r += 1; }

int a = 41;  int* p = &a;  int& r = a;
// ... 依次调用三个函数，然后：
int b = 100;
p = &b;   // 指针可以改指向
r = b;    // 引用不能改绑：这句是把 b 的值赋给 a
```

```text
a = 41, sizeof(a) = 4
&a = 0x16f3ea80c, p = 0x16f3ea80c
*p = 41, sizeof(p) = 8
&r == &a ? yes
after by_value:   a = 41
after by_pointer: a = 42
after by_ref:     a = 43
a = 100, *p = 100
```

参数默认**按值传递**，想改调用方的变量就传指针或引用。64 位机器上指针固定 8 字节。指针可以是 `nullptr`，引用不行，所以"可能没有"的参数用指针，"一定有"的用引用。

```quiz
单选：执行 `int a = 1; int b = 2; int& r = a; r = b; b = 3;` 之后，`a` 是多少？
- [ ] 1
- [x] 2
- [ ] 3
> `r` 是 `a` 的别名，`r = b` 把 `b` 当时的值 2 写进 `a`。
> 引用不能改绑，之后改 `b` 不影响 `a`；选 3 是把引用当成了可以重新指向的指针。
```

## 2. 数组、指针算术与连续内存

数组元素在内存里**紧挨着**。数组名在表达式里退化（decay）成首元素指针，`p[i]` 等价于 `*(p + i)`。**指针 `+1` 前进 `sizeof(元素)` 个字节**。

```cpp
float arr[6] = {0, 1, 2, 3, 4, 5};
float* p = arr;
// 把 6 个连续 float 当成 2x3 行优先矩阵：(i, j) -> p[i*stride0 + j*stride1]
const int stride0 = 3, stride1 = 1;
```

```text
sizeof(float) = 4
(char*)(p+1) - (char*)p = 4 bytes
p[3] = 3, *(p+3) = 3
as 2x3 (stride 3,1):
   0   1   2
   3   4   5
transposed 3x2 (stride 1,3):
   0   3
   1   4
   2   5
```

"二维"只是下标到地址的换算公式，转置只交换两个 stride、数据不动。这就是 PyTorch tensor 的内存模型（`06-array-stride/torch_check.py`，PyTorch 2.14）：

```python
x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
t = x.t()
print(x.stride(), t.stride(), x.element_size())         # (3, 1) (1, 3) 4
print(x.data_ptr() == t.data_ptr(), t.is_contiguous())  # True False
print(x[1].data_ptr() - x.data_ptr())                   # 12
```

`data_ptr()` 就是首元素地址；`x[1]` 比它多 `stride[0] × 4 = 12` 字节。C++ 扩展或 CUDA kernel 拿到的往往只有 `data_ptr<float>()` 这个裸指针，下标要自己按 stride 算；若假设了行优先却收到转置过的 tensor，不会报错，只会读错位，所以很多扩展在入口先调 `.contiguous()`。

```quiz
多选：一个 kernel 假设输入是行优先连续的 `(M, N)` 矩阵，按 `ptr[i*N + j]` 读取。传入 `x.t()`（x 是连续的 `(N, M)`）会怎样？
- [x] 不会报错，但读到的元素是错位的
- [x] 调用前先 `.contiguous()` 可以修正
- [ ] PyTorch 会自动把转置结果排成连续内存再传给 kernel
- [ ] `x.t().data_ptr()` 指向一块新分配的内存
> `x.t()` 和 `x` 共享内存、`data_ptr()` 相同，只是 stride 变成 `(1, M)`；kernel 按 `i*N + j` 读到的仍是原来的排列，元素错位但不越界，所以没有报错。
> 转置不复制数据，只有显式 `.contiguous()` 才会按逻辑顺序复制出一块新的连续内存。
```

## 3. 栈与堆：对象活多久

- **栈**（stack）：局部变量所在，离开作用域（`}`）时**自动**析构，顺序与创建相反。
- **堆**（heap）：`new` / `malloc` 申请，活到 `delete` / `free` 为止，与作用域无关。

为什么栈快：每个线程有一段预留好的栈内存，进入函数时把栈指针（arm64 的 `sp` 寄存器）减去这个函数所有局部变量的总大小，返回时加回来，分配和释放各是一条指令，大小在编译期就定了。代价是空间小、大小固定：macOS 主线程的栈约 8 MB。`06-stack-limit/` 分别在堆上和栈上开 40 MB 的 float 数组：

```cpp
void on_heap()  { std::vector<float> buf(10'000'000); buf[9'999'999] = 2; /* 打印 ok */ }
void on_stack() { volatile float buf[10'000'000];     buf[9'999'999] = 2; /* 打印 ok */ }
```

```text
ulimit -s = 8176 KB
heap 40 MB ok
./run.sh: line 5: 91530 Segmentation fault: 11  ./build/main
exit=139
```

栈版本超出了栈的范围，访问到栈外不可访问的页，进程收到 `SIGSEGV`（退出码 139 = 128 + 11），没有任何 C++ 层面的报错。

堆由分配器（`malloc` 的实现）管理：要在空闲块里找一块够大的、记录它的大小，`free` 时再归还，有时还要向操作系统要新页，比栈慢得多，但大小可以运行时才决定、寿命也不受函数调用限制。大数组、大小运行时才知道的数据、要比创建它的函数活得更久的对象，都放堆上。

**析构函数**（destructor，`~类名()`）在对象生命结束时自动调用。用一个打印构造和析构的类观察：

```cpp
Tracer a("a (stack)");
{
    Tracer b("b (stack)");
    Tracer* h = new Tracer("h (heap)");
    delete h;  // 去掉这一行，h 的析构永远不会运行 -> 内存泄漏
}
```

```text
enter main
  construct a (stack)
enter inner scope
  construct b (stack)
  construct h (heap)
leave inner scope
  destruct  h (heap)
  destruct  b (stack)
leave main
  destruct  a (stack)
```

`h` 这个**指针变量**在栈上，离开作用域时只销毁这 8 字节地址；它指向的堆对象若没人 `delete`，就一直留着，这就是**内存泄漏**（memory leak）。析构顺序与构造相反（先 `b` 后 `a`），因为后构造的对象可能依赖先构造的对象，反序销毁保证被依赖者最后才没。

```quiz
单选：函数里写 `std::vector<float> v(1'000'000);`，这 4 MB 数据在哪里？
- [ ] 全部在栈上，所以函数可能栈溢出
- [x] `v` 这个对象在栈上，100 万个 float 在堆上
- [ ] 全部在堆上，`v` 本身也是 `new` 出来的
> `v` 是局部变量，它本身（几根指针）在栈上；构造函数用分配器在堆上申请元素存储，析构时释放。
> 这正是大数组该用 `vector` 而不是 `float buf[1000000]` 的原因：后者整块放在栈上，容易超过约 8 MB 的栈上限。
```

## 4. RAII：把资源绑在对象生命周期上

手动 `malloc` / `free` 要求每条离开路径（返回、提前 `return`、异常）都记得释放。**RAII**（Resource Acquisition Is Initialization）的做法：写一个类，**构造时获取资源，析构时释放**。栈对象离开作用域时析构函数一定会运行，资源也就一定会释放。资源不限于内存，文件、锁、CUDA stream 都适用。

```cpp
class Buffer {
public:
    explicit Buffer(size_t n) : n_(n), data_(static_cast<float*>(std::malloc(n * sizeof(float)))) {
        if (!data_) throw std::bad_alloc();
    }
    ~Buffer() { std::free(data_); }
    // 两个 Buffer 共享同一块 data_ 会导致 double free，所以先禁止拷贝
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    // ...
};

void work(bool fail) {
    Buffer buf(4);
    if (fail) throw std::runtime_error("something went wrong");
}
```

```text
normal path:
  Buffer(4) malloc
  work done, buf[3] = 3
  ~Buffer(4) free
exception path:
  Buffer(4) malloc
  ~Buffer(4) free
  caught: something went wrong
```

异常路径上 `work` 里没写 `free`，析构函数仍在异常到达 `catch` **之前**运行了，这叫栈展开（stack unwinding）。

为什么禁止拷贝？默认拷贝只复制 `data_` 这个地址，两个对象析构时会对同一块内存 `free` 两次（double free）。"拷贝意味着什么"是所有权问题，下一篇 [[05 Learning/01 CS 基础/AI Infra 前置知识/07 · C++ 智能指针与移动语义|智能指针与移动语义]] 专门讲。

实际很少自己造 `Buffer`：`std::vector`（第 6 节）、`std::unique_ptr`、`std::lock_guard`、PyTorch 的 `at::Tensor` 都是现成的 RAII 类型。

```quiz
单选：函数里写了 `float* p = new float[1024];`，随后抛出异常并被外层 `catch`，这块内存会怎样？
- [ ] 栈展开时自动释放
- [x] 泄漏，因为 `p` 是裸指针，没有析构函数负责释放
- [ ] 程序立刻崩溃
- [ ] 外层 `catch` 结束时自动释放
> 栈展开只析构栈上的**对象**；销毁指针 `p` 只是丢掉了地址，没有代码去 `delete[]` 那块堆内存。
> 换成 `std::vector<float> p(1024);` 就由 vector 的析构函数释放。异常被捕获后程序照常运行，不会崩溃。
```

## 5. 未定义行为：为什么危险，怎么抓

C++ 标准不规定某些错误操作的结果，称为**未定义行为**（undefined behavior，UB）：可能崩、可能正常、也可能算错。最常见的是**越界访问**（`a[i]` 不查边界）和**悬垂指针**（dangling pointer，对象已释放，指针里的地址还在）。

```cpp
// oob.cpp：off-by-one，<= 多读了一个元素
int* a = new int[4]{10, 20, 30, 40};
int sum = 0;
for (int i = 0; i <= 4; ++i) sum += a[i];

// dangling.cpp
int* p = new int(42);
delete p;
std::printf("*p = %d\n", *p);
```

不开检查直接跑：

```text
$ clang++ -std=c++20 -g oob.cpp -o oob && ./oob
sum = 103
$ clang++ -std=c++20 -O2 oob.cpp -o oob_o2 && ./oob_o2
sum = 53562888
$ clang++ -std=c++20 -g dangling.cpp -o dangling && ./dangling
*p = 4
```

正确答案是 100，程序却安静地给出 103（另一次运行是 104），`-O2` 下变成 53562888；悬垂指针读出 4 而不是 42。"不崩但错"正是 UB 最危险的地方。

**AddressSanitizer**（ASan）是编译器自带的内存错误检测器。工作方式：

1. 编译时在每次内存读写前插入一段检查代码（插桩）。
2. 运行时维护一张**影子内存**（shadow memory）：每 8 字节应用内存对应 1 个影子字节，记录这 8 字节能不能访问（`00` 可访问，`fa` 堆红区，`fd` 已释放）。
3. `malloc` 被替换：每块内存两侧多分配一圈不可访问的**红区**（redzone）；`free` 后的内存先标成 `fd` 放进隔离区，不马上复用，这样悬垂访问也能被发现。
4. 检查代码查影子字节，不可访问就打印报告并终止。

加 `-fsanitize=address`（配 `-g` 拿行号）：

```text
$ clang++ -std=c++20 -g -fsanitize=address oob.cpp -o oob_asan && ./oob_asan
==62992==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x6020000000e0 ...
READ of size 4 at 0x6020000000e0 thread T0
    #0 0x000102528a40 in main oob.cpp:7

0x6020000000e0 is located 0 bytes after 16-byte region [0x6020000000d0,0x6020000000e0)
allocated by thread T0 here:
    ...
    #1 0x000102528864 in main oob.cpp:4

SUMMARY: AddressSanitizer: heap-buffer-overflow oob.cpp:7 in main
```

读法：在 `oob.cpp:7` 越界读了 4 字节；位置紧贴一块 16 字节（4 个 `int`）区域的末尾，即 `a[4]`；这块内存是第 4 行 `new int[4]` 分配的。

悬垂指针的例子报 `heap-use-after-free`，并给出释放位置（`dangling.cpp:5`）和分配位置（`dangling.cpp:4`）。两者都以 `Abort trap: 6`（退出码 134）终止。插桩和影子内存让程序变慢、占用更多内存（官方文档给的典型减速约 2 倍），所以只在 Debug 和测试构建里开。ASan 只能抓到**实际执行到**的错误，测试没覆盖的路径照样漏掉。

```quiz
多选：关于未定义行为和 ASan，哪些说法正确？
- [x] 越界读在不开 ASan 时可能不崩溃，只返回一个错误的值
- [x] 同一段有 UB 的代码，`-O0` 和 `-O2` 的结果可能不同
- [ ] 程序跑了很多次都输出正确，说明没有 UB
- [ ] ASan 只做静态分析，不需要运行程序
> 本篇例子里越界读得到 103 和 53562888，没有任何报错；优化等级改变了编译器生成的代码，结果也跟着变。
> "跑得对"证明不了没有 UB。ASan 在编译时插桩、在**运行时**检查，只有真正执行到出错的那行才会报告。
```

## 6. `std::vector`：堆上的连续数组

**是什么**：`std::vector<T>` 是可变长的数组，元素在堆上**连续**存放，对象本身负责申请和释放（RAII）。

**为什么**：C 数组长度在编译期固定、放在栈上会受栈大小限制；手写 `malloc` 要自己管释放和扩容。vector 把这些包起来，同时保留"连续内存 + `data()` 裸指针"，所以能直接交给 C 接口、BLAS 或 GPU 拷贝函数。

**怎么工作**：vector 对象里只有三根指针（libc++ 的成员名是 `__begin_`、`__end_`、`__cap_`）：

```text
 vector 对象（栈上，24 字节）           堆上的元素缓冲区
 ┌──────────┐
 │ begin ───┼──────────────────────►  [ v0 | v1 | v2 |    |    ...    ]
 │ end   ───┼───────────────────────────────────────┘    ↑
 │ cap   ───┼──────────────────────────────────────────────────────────┘
 └──────────┘         size() = end - begin       capacity() = cap - begin
```

`size()` 是已有元素数，`capacity()` 是不重新分配最多能放多少。`06-vector-growth/main.cpp` 把这三根指针直接读出来看（读内部布局只是为了观察，正式代码不要这样做）：

```cpp
std::vector<float> v;
std::printf("sizeof(std::vector<float>) = %zu\n", sizeof(v));
v = {1, 2, 3};
std::printf("&v       = %p (stack)\n", static_cast<void*>(&v));
std::printf("v.data() = %p (heap)\n", static_cast<void*>(v.data()));
v.reserve(8);
float* raw[3];
std::memcpy(raw, &v, sizeof(raw));   // libc++ 布局：begin / end / end_of_capacity
```

```text
sizeof(std::vector<float>) = 24
sizeof after 3 elements   = 24
&v       = 0x16b7ae810 (stack)
v.data() = 0x104d25b40 (heap)
raw[0] == data()            ? yes
raw[1] - raw[0] = 3 (size = 3)
raw[2] - raw[0] = 8 (capacity = 8)
&v[1] - &v[0] = 4 bytes
```

`sizeof` 永远是 24（3 × 8 字节指针），和元素个数无关，元素不在对象里。相邻元素差 4 字节，和第 2 节的 C 数组一样连续。

### 扩容：为什么是倍增，代价是什么

`push_back` 时如果 `size() == capacity()`，vector 要**重新分配**（reallocate）：

1. 申请一块更大的新缓冲区；
2. 把旧元素移动（或拷贝）过去，`noexcept` 的影响见 [[05 Learning/01 CS 基础/AI Infra 前置知识/07 · C++ 智能指针与移动语义|智能指针与移动语义]]；
3. 析构旧元素、释放旧缓冲区；
4. 三根指针改指新缓冲区。

新容量按**倍数**增长而不是每次 +1：每次 +1 的话插入 n 个元素要搬 `1 + 2 + … + n ≈ n²/2` 次；按 2 倍增长，搬动总数是 `1 + 2 + 4 + … < 2n`，均摊下来每次 `push_back` 是 O(1)。标准只要求均摊 O(1)，具体倍数由实现决定。libc++ 的实际序列：

```text
push_back growth:
  size= 0 cap= 0
  size= 1 cap= 1  data moved: (first alloc)
  size= 2 cap= 2  data moved: yes
  size= 3 cap= 4  data moved: yes
  size= 5 cap= 8  data moved: yes
  size= 9 cap=16  data moved: yes
  size=17 cap=32  data moved: yes
  size=33 cap=64  data moved: yes
```

每次容量翻倍，`data()` 都换了地址。GCC 的 libstdc++ 也是 2 倍，MSVC 是 1.5 倍，代码不要依赖具体数字。

### 坑：扩容后旧指针、引用、迭代器全部失效

扩容释放了旧缓冲区，之前拿到的 `&v[0]`、`v.data()`、`v.begin()`、`int& r = v[0]` 都指向已释放内存，用它们就是第 5 节的悬垂指针：

```text
before: size=4 cap=4, p == w.data() ? yes
after : size=5 cap=8, p == w.data() ? no
```

`stale.cpp` 拿着引用再 `push_back`，ASan 报告：

```cpp
std::vector<int> v = {1, 2, 3, 4};
int& first = v[0];   // 引用和指针一样，指向的是旧缓冲区
v.push_back(5);      // size == capacity，触发扩容，旧缓冲区被释放
std::printf("first = %d\n", first);
```

```text
==82711==ERROR: AddressSanitizer: heap-use-after-free on address 0x6020000000d0 ...
READ of size 4 at 0x6020000000d0 thread T0
    #0 0x000104560b14 in main stale.cpp:8
...
freed by thread T0 here:
    ...
    #6 0x000104565028 in int* std::__1::vector<int, std::__1::allocator<int>>::__emplace_back_slow_path<int>(int&&) vector.h:1134
    ...
    #9 0x000104560ab4 in main stale.cpp:7
...
SUMMARY: AddressSanitizer: heap-use-after-free stale.cpp:8 in main
```

释放发生在 `push_back` 内部的 `__emplace_back_slow_path`（扩容路径），也就是第 7 行。典型出错场景：一边遍历 vector 一边往里 `push_back`；把 `v.data()` 存进别的结构（或交给另一个线程）之后 vector 还在增长。

### `reserve`：提前分配

已知最终大小时，先 `reserve(n)`：一次分配到位，后面的 `push_back` 不再搬家，指针保持有效。

```text
reserve(1000) then 1000 push_back: cap=1000, data moved: no
after clear: size=0 cap=1000
after shrink_to_fit: size=0 cap=0
```

- `reserve(n)` 只改容量、不创建元素，`size()` 仍是 0，此时 `v[5] = 1` 是越界；要直接按下标写就用 `resize(n)` 或构造时 `std::vector<float> v(n)`。
- `clear()` 只把 `size` 置 0（析构元素），**不还内存**；`shrink_to_fit()` 请求把容量缩到 `size`，标准规定它只是请求，libc++ 这里确实释放了。

```quiz
单选：`std::vector<int> v = {1,2,3,4};`（capacity 为 4），`int* p = v.data(); v.push_back(5);` 之后 `*p` 会怎样？
- [ ] 仍然是 1，因为 vector 只是在末尾追加
- [x] 未定义行为：扩容后 `p` 指向已释放的旧缓冲区
- [ ] 编译错误：`data()` 返回的指针不能在 `push_back` 后使用
> 容量满时 `push_back` 会申请新缓冲区、搬走元素、释放旧缓冲区，`p` 还指着旧地址，就是悬垂指针。
> "末尾追加不影响前面的元素"只在 `size() < capacity()` 时成立；编译器不跟踪指针来源，不会报错，ASan 会在运行时报 `heap-use-after-free`。
```

```quiz
多选：关于 `std::vector`，哪些说法正确？
- [x] `sizeof(std::vector<float>)` 与元素个数无关
- [x] `reserve(n)` 之后、元素数不超过 n 时，`push_back` 不会让已有指针失效
- [ ] `reserve(100)` 之后可以直接写 `v[50] = 1.0f`
- [ ] `clear()` 会把堆内存还给系统
> 对象里只有三根指针，元素在堆上；`reserve` 保证容量够，不够才会重新分配。
> `reserve` 不改变 `size()`，`v[50]` 仍然越界；`clear()` 只析构元素、`size` 归零，容量不变，要释放内存用 `shrink_to_fit()` 或换一个空 vector。
```

## 7. `std::span`：不拥有数据的"指针 + 长度"

**是什么**：`std::span<T>`（C++20，`<span>`）是一段连续元素的**视图**（view）：内部只有一个指针和一个长度，不分配、不释放、不拷贝元素。

**为什么**：传统 C 风格接口写成 `float sum(const float* p, size_t n)`，指针和长度是两个独立参数，调用方传错长度（多 1、传成字节数）编译器发现不了；写成 `const std::vector<float>&` 又把调用方限制成必须用 vector。span 把两者绑成一个参数，vector、C 数组、`std::array` 都能隐式转换过来。

**怎么工作**：

```cpp
float sum(std::span<const float> xs) {        // 只读视图
    float s = 0;
    for (float x : xs) s += x;
    return s;
}
void scale(std::span<float> xs, float k) {   // 可写视图：改的是调用方的数据
    for (float& x : xs) x *= k;
}

std::vector<float> v = {1, 2, 3, 4, 5, 6};
float c_arr[3] = {10, 20, 30};
std::array<float, 2> a = {100, 200};
sum(v); sum(c_arr); sum(a);

std::span<float> s = v;
std::span<float> mid = s.subspan(2, 3);      // 从下标 2 开始取 3 个
scale(mid, 10);
```

```text
sum(vector) = 21
sum(C array) = 60
sum(std::array) = 300
sizeof(span<float>) = 16, sizeof(span<float, 4>) = 8
s.data() == v.data() ? yes, s.size() = 6
mid = [3 4 5], offset = 2 elements
after scale(mid, 10): v = [ 1 2 30 40 50 6 ]
```

- `span<float>` 是 16 字节（指针 + 长度），按值传递就够，不用传引用。
- `span<float, 4>` 是**固定长度**（extent 写进类型），长度不用存，只剩 8 字节的指针。
- `subspan` 只是算一个新的起点和长度，O(1)，类似 tensor 的 `narrow`；通过 `mid` 写入改的就是 `v` 本身。
- `span<const float>` 表示"只读"；`const std::span<float>` 只是不能改 span 指向哪，元素仍可写。

### 坑：span 不延长数据寿命

span 和裸指针一样不拥有数据，数据没了它就悬空。两种常见情况：

```cpp
// dangling.cpp：底层 vector 扩容
std::vector<int> v = {1, 2, 3, 4};
std::span<int> s = v;
v.push_back(5);
std::printf("s[0] = %d\n", s[0]);

// temp.cpp：绑定到临时 vector
std::span<const int> s = make();   // make() 返回 std::vector<int>
return s[0];
```

第一种 ASan 报 `heap-use-after-free dangling.cpp:10`。第二种 clang 在 `-Wall` 下就能提前警告：

```text
temp.cpp:8:30: warning: object backing the pointer will be destroyed at the end of the full-expression [-Wdangling-gsl]
    8 |     std::span<const int> s = make();
      |                              ^~~~~~
1 warning generated.
==85214==ERROR: AddressSanitizer: heap-use-after-free on address 0x6020000000d0 ...
SUMMARY: AddressSanitizer: heap-use-after-free temp.cpp:9 in main
```

临时 vector 在这一行末尾析构，`s` 立刻悬空。所以 span 适合做**函数参数**（调用期间数据一定活着），不适合存成类成员或从函数返回，除非能保证数据活得更久。另一个坑：`s[i]` 和 vector 的 `operator[]` 一样**不检查边界**。

PyTorch 的 C++ 代码里有同样思路的类型：`c10::ArrayRef<T>`（`IntArrayRef` 就是 `ArrayRef<int64_t>`）也是非拥有的指针 + 长度，`tensor.sizes()` 返回的就是它。

```quiz
单选：类成员写成 `std::span<const float> weights_;`，构造函数里 `weights_ = load_weights();`（返回 `std::vector<float>`），之后使用 `weights_` 会怎样？
- [ ] 正常，span 会接管这个 vector 的内存
- [ ] 正常，span 构造时把元素拷贝了一份
- [x] 未定义行为：临时 vector 在语句结束时析构，span 悬空
> span 只记指针和长度，不拥有数据，也不拷贝元素；右边的临时 vector 在完整表达式结束时就析构了。
> 需要保存数据就让成员是 `std::vector<float>`（拥有），span 只用来在函数调用期间借用。
```

## 自测题

> [!question]- 为什么修改调用方的变量需要传指针或引用？
> 参数默认按值传递，函数拿到的是副本。传指针时函数拿到地址，可以通过 `*p` 写回原对象；传引用时形参本身就是原对象的别名。

> [!question]- 连续的 `(2, 3)` float tensor，`x[1, 2]` 相对 `data_ptr()` 偏移多少字节？
> stride 是 `(3, 1)`，偏移 `1×3 + 2×1 = 5` 个元素，每个 4 字节，共 20 字节。

> [!question]- RAII 为什么在异常路径上也能释放资源？
> 异常传播时会栈展开，沿途已构造的栈对象都会被析构；释放逻辑写在析构函数里，所以任何离开路径都会释放。裸指针没有析构函数，不受这个机制保护。

> [!question]- `heap-buffer-overflow` 和 `heap-use-after-free` 分别对应什么错误？
> 前者是访问了堆内存块边界之外（如数组越界）；后者是访问了已经 `delete` / `free` 的堆内存（悬垂指针），报告会同时给出释放和分配的位置。

> [!question]- vector 为什么按倍数扩容，而不是每次多分配一个？
> 每次扩容都要把所有元素搬到新缓冲区。每次 +1 的话插入 n 个元素总共搬约 n²/2 次；按 2 倍增长总搬动次数小于 2n，均摊到每次 `push_back` 是 O(1)。代价是最多浪费约一半容量。

> [!question]- 函数参数用 `std::span<const float>` 比 `(const float* p, size_t n)` 好在哪？
> 指针和长度绑在同一个对象里，从 vector / 数组转换时长度自动正确，不会传错；能用 range-for 和 `subspan`；`const` 元素类型明确表达只读。开销一样（16 字节，按值传）。
