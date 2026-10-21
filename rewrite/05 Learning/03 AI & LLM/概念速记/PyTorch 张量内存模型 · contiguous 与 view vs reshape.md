---
title: PyTorch 张量内存模型 · contiguous 与 view vs reshape
description: stride、contiguous，以及 view 与 reshape 何时复制
type: 学习笔记
updated: 2026-10-22
source: B 站 @飞天闪客《你管这破玩意叫张量？》；PyTorch 官方文档 Tensor.view / reshape
tags:
  - 学习笔记
  - PyTorch
  - CS336
---

# PyTorch 张量内存模型 · contiguous 与 view vs reshape

> **前置知识**：Python 基础，以及 PyTorch tensor 的基本创建与索引（见 [[05 Learning/03 AI & LLM/PyTorch 入门/PyTorch 快速入门教程  我是土堆|PyTorch 入门]]）；精度、FLOPs、显存核算见 [[05 Learning/03 AI & LLM/CS336/CS336 L2 · PyTorch 与资源核算|CS336 L2]]。

> [!abstract] 要点
> - tensor = 一维 Storage + shape/stride/offset 元信息；`x[i][j]` 位置 = offset + i·stride[0] + j·stride[1]
> - transpose/permute/切片/expand 只改元信息，不复制，但常变成非连续
> - `.contiguous()`：已连续则返回自身，否则新分配内存按逻辑顺序复制
> - `view` 一定共享内存、非连续时常报错；`reshape` ≈ `contiguous().view()`，必要时复制
> - 默认用 reshape；例如 CS336 作业中 `get_batch` 返回的 targets 要用 `.reshape(-1)`

## 1. 元信息（5 个）
**一个 tensor = 一块一维内存（Storage）+ 一套“怎么读这块内存”的元信息。** 很多变形操作只改元信息、不搬数据，所以又快又省内存，但结果可能变成“非连续”的。

| 元信息 | 含义 | 查看方式 |
|---|---|---|
| **Storage** | 底层那一条一维内存 | `x.untyped_storage()`、`x.data_ptr()` |
| **Shape** | 每一维有多长 | `x.shape` |
| **Stride** | 某一维下标 +1 时，内存里要往后跳几格 | `x.stride()` |
| **offset** | 从 Storage 的第几个元素开始读 | `x.storage_offset()` |
| **contiguous** | 按行优先读元素时，是否刚好顺着内存读、不跳格 | `x.is_contiguous()` |

元素 `x[i][j]` 在内存里的位置 = `offset + i*stride[0] + j*stride[1]`

```python
x = torch.arange(6).reshape(2, 3)
# 内存: [0 1 2 3 4 5]
# x = [[0,1,2],
#      [3,4,5]]
x.stride()          # (3, 1)：换行跳 3 格，换列跳 1 格
x.is_contiguous()   # True
```

## 2. contiguous = True / False
- **True**：按行优先（最后一维变得最快）读元素的顺序，和元素在内存里的排列顺序一致。对应的 stride 形如 `(..., 列数, 1)`。
- **False**：读元素的顺序和内存顺序对不上，需要跳着读。
- 判定规则：从最后一维往前，每一维的 stride 都等于后面一维的 `stride × size`，且最后一维 stride 为 1。**长度为 1 的维不参与判定**，它的 stride 是多少都无所谓（例如 shape `(1, 3, 4)`、stride `(4, 4, 1)` 也算连续）
- 为什么要关心：很多 CUDA kernel、`view`、以及 `data_ptr()` 直接交给 C/CUDA 代码的场合都假设连续布局；非连续 tensor 要么报错，要么被框架在内部先复制一份

```python
t = x.t()           # 转置：不复制数据，只把 stride 对调
# t = [[0,3],
#      [1,4],
#      [2,5]]
t.stride()          # (1, 3)
t.is_contiguous()   # False，按行读 t 是 0,3,1,4,2,5，内存里却是 0 1 2 3 4 5
```

```quiz
单选：`x = torch.arange(6).reshape(2, 3)`，`t = x.t()`（stride 为 `(1, 3)`）。`t[2][1]` 读到的是内存里的第几个元素（值是多少）？
- [ ] 第 7 个，越界报错
- [x] 第 5 个，值为 5
- [ ] 第 3 个，值为 3
- [ ] 第 2 个，值为 2
> 正确：位置 = `offset + i*stride[0] + j*stride[1] = 0 + 2*1 + 1*3 = 5`，内存是 `[0 1 2 3 4 5]`，所以读到 5。也可以对照 t 的矩阵：第 2 行是 `[2, 5]`。
> 错项：7 是按 x 原来的 stride `(3, 1)` 算的 `2*3+1`，忽略了转置已经把 stride 对调；3 只算了 `j*stride[1]`，2 只算了 `i*stride[0]`，两个维度的偏移要相加。
```

## 3. `.contiguous()` 做了什么
- 如果已经是连续的 → **什么都不做**，直接返回原 tensor 本身（`x.contiguous() is x` 为 `True`）
- 如果不是连续的 → **新分配一块内存**，按当前的逻辑顺序把元素逐个复制过去，stride 也重新算成标准的行优先形式

```python
c = t.contiguous()
c.stride()                      # (2, 1)，变回标准的行优先 stride
c.data_ptr() == x.data_ptr()    # False，已经是一块新内存
c[0, 0] = 100
x[0, 0]                         # 还是 0：c 和 x 不再共享内存
```

所以 `.contiguous()` = **“按现在看到的样子，把数据在内存里重新排一遍”**。代价是一次内存拷贝。

```quiz
单选：`x = torch.arange(6).reshape(2, 3)` 本身是连续的。执行 `y = x.contiguous(); y[0, 0] = 100` 之后，`x[0, 0]` 是多少？
- [ ] 0，因为 `.contiguous()` 总会复制出一块新内存
- [x] 100，因为 x 已经连续时 `.contiguous()` 直接返回 x 本身
- [ ] 报错，连续的 tensor 不能再调用 `.contiguous()`
- [ ] 不确定，取决于 PyTorch 版本是否开启了写时复制
> 正确：已经连续时什么都不做，`y is x` 为 True，改 y 就是改 x。
> 错项：只有不连续时才会新分配内存复制，所以正文例子里改 `t.contiguous()` 的结果才不影响 x；对连续 tensor 调用不会报错；PyTorch 也没有这种写时复制机制。
```

## 4. view vs reshape
|                 | `view`                   | `reshape`                            |
| --------------- | ------------------------ | ------------------------------------ |
| 做法              | **只改** shape/stride，不碰数据 | 只改 stride 能做到就和 view 一样；做不到就**复制一份** |
| 非连续 tensor      | 经常报错                     | 一定能成功                                |
| 和原 tensor 共享内存吗 | 一定共享                     | 不一定                                  |

```python
t.view(-1)      # RuntimeError: view size is not compatible ...
t.reshape(-1)   # tensor([0, 3, 1, 4, 2, 5])，内部做了复制
x.view(-1)      # 成功，和 x 共享内存
```

`t.view(-1)` 为什么不行：要把 t 展平成 `0,3,1,4,2,5`，内存里的跳步是 +3、−2、+3、−2……，没法用**一个**固定的 stride 表示，只改元信息做不到。

### view 什么时候能成功
官方文档的条件：新形状的每一维，要么是原来某一维的拆分，要么合并的是原来相邻的几维 $d, d{+}1, \dots, d{+}k$，并且它们满足 $\text{stride}[i]=\text{stride}[i{+}1]\times\text{size}[i{+}1]$（这几维之间是“连着的”）。

所以**非连续 tensor 也可能 view 成功**，只要不合并“断开”的维：
```python
x = torch.arange(24).reshape(2, 3, 4)
t = x.transpose(0, 1)    # shape (3, 2, 4), stride (4, 12, 1), 不连续
t.view(3, 8)             # RuntimeError：要合并第 1、2 维，需 12 == 1*4，不成立
t.view(3, 2, 2, 2)       # 成功：只拆最后一维，stride (4, 12, 2, 1)，与 x 共享 storage
t.reshape(3, 8)          # 成功，但复制了：stride (8, 1)，不再与 x 共享 storage
```

**近似等式**：`x.reshape(s)` ≈ `x.contiguous().view(s)`（不过 reshape 能不复制时就不复制）

### 什么时候用哪个
- **默认用 `reshape`**：最省心，不会报错
- **用 `view`**：明确需要和原 tensor 共享内存；或者想让它在“不小心发生复制”时直接报错
- 实例：CS336 作业里 `get_batch` 返回的是切片出来的非连续 tensor，所以 targets 要用 `.reshape(-1)`，用 `.view(-1)` 会报错
- 多头注意力里最常见的坑：`out.transpose(1, 2)` 之后 `(B, S, H, dh)` 已不连续，接 `.view(B, S, H*dh)` 会报错，要写 `.reshape(...)` 或 `.contiguous().view(...)`
- 不要依赖 `reshape` 一定复制或一定不复制：官方文档明确说这是实现细节。需要独立副本就显式 `.clone()`，需要共享就用 `view`

```quiz
多选：关于 `view` 和 `reshape`，下面哪些说法正确？
- [x] `view` 只改 shape/stride，结果一定和原 tensor 共享内存
- [ ] `view` 会复制数据，`reshape` 不复制
- [x] `reshape` 在只改 stride 就能做到时不复制，做不到时才复制一份
- [ ] 对 `x.t()` 调用 `view(-1)` 报错，是因为转置后的数据在内存里已经被打乱
- [x] 想在"不小心发生复制"时直接报错，可以故意用 `view`
> 正确：view 从不复制，所以一定共享内存；reshape 约等于 `contiguous().view()`，但能不复制就不复制；view 的报错行为可以当作"没有发生复制"的检查。
> 错项：复制的是 reshape（必要时），不是 view；转置根本没碰内存数据，`view(-1)` 报错是因为展平后的跳步 +3、-2、+3、-2 无法用一个固定 stride 表示。
```

## 5. 常用操作对元信息的影响
| 操作                      | 改了什么                               | 复制数据？   | 结果连续？               |
| ----------------------- | ---------------------------------- | ------- | ------------------- |
| `view`                  | shape、stride                       | 否       | 只能用在“可兼容”的 tensor 上 |
| `reshape`               | shape、stride                       | 必要时才复制  | 视情况而定               |
| `transpose` / `.t()`    | 交换两维的 shape 和 stride               | 否       | 通常 ❌                |
| `permute`               | 重新排列所有维的 shape 和 stride            | 否       | 通常 ❌                |
| `contiguous`            | 重排内存，得到标准 stride                   | 不连续时才复制 | ✅                   |
| `x[start:end:step]` 切片  | offset、shape、stride（stride × step） | 否       | 常常 ❌                |
| `squeeze` / `unsqueeze` | 删掉或插入长度为 1 的维                      | 否       | 和原来一样               |
| `expand`                | 把被广播的维的 stride 设成 **0**            | 否       | ❌（同一个元素被重复读）        |
| `cat` / `stack`         | 生成新 tensor                         | **是**   | ✅                   |

例子：
```python
x = torch.arange(12).reshape(3, 4)
s = x[1:, ::2]          # shape (2,2), stride (4,2), offset 4, 不连续
e = torch.arange(3).unsqueeze(0).expand(4, 3)   # stride (0,1)，第 0 维 stride 为 0
p = torch.zeros(2,3,4).permute(2,0,1)           # stride (1,12,4)
torch.stack([a]*4)   # a 是 (2,3) → (4,2,3)，新增一维
torch.cat([a]*4)     # a 是 (2,3) → (8,3)，沿已有的维拼接
```

```quiz
单选：`x = torch.arange(12).reshape(3, 4)`，`s = x[1:, ::2]` 的 stride 是 `(4, 2)`、offset 是 4。`s[1][1]` 的值是多少？
- [ ] 5
- [ ] 6
- [x] 10
- [ ] 9
> 正确：位置 = `4 + 1*4 + 1*2 = 10`，x 的内存就是 0 到 11，所以值为 10。对照逻辑结果，s 是 `[[4, 6], [8, 10]]`。
> 错项：5 是直接当成了 `x[1][1]`，没考虑切片改了读法；6 是忘了 offset 4（只算 `1*4 + 1*2`）；9 是把列 stride 当成 1，忘了 `::2` 让 stride 乘以步长。
```

## 6. 从标量到张量、一般的 offset 公式

| 阶数 / 维数 | 常用名称 | 数据结构视角 |
|---|---|---|
| 0 维 | 标量 scalar | 一个数 |
| 1 维 | 向量 vector | 一维数组 |
| 2 维 | 矩阵 matrix | 二维数组 |
| n 维 | 张量 tensor | n 维数组 |

- 这里的「维」是数组有几个索引轴，不必对应物理世界的长、宽、高。
- 高维张量不必强行画成立体；用「分组套娃」或「文件夹套娃」理解更稳定。例如视频里的 `(2, 3, 2)` 就是：先分 2 组，每组再分 3 组，每个最小组有 2 个元素。
- 这是学 PyTorch 时最实用的工程模型；严格数学中的 tensor 定义更广，不要把两套语境完全混为一谈。

一般地，对索引 `(i₀, i₁, …, iₙ)`：

```text
内存偏移 = storage_offset + i₀×stride₀ + i₁×stride₁ + … + iₙ×strideₙ
```

连续的 `(2, 3, 4)` 张量通常有 stride `(12, 4, 1)`。

**切片的例子**

```python
z = torch.arange(12)[3:10:2]
z                  # tensor([3, 5, 7, 9])
z.shape            # torch.Size([4])
z.stride()         # (2,)
z.storage_offset() # 3
z.is_contiguous()  # False
```

storage 依然是原来的 `0..11`；`offset=3` 说明从 3 开始，`stride=2` 说明每次跳过 2 个元素取值。

**坑：判断两个 tensor 是否共享内存，不要比 `data_ptr()`。** `data_ptr()` 是已经加上 offset 的地址，切片和原 tensor 共享 storage，`data_ptr()` 却不同：
```python
a = torch.arange(12).reshape(3, 4)
s = a[1:]                    # 连续，offset 4
s.data_ptr() == a.data_ptr()                                  # False
s.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()  # True：同一块 storage
```

```quiz
单选：`x = torch.arange(24).reshape(2, 3, 4)`，`t = x.transpose(0, 1)`（shape `(3, 2, 4)`，stride `(4, 12, 1)`）。下面哪个调用能成功且不复制数据？
- [ ] `t.view(3, 8)`
- [x] `t.view(3, 2, 2, 2)`
- [ ] `t.view(-1)`
- [ ] `t.view(6, 4)`
> 正确：只把最后一维 4 拆成 2×2，新 stride 是 `(4, 12, 2, 1)`，不需要合并任何维，非连续 tensor 也能 view。
> 错项：`view(3, 8)` 要合并 stride 为 12 和 1 的两维，要求 `12 == 1 * 4`，不成立；`view(6, 4)` 要合并 stride 4 和 12 的两维，要求 `4 == 12 * 2`，也不成立；`view(-1)` 要把三维全合并，同样不行。
```

### 读 PyTorch 代码时的判断顺序

1. 先看 `shape`：逻辑上有几个维度，每维多大？
2. 再看 `stride` 和 `storage_offset`：逻辑索引如何映射到底层 storage？
3. 问「这个操作只改元数据，还是真的复制了数据？」
4. 遇到 `view` 报错时，检查是否由 `transpose` / `permute` / 带步长切片造成了非连续布局；再决定用 `reshape` 还是 `contiguous().view(...)`。

参考：飞天闪客《[你管这破玩意叫张量？](https://www.bilibili.com/video/BV1SB2gBFEyu/)》（9:42）
