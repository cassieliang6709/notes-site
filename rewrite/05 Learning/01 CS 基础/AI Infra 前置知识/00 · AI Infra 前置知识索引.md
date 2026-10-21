---
title: AI Infra 前置知识 · 索引
description: 读懂 PyTorch / vLLM 源码、排查环境问题所需的工程基础，按顺序读
tags:
  - AI-Infra
  - Python
  - C++
  - Linux
updated: 2026-10-22
---

# AI Infra 前置知识

> **前置知识**：会写 Python 脚本，入门见 [[05 Learning/01 CS 基础/Python 基础/00 索引|Python 基础]]。系统原理见 [[05 Learning/01 CS 基础/课程笔记/CSAPP_完整课程笔记|CSAPP]]，GPU 硬件见 [[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构与内存层级]]。

> [!abstract] 要点
> - LLM 系统代码通常分三层：**Python** 写调度和接口，**C++** 写性能关键部分和扩展，**CUDA** 写 GPU 算子；读源码三层都会遇到
> - 「环境装不上」「import 报 undefined symbol」「训练脚本断线就死」「CUDA out of memory」这类问题，大多出在这一组覆盖的知识上

## 阅读顺序

**Python 进阶**

1. [[05 Learning/01 CS 基础/AI Infra 前置知识/01 · Python 名字、对象与引用|名字、对象与引用]]：`is` / `==`、hash 与 dict key、可变性、拷贝、tensor 别名与 in-place
2. [[05 Learning/01 CS 基础/AI Infra 前置知识/02 · Python 迭代器与生成器|迭代器与生成器]]：惰性求值、`send` 与生成器状态、`itertools`、关闭与 `finally`
3. [[05 Learning/01 CS 基础/AI Infra 前置知识/03 · Python 装饰器与上下文管理器|装饰器与上下文管理器]]：叠加顺序、类装饰器、`ExitStack`、`@torch.no_grad()` 的实现
4. [[05 Learning/01 CS 基础/AI Infra 前置知识/04 · Python 并发：GIL、线程、进程与 asyncio|并发：GIL、线程、进程与 asyncio]]：`concurrent.futures`、锁与队列、fork / spawn、asyncio 任务与取消
5. [[05 Learning/01 CS 基础/AI Infra 前置知识/05 · Python 性能分析：先测量再优化|性能分析：先测量再优化]]：cProfile、py-spy、line_profiler、tracemalloc

**C++ 与编译**

6. [[05 Learning/01 CS 基础/AI Infra 前置知识/06 · C++ 指针、连续内存与 RAII|指针、连续内存与 RAII]]：栈与堆、`std::vector` 布局与扩容、`std::span`
7. [[05 Learning/01 CS 基础/AI Infra 前置知识/07 · C++ 智能指针与移动语义|智能指针与移动语义]]：所有权、移动、模板基础与 dtype dispatch
8. [[05 Learning/01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|编译、链接与动态库]]：看懂 `undefined symbol`、头文件与 ODR
9. [[05 Learning/01 CS 基础/AI Infra 前置知识/09 · 最小 CMake 项目|最小 CMake 项目]]：target 与依赖传递、`find_package`
10. [[05 Learning/01 CS 基础/AI Infra 前置知识/10 · pybind11：让 Python 调用 C++|pybind11：让 Python 调用 C++]]：绑定、零拷贝、释放 GIL、CMake 集成

**Linux 与环境**

11. [[05 Learning/01 CS 基础/AI Infra 前置知识/11 · Linux 进程、信号与资源查看|Linux 进程、信号与资源查看]]：信号、`/proc`、strace、cgroup 与容器资源限制
12. [[05 Learning/01 CS 基础/AI Infra 前置知识/12 · GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch|GPU 软件栈：driver、CUDA、cuDNN 与 PyTorch]]：版本兼容、compute capability 与 PTX、常见 CUDA / NCCL 报错

## 之后读什么

- 写 GPU 算子：[[05 Learning/03 AI & LLM/概念速记/GPU 硬件结构与内存层级 · SM、HBM、L1 与 Shared Memory|GPU 硬件结构]] → [[05 Learning/03 AI & LLM/CS336/CS336 L6 · Kernel 与 Triton|CS336 L6 · Kernel 与 Triton]]
- 理解推理框架：[[05 Learning/03 AI & LLM/CS336/CS336 L10 · 推理|CS336 L10 · 推理]] → [[05 Learning/03 AI & LLM/vLLM/AI Infra新手答疑-vLLM从入门到精通|vLLM 入门]]
