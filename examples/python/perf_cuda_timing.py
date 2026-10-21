"""GPU 计时的正确写法。没有 torch 或没有 CUDA 时只打印提示，不产生任何数字。"""
import time

try:
    import torch
except ImportError:
    torch = None


def time_matmul_wrong(a, b):
    t0 = time.perf_counter()
    a @ b  # CUDA kernel 是异步提交的：这一行返回时 GPU 可能还没开始算
    return time.perf_counter() - t0  # 测到的只是"把 kernel 放进队列"的时间


def time_matmul_right(a, b, warmup=3, iters=10):
    for _ in range(warmup):
        a @ b  # 第一次调用会触发 cuBLAS 初始化、选算法、分配显存缓存，不能算进来
    torch.cuda.synchronize()  # 确保预热的 kernel 全部结束，再开始计时
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()  # 等队列里所有 kernel 真正执行完，计时才覆盖 GPU 工作
    return (time.perf_counter() - t0) / iters


def time_matmul_events(a, b, iters=10):
    # CUDA event 在 GPU 时间线上打点，测的是 GPU 端耗时，不受 CPU 侧调度抖动影响
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        a @ b
    end.record()
    torch.cuda.synchronize()  # elapsed_time 要求两个 event 都已经完成
    return start.elapsed_time(end) / iters / 1e3  # elapsed_time 单位是毫秒


if __name__ == "__main__":
    if torch is None or not torch.cuda.is_available():
        print("当前环境没有 torch 或 CUDA，跳过 GPU 计时（此脚本只演示写法）")
    else:
        a = torch.randn(4096, 4096, device="cuda")
        b = torch.randn(4096, 4096, device="cuda")
        print(f"错误写法 {time_matmul_wrong(a, b) * 1e3:.3f} ms")
        print(f"synchronize {time_matmul_right(a, b) * 1e3:.3f} ms")
        print(f"cuda.Event  {time_matmul_events(a, b) * 1e3:.3f} ms")
