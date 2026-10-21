"""模拟一个训练循环：收到 SIGTERM 时先存 checkpoint 再退出。"""
import json
import os
import signal
import sys
import time

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt.json")
stop_requested = False


def on_sigterm(signum, frame):
    # handler 里只设标志位，不直接存盘：handler 可能打断任意一行代码，
    # 在一个 step 的中间保存会得到不一致的状态
    global stop_requested
    stop_requested = True
    print(f"[train] 收到信号 {signal.Signals(signum).name}，当前 step 结束后保存", flush=True)


signal.signal(signal.SIGTERM, on_sigterm)

print(f"[train] PID={os.getpid()} 开始训练", flush=True)
step = 0
try:
    while step < 300:  # 上限 30 秒，防止实验脚本出错时一直挂着
        time.sleep(0.1)  # 假装在算一个 step
        step += 1
        if stop_requested:
            with open(CKPT, "w") as f:
                json.dump({"step": step}, f)
            print(f"[train] 已保存 checkpoint: step={step}", flush=True)
            sys.exit(0)
except KeyboardInterrupt:
    # SIGINT（Ctrl+C）在 Python 里默认变成 KeyboardInterrupt 异常
    print(f"[train] KeyboardInterrupt at step={step}，不保存直接退出", flush=True)
    sys.exit(130)
