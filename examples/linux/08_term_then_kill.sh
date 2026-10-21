#!/bin/bash
# 先礼后兵：先发 SIGTERM，等一段时间还没退出再发 SIGKILL
# 这里故意起一个忽略 SIGTERM 的进程，模拟"卡住、不响应 TERM"的训练任务
bash -c 'trap "" TERM; while true; do sleep 0.1; done' &
pid=$!
sleep 0.3

kill -TERM $pid
for i in 1 2 3; do
  sleep 1
  if ! kill -0 $pid 2>/dev/null; then echo "第 ${i}s：已经退出"; break; fi
  echo "第 ${i}s：发了 SIGTERM，进程 $pid 还活着"
done
if kill -0 $pid 2>/dev/null; then
  echo "超时，改发 SIGKILL"
  kill -KILL $pid
fi
wait $pid 2>/dev/null
echo "退出码: $?"
