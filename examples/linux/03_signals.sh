#!/bin/bash
# 对同一个训练脚本分别发 SIGTERM / SIGINT / SIGKILL，比较行为和退出码
cd "$(dirname "$0")"
# 非交互 bash 会让后台命令忽略 SIGINT（防止 Ctrl+C 误杀后台任务）；
# set -m 打开作业控制后不再这样做，SIGINT 才能送达
set -m
PY=/Users/liangyue/01_Inbox/study.py/.venv/bin/python

for sig in TERM INT KILL; do
  rm -f ckpt.json
  echo "===== kill -$sig"
  $PY train_with_ckpt.py &
  pid=$!
  sleep 1
  kill -$sig $pid
  wait $pid
  echo "退出码: $?"
  if [ -f ckpt.json ]; then echo "checkpoint: $(cat ckpt.json)"; else echo "checkpoint: 没有"; fi
done
rm -f ckpt.json
