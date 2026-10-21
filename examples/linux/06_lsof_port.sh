#!/bin/bash
# 起一个本地 HTTP 服务占住端口，再用 lsof 反查是谁占的
PY=/Users/liangyue/01_Inbox/study.py/.venv/bin/python
$PY -m http.server 8765 --bind 127.0.0.1 > /dev/null 2>&1 &
srv=$!
sleep 1
# -i :端口 按端口过滤；-P -n 不把端口和 IP 翻译成名字，输出更快更直观
lsof -nP -i :8765
kill $srv
wait 2>/dev/null
echo "--- kill 之后再查"
lsof -nP -i :8765 || echo "(没有进程占用 8765，lsof 退出码 $?)"
