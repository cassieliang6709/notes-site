#!/bin/bash
# SSH 断开时，终端会给其中的进程发 SIGHUP。这里手动发 SIGHUP 模拟断线
cd "$(dirname "$0")"
sleep 60 &
plain=$!
nohup sleep 60 > /dev/null 2>&1 &
guarded=$!
sleep 0.2
kill -HUP $plain $guarded
sleep 0.2
for p in $plain $guarded; do
  if kill -0 $p 2>/dev/null; then echo "PID $p 还活着"; else echo "PID $p 已经退出"; fi
done
echo "(第一个是普通 sleep，第二个是 nohup sleep)"
kill $guarded 2>/dev/null
wait 2>/dev/null
