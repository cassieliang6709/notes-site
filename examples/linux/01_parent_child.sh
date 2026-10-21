#!/bin/bash
# 父进程（这个脚本）启动两个子进程，再用 ps 看 PID / PPID 的关系
echo "脚本自己的 PID: $$"
sleep 30 &
child1=$!
sleep 30 &
child2=$!
echo "启动的子进程: $child1 $child2"
# -o 自定义列：PPID 一列能看出谁是谁的父进程
ps -o pid,ppid,stat,command -p $$,$child1,$child2
# 实验结束，只清理自己启动的进程
kill $child1 $child2
wait 2>/dev/null
echo "清理完毕"
