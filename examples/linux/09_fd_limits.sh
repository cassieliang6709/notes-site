#!/bin/bash
# Linux 上 /proc/PID/fd 和 /proc/PID/limits 能直接看"进程开了哪些文件、上限多少"；
# macOS 没有 /proc，用 lsof -p 和 ulimit 看同一件事
PY=/Users/liangyue/01_Inbox/study.py/.venv/bin/python
$PY - <<'PYEOF' &
import time, tempfile
# 故意多开几个文件，让 lsof 有东西可看
fs = [tempfile.TemporaryFile() for _ in range(3)]
time.sleep(3)
PYEOF
pid=$!
sleep 1
echo "--- lsof -p $pid（只看数字 FD，即进程自己打开的文件）"
# FD 列是数字 + 读写模式的行才是 open() 得到的描述符；cwd/txt 是目录和可执行文件映射
lsof -nP -p $pid | awk 'NR==1 || $4 ~ /^[0-9]+[urw]$/'
wait $pid

echo "--- 当前 shell 的打开文件数上限"
echo "soft: $(ulimit -Sn)  hard: $(ulimit -Hn)"

echo "--- 把 soft 上限降到 20 后再开 50 个文件"
# 放进子 shell：ulimit 只影响这个子 shell 及其子进程，不污染外层
(
  ulimit -Sn 20
  $PY -c '
fs = []
try:
    for i in range(50):
        fs.append(open("/dev/null"))
except OSError as e:
    print(f"打开到第 {len(fs)} 个时失败: errno={e.errno} {e.strerror}")
'
)
