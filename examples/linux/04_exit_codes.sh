#!/bin/bash
true;                         echo "true          -> $?"
false;                        echo "false         -> $?"
ls /no/such/dir 2>/dev/null;  echo "ls 不存在的目录 -> $?"
python3 -c 'import sys; sys.exit(3)'; echo "sys.exit(3)   -> $?"
python3 -c 'raise ValueError'  2>/dev/null; echo "未捕获异常     -> $?"
nosuchcmd 2>/dev/null;        echo "命令不存在     -> $?"
# && 只有前一个成功（退出码 0）才执行后一个；|| 相反
false && echo "不会打印" || echo "false 之后走了 || 分支"
