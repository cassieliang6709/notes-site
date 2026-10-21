#!/bin/bash
# df 看"整块盘还剩多少"，du 看"某个目录占了多少"
echo "--- df -h /"
df -h /
echo "--- du -sh：一个装了 PyTorch 的 venv 里，最大的 5 个包"
du -sh /Users/liangyue/01_Inbox/study.py/.venv/lib/python3.12/site-packages/* 2>/dev/null | sort -h | tail -5
