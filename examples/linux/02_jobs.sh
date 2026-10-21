#!/bin/bash
# 用 script 分配一个伪终端（pty），在里面跑交互式 bash，
# 这样 Ctrl+Z（\x1a）、jobs、bg、fg 的行为和手敲终端一致
{
  sleep 0.5; printf 'sleep 100\n'
  sleep 0.5; printf '\x1a'            # Ctrl+Z：暂停前台的 sleep
  sleep 0.5; printf 'jobs -l\n'
  sleep 0.3; printf 'bg %%1\n'
  sleep 0.3; printf 'jobs -l\n'
  sleep 0.3; printf 'sleep 200 &\n'
  sleep 0.3; printf 'jobs\n'
  sleep 0.3; printf 'fg %%2\n'
  sleep 0.5; printf '\x03'            # Ctrl+C：给前台作业发 SIGINT
  sleep 0.3; printf 'jobs\n'
  sleep 0.3; printf 'kill %%1\n'
  sleep 0.3; printf 'jobs\n'
  sleep 0.3; printf 'exit\n'
} | script -q /dev/null env BASH_SILENCE_DEPRECATION_WARNING=1 PS1='$ ' bash --norc -i 2>&1 | tr -d '\r'
