---
title: MIT Missing Semester 2026
description: MIT Missing Semester 2026 全 9 讲：shell、Git、调试、打包、AI 编程与代码质量
course: MIT The Missing Semester of Your CS Education (IAP 2026)
updated: 2026-10-22
source: https://missing.csail.mit.edu/
tags:
  - MissingSemester
  - Shell
  - 工程习惯
  - 学习笔记
---

# MIT Missing Semester 2026

> **前置知识**：会用一门编程语言写小程序；路线位置见 [[05 Learning/01 CS 基础/自学路线/00 路线总览|CS 自学路线]]

> [!abstract] 要点
> - shell 的核心是「把小程序用参数、流、环境变量、退出码、信号连起来」，掌握这五样就能读懂大多数脚本。
> - Git 的本质是一个由 blob / tree / commit 组成、用 hash 寻址的 DAG，加上一组可移动的 ref；所有命令都是在加对象或移动 ref。
> - 调试先靠日志和调试器定位，性能问题先测量（`time`、profiler）再优化，不要凭直觉。
> - 「能在我机器上跑」不等于能交付：要靠虚拟环境、锁文件、容器和配置分离来保证可复现。
> - AI 工具（补全、inline chat、coding agent）贯穿每一讲，并有单独一讲 Agentic Coding；用好它的前提是你能验证它的输出。

| 项目 | 内容 |
|---|---|
| 课程 | MIT IAP 2026，9 讲，每讲约 1 小时，配 exercises（无官方答案） |
| 链接 | [官网](https://missing.csail.mit.edu/) · [Lecture 1 讲义 + 视频](https://missing.csail.mit.edu/2026/course-shell/) · YouTube 有 2026 / 2020 / 2019 三版 · 官网列有社区中文翻译（未经课程方审核） |
| 学法 | 看视频 → 对着讲义敲一遍例子 → 挑 exercises 做 |
| 往年专题（2026 未讲） | 2020：Data Wrangling、Security and Cryptography、Potpourri、Q&A；2019：Backups、Automation、Machine Introspection、OS Customization、Web and Browsers、Security and Privacy |

本文命令默认在 macOS（zsh）上运行；与 Linux（GNU 工具）不同的地方单独标出。相关仓库与资源见 [[05 Learning/01 CS 基础/自学路线/99 · 补充资源与工程习惯|99 · 补充资源与工程习惯]]。

## Lecture 1 - Course Overview + Introduction to the Shell

shell 是文本界面：把很多小程序组合起来，把重复操作自动化。bash / zsh 本身也是一门编程语言。

### 1. Shell 基础

- 命令按空格拆开：第一个词是程序，后面都是参数。参数里有空格就加引号（`"My Photos"`）或用 `\` 转义（`My\ Photos`）。
- 查帮助：`man`、`--help`、`tldr`（只给常用例子）。
- 目录导航：`cd`、`pwd`；以 `/` 开头的是绝对路径，否则相对当前目录；`.` 是当前目录，`..` 是上一级；Tab 补全。
- `cd` 是 shell builtin，不是独立程序。用 `type cd` 查看，输出 `cd is a shell builtin`；zsh 的 `which` 也是 builtin，`which cd` 会显示 `cd: shell built-in command`。
- `$PATH` 是一个用 `:` 分隔的目录列表，shell 从左到右查找程序；`which` 显示最终运行的是哪个文件。

```quiz
单选：`PATH` 是 `/usr/bin:/opt/homebrew/bin`，两个目录里都有 `python3`。直接敲 `python3` 会运行哪一个？
- [x] `/usr/bin/python3`，因为 shell 按 PATH 里目录的先后顺序查找，找到第一个就停
- [ ] `/opt/homebrew/bin/python3`，因为 shell 会挑版本更新的那个
- [ ] `/opt/homebrew/bin/python3`，因为后安装的程序会覆盖先安装的
- [ ] 两个都找到了，shell 报错要求写全路径
> PATH 是一个有序列表，shell 从左到右逐个目录查找，第一个命中的就是要运行的程序，后面的目录不会再看。`which python3` 显示的就是这个结果。
> shell 不比较版本，也不看安装时间，更不会因为有多个候选而报错。想用 Homebrew 的版本，就把 `/opt/homebrew/bin` 放到 PATH 前面，或者写全路径。
```

```quiz
单选：假设 `cd` 不是 builtin，而是一个独立程序 `/usr/bin/cd`。在 shell 里运行 `cd /tmp` 后会发生什么？
- [ ] 报错，因为独立程序没有权限访问 `/tmp`
- [x] 命令正常结束，但 shell 的当前目录没有变
- [ ] 当前目录切换成功，只是比 builtin 慢一点
- [ ] 所有打开的终端窗口都切换到 `/tmp`
> 运行外部程序时，shell 会创建一个子进程。子进程可以把**自己的**工作目录改成 `/tmp`，但它随后就退出了，父进程（shell）的工作目录不受影响。所以 `cd` 必须在 shell 进程内部执行，也就是做成 builtin。
> 这和权限无关；"切换成功只是慢"错在以为子进程能改父进程的状态；每个终端都是独立的 shell 进程，更不会互相影响。
```

### 2. 常用工具

| 经典工具 | 用途 | 推荐替代 |
|---|---|---|
| `ls` | 列出文件 | `eza` |
| `cat` / `head` / `tail` / `sort` / `uniq` | 文本处理 | `bat` |
| `grep` | 按正则搜索（`-r` 递归） | `ripgrep` |
| `sed` | 批量替换（`s/a/b/g`） | — |
| `find` | 按条件找文件（`-exec ... {} \;`） | `fd` |
| `awk` | 按列解析（`'{print $2}'`、`-F,`） | — |
| `cd` | 切换目录 | `zoxide` |

课上的综合例子：用一条 pipeline 从远程服务器的 SSH 日志里统计出现次数最多的 10 个登录用户名（`ssh` → `grep` → `sed` → `sort | uniq -c` → `sort -nk1,1 | tail` → `awk` → `paste -sd,`）。每一级只做一件事，前一级的输出就是后一级的输入。

### 3. bash 编程

- **pipe `|`**：把前一个程序的 stdout 接到后一个程序的 stdin。
- **重定向**：`>` 覆盖写入、`>>` 追加、`<` 从文件读入；`tee` 一边输出到屏幕一边写文件。
- **控制流**：`if` / `while` / `for` 都根据命令的退出码分支；`[ ]`（即 `test` 命令）做比较，bash/zsh 的 `[[ ]]` 不会对变量做单词拆分，更安全。
- **命令替换** `$(...)`：把命令输出当字符串用，比反引号好，因为可以嵌套。
- **脚本**：
  - shebang `#!/bin/bash`：告诉系统用哪个解释器运行这个文件，配合 `chmod +x` 后可以 `./script.sh` 直接运行。
  - `set -euo pipefail`：命令失败就退出、用到未定义变量就报错、pipeline 中间失败也算失败。
- 用 `shellcheck` 检查脚本；超过大约 100 行就换成 Python。

```quiz
多选：关于 pipe 和重定向，下面哪些说法是对的？
- [x] `ls > out.txt` 连续执行两次，`out.txt` 里只剩第二次的输出
- [x] `echo hi >> log.txt` 会把 `hi` 加到 `log.txt` 末尾，原有内容保留
- [x] `cmd1 | cmd2` 把 `cmd1` 的 stdout 接到 `cmd2` 的 stdin
- [ ] `cmd1 | cmd2` 会把 `cmd1` 的 stdout 和 stderr 一起传给 `cmd2`
- [ ] `sort < data.txt` 会把 `sort` 的输出写进 `data.txt`
> `>` 每次都会先清空文件再写，所以只留最后一次；`>>` 是追加。pipe 连接的是前一个程序的 stdout 和后一个程序的 stdin。
> pipe 默认只传 stdout，stderr 仍然直接打到终端，所以错误信息不会被后面的 `grep` 过滤掉。`<` 的方向相反，是让 `sort` 从 `data.txt` 读入，不会写这个文件。
```

```quiz
单选：脚本开头只写了 `set -eu`（没有 `pipefail`）。执行 `grep foo missing.txt | sort` 时，`grep` 因为文件不存在而失败，接下来会怎样？
- [ ] 脚本立即退出，因为 `set -e` 遇到任何失败的命令都会退出
- [x] 脚本继续往下执行，因为这条 pipeline 的退出码取最后一个命令 `sort` 的，而 `sort` 成功了
- [ ] 脚本报"未定义变量"错误，因为 `-u` 会检查文件是否存在
- [ ] `sort` 不会运行，因为前一个命令失败后 pipe 会被切断
> 默认情况下，pipeline 的退出码只看最后一个命令。`sort` 读到空输入也会正常结束、返回 0，所以 `set -e` 认为这条命令成功了。加上 `pipefail` 后，pipeline 中间任何一个命令失败都算整条失败，脚本才会退出。
> `-u` 只管变量有没有定义，和文件无关；pipe 两端的程序是同时启动的，`grep` 失败并不会阻止 `sort` 运行。
```

### 4. macOS 差异

- 默认 shell 是 **zsh**，课上的 bash 语法基本通用，history 文件在 `~/.zsh_history`。系统自带的 `/bin/bash` 是 3.2（2007 年的版本），缺不少新特性。
- macOS 的 `sed` 是 BSD 版，`sed -i` 后面必须跟备份后缀，不要备份就写空字符串（本机实测）：

```bash
sed -i 's/apple/APPLE/' f.txt      # BSD sed 把 's/...' 当成后缀，报错：
# sed: 1: "f.txt": invalid command code f
sed -i '' 's/apple/APPLE/' f.txt   # macOS 正确写法；GNU sed 写 sed -i 's/.../' f.txt
```

---

## Lecture 2 - Command-line Environment

命令行程序之间靠五种约定协作：**参数、流、环境变量、退出码、信号**。

### 1. 参数与 glob

- 参数全是字符串，由程序自己解释。`ls -l folder/` 等于运行 `/bin/ls`，参数列表是 `['-l', 'folder/']`。脚本里用 `$1`…`$9` 取第 n 个，`$@` 是全部，`$#` 是个数，`$0` 是脚本名。
- **flag** 是以 `-` / `--` 开头的可选参数。短 flag 可以合并：`ls -la` 等于 `ls -l -a`。长 flag（`--all`）是 GNU 风格；macOS 的 BSD `ls` 不认 `--all`（报 `unrecognized option`），只能用 `-a`。
- `--` 表示「后面不再是 flag」。文件名以 `-` 开头时必须用它（本机实测）：

```bash
touch -- -myfile
rm -myfile        # rm: illegal option -- m   （BSD rm 把它当成 flag）
rm -- -myfile     # 正常删除
```

- **glob 由 shell 在运行程序之前展开**，程序拿到的是展开后的文件名列表：`*` 匹配任意个字符，`?` 匹配一个字符，`{a,b,c}` 展开成多个词（不管文件存不存在）。

```bash
echo {a,b,c}.txt          # a.txt b.txt c.txt
cp config.{yml,yml.bak}   # 等于 cp config.yml config.yml.bak
```

- 递归的 `**/*.py`：zsh 默认支持；bash 4+ 要 `shopt -s globstar`，macOS 自带的 bash 3.2 不支持，`**` 只当 `*` 用（本机实测只匹配到一层）。

### 2. 流与重定向

pipeline 里的所有程序**同时启动**，前一个的 stdout 边产出、后一个边读。stderr 不进 pipe，所以 `ls /nonexistent | grep x` 的报错仍然打在屏幕上。

| 写法 | 作用 |
|---|---|
| `> f` / `>> f` | stdout 覆盖 / 追加到文件 |
| `2> f` | stderr 写到文件 |
| `&> f` | stdout 和 stderr 都写到文件（bash / zsh） |
| `> f 2>&1` | 同上的 POSIX 写法：先把 stdout 指向 f，再让 stderr 跟着 stdout |
| `< f` | 从文件读 stdin |
| `> /dev/null 2>&1` | 丢弃全部输出 |

`2>&1` 的含义是「把 fd 2 指向 fd 1 **此刻**指向的地方」，所以顺序有影响（本机实测）：

```bash
ls /nonexistent > a.txt 2>&1   # 报错写进 a.txt
ls /nonexistent 2>&1 > b.txt   # 报错仍打到屏幕，b.txt 为空
```

很多程序把参数 `-` 理解为「读 stdin」，如 `echo hello | grep hello -`。`fzf` 读 stdin 后提供交互式模糊筛选（`ls | fzf`）。

### 3. 变量、引号与替换

- 赋值 `foo=bar` 等号两边**不能有空格**；`foo = bar` 会被当成运行程序 `foo`，zsh 报 `command not found: foo`。
- 双引号展开变量，单引号原样保留：`echo "$foo" '$foo'` 输出 `bar $foo`。
- 不加引号的变量会被拆词（bash）：`x="a b"; for i in $x` 循环两次，`for i in "$x"` 循环一次。zsh 默认不拆，但写脚本时照样加引号。
- `$(cmd)` 命令替换；`<(cmd)` **进程替换**，把输出变成一个临时文件名，适合只接受文件参数的程序：`diff <(ls src) <(ls docs)`。
- **shell 变量 vs 环境变量**：普通赋值只在当前 shell 可见；`export` 后才会被子进程继承。`VAR=x cmd` 只对这一条命令生效。

```bash
NOTEXP=1; bash -c 'echo [$NOTEXP]'    # []        子进程看不到
export DEBUG=1; bash -c 'echo $DEBUG' # 1
TZ=Asia/Tokyo date +%Z                # JST；之后 echo $TZ 仍为空
```

`printenv` 列出环境变量，`unset` 删除。程序会隐式读取 `HOME`、`TZ`、`PATH` 等变量。

```quiz
单选：在交互 shell 里执行 `DEBUG=1`（没有 export），再运行 `python3 app.py`。`app.py` 里的 `os.environ.get("DEBUG")` 得到什么？
- [ ] `"1"`，因为变量已经在当前 shell 里定义了
- [x] `None`，因为没有 export 的变量不会传给子进程
- [ ] `1`（整数），因为 shell 会自动推断类型
- [ ] 报错，因为环境变量名必须小写
> 子进程只继承**环境变量**。`DEBUG=1` 单独一行只创建 shell 变量，要 `export DEBUG=1` 或写成 `DEBUG=1 python3 app.py` 才能传进去。
> shell 变量都是字符串，没有类型；变量名大写只是惯例，不是要求。
```

### 4. 退出码

- 0 表示成功，非 0 表示失败；`$?` 是上一条命令的退出码（`false; echo $?` 输出 1）。脚本用 `exit N` 设置。
- `&&` 前一条成功才运行后一条，`||` 前一条失败才运行：`grep -q pattern file || echo "not found"`。
- `if`、`while` 判断的也是退出码，所以 `while read line; do ...; done < file` 能逐行读文件，读完 `read` 返回非 0，循环结束。

### 5. 信号与作业控制

信号是发给进程的软件中断，进程可以安装 handler 捕获（SIGKILL、SIGSTOP 除外）。`kill -l` 列出所有信号。

| 信号 | 触发方式 | 默认行为 / 用途 |
|---|---|---|
| SIGINT | `Ctrl-C` | 中断前台进程，可被捕获忽略 |
| SIGQUIT | `Ctrl-\` | 退出（并可能 core dump） |
| SIGTERM | `kill PID`（默认信号） | 请程序优雅退出 |
| SIGKILL | `kill -9 PID` | 立即杀死，不能捕获；可能留下孤儿子进程、临时文件 |
| SIGTSTP | `Ctrl-Z` | 暂停前台进程 |
| SIGHUP | 关闭终端 | 终端下的作业默认被杀 |

作业控制：`cmd &` 放到后台（输出仍会打到终端，最好重定向）；`jobs` 列出作业，用 `%1` 指代；`fg` / `bg` 把暂停的作业放到前台 / 后台继续；`$!` 是最近一个后台进程的 PID。想让进程在关终端后继续跑，用 `nohup cmd &` 或 `disown`，更省事的是在 tmux 里跑。

脚本里用 `trap` 保证清理（本机实测，`exit 3` 时 handler 仍执行，脚本退出码仍是 3）：

```bash
#!/bin/bash
tmp=$(mktemp)
cleanup() { rm -f "$tmp"; echo "cleaned $tmp"; }
trap cleanup EXIT          # 正常结束、exit、set -e 退出都会触发
echo "working"; exit 3
```

```quiz
单选：一个程序卡住了，`Ctrl-C` 没反应。最合适的下一步是什么？
- [ ] 直接 `kill -9`，因为 SIGKILL 最干净
- [x] 先 `kill PID` 发 SIGTERM，等一会儿还不退出再用 `kill -9`
- [ ] 关掉终端窗口，SIGHUP 一定能杀死它
- [ ] 按 `Ctrl-Z`，暂停等于结束
> `Ctrl-C` 发的是 SIGINT，程序可能捕获并忽略了它。SIGTERM 给程序机会执行清理（写完文件、删临时文件）；SIGKILL 不能被捕获，进程没机会清理，所以只作为最后手段。
> SIGHUP 同样可以被捕获或被 `nohup` 忽略；`Ctrl-Z` 只是暂停，进程还在，`fg` 就能恢复。
```

### 6. SSH 与远程机器

- `ssh alice@server` 登录。`ssh alice@server ls | wc -l` 中 `ls` 在远程跑、`wc` 在本地跑；整条加引号 `ssh alice@server 'ls | wc -l'` 才全在远程。
- **公钥登录**：`ssh-keygen -a 100 -t ed25519 -f ~/.ssh/id_ed25519` 生成密钥对；私钥 `id_ed25519` 绝不外传，公钥 `.pub` 追加到服务器的 `~/.ssh/authorized_keys`（`ssh-copy-id` 自动完成，macOS 自带此命令）。私钥设 passphrase，配合 `ssh-agent` 免重复输入。
- **传文件**：`scp a.txt server:path/`；`rsync -av --partial src/ server:dst/` 只传有变化的文件、能断点续传，大目录用它。
- **`~/.ssh/config`** 存别名和默认参数，`scp`、`rsync`、`git` 都会读：

```
Host vm
    HostName 192.168.64.5
    User alice
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 9999 localhost:8888   # 本机 9999 端口转发到远程 8888
```

之后 `ssh vm` 即可。Mosh 是能扛断网、切网络、高延迟的 SSH 替代品。

### 7. tmux

终端复用器：一个终端里开多个 session / window / pane，并且能 **detach**（断开后程序继续跑）再 attach 回来，远程跑长任务时比 `nohup` 方便。快捷键都是先按前缀 `Ctrl-b` 再按一个键。

| 操作 | 命令 / 按键 |
|---|---|
| 新建命名 session | `tmux new -s work` |
| 列出 / 重新连接 | `tmux ls` / `tmux a -t work` |
| detach | `Ctrl-b d` |
| 新 window / 切到第 N 个 | `Ctrl-b c` / `Ctrl-b N` |
| 上下分屏 / 左右分屏 | `Ctrl-b "` / `Ctrl-b %` |
| 在 pane 间移动 / 放大当前 pane | `Ctrl-b 方向键` / `Ctrl-b z` |
| 进入滚动模式 | `Ctrl-b [` |

### 8. 定制 shell：PATH、alias、dotfiles

- 加 PATH：`export PATH="$PATH:$HOME/bin"`，写进 `~/.zshrc`（zsh）或 `~/.bashrc` 才能每次生效。
- **alias**：`alias ll="ls -lh"`（等号两边无空格）。可以覆盖默认行为，如 `alias mv="mv -i"`；`\mv` 绕过 alias；`alias ll` 查看定义，`unalias` 删除。alias 只是文本替换，参数只能接在末尾，需要参数在中间时写函数。
- `Ctrl-R` 反向搜索历史；装了 fzf 的 shell 集成后变成模糊搜索。
- **dotfiles**（`~/.zshrc`、`~/.gitconfig`、`~/.ssh/config`、`~/.tmux.conf` 等）放进一个 Git 仓库，用脚本 `ln -s` 链接到家目录，新机器一键恢复。别人的 dotfiles 可以参考，别整份照抄；oh-my-zsh 这类框架装太多插件会拖慢 shell 启动。
- 包管理器：macOS 用 Homebrew（`brew install ripgrep fd`），Ubuntu 用 apt。`curl ... | bash` 会直接执行没看过的远程代码，先下载、用 `less` 看一遍再运行。
- AI：`llm cmd "..."` 这类工具把自然语言翻译成命令；也可以把 LLM 放进 pipeline 处理正则难写的非结构化文本。

```quiz
多选：下面哪些说法是对的？
- [x] `rm *.log` 里的 `*.log` 由 shell 展开，`rm` 收到的是具体文件名
- [x] 文件名以 `-` 开头时，`rm -- -x` 能避免它被当成 flag
- [ ] `ssh host ls | wc -l` 中两个命令都在远程执行
- [ ] alias 可以像函数一样把参数插到命令中间
> glob 在运行程序之前由 shell 展开，所以 `rm` 看不到 `*`。`--` 告诉程序后面的参数都不是 flag。
> 没加引号时 pipe 由本地 shell 解析，`wc` 在本地运行；alias 只做文本替换，参数只能接在末尾，需要中间插参数时写 shell 函数。
```

---

## Lecture 3 - Development Environment and Tools

开发环境的核心是**文本编辑**，外加语法高亮、类型检查、格式化、补全。两条路线：IDE（如 VS Code，功能集成、AI 支持开箱即用）和终端组合（tmux + Vim + zsh + Ruff / Mypy 等 CLI 工具，轻量，在没有 GUI 的服务器上也能用）。两种都要会基本操作，至少精通一种；没偏好就从 VS Code 开始。

### 1. Vim：模态编辑

程序员大部分时间在**移动、阅读、小改**，而不是连续打字。Vim 为此设计：按键是一门可组合的「语言」，不用鼠标和方向键。VS Code（VSCodeVim 插件）、zsh（vi 模式）、Claude Code 都支持 Vim 键位，学一次到处用。

**模式**：同一个键在不同模式下含义不同，例如 `x` 在 Insert 模式输入字母 x，在 Normal 模式删除光标下字符。

| 模式 | 进入方式 | 用途 |
|---|---|---|
| Normal | `Esc`（默认模式） | 移动、执行编辑命令 |
| Insert | `i` | 输入文本 |
| Replace | `R` | 覆盖输入 |
| Visual / 行 / 块 | `v` / `V` / `Ctrl-v` | 选择 |
| Command-line | `:` | `:w` 保存、`:q` 退出、`:6` 跳到第 6 行 |

`Esc` 按得非常频繁，建议把 Caps Lock 改成 Esc（macOS：系统设置 → 键盘 → 键盘快捷键 → 修饰键）。

### 2. Vim 的语法：动词 + 数量 + 名词

**名词（移动）**：

| 按键 | 移动到 |
|---|---|
| `h j k l` | 左 下 上 右 |
| `w` / `b` / `e` | 下个词首 / 词首 / 词尾 |
| `0` / `^` / `$` | 行首 / 第一个非空字符 / 行尾 |
| `gg` / `G` / `12G` | 文件头 / 文件尾 / 第 12 行 |
| `%` | 配对的括号 |
| `f{c}` / `t{c}` | 本行向右找字符 c（落在 c 上 / c 前），`;` `,` 重复 |
| `/regex` 回车，`n` / `N` | 搜索，下一个 / 上一个 |

**动词（编辑）**：`d` 删除、`c` 修改（删除后进 Insert）、`y` 复制（yank）、`p` 粘贴；`o` / `O` 在下 / 上方开新行；`x` 删一个字符；`u` 撤销、`Ctrl-r` 重做；`.` 重复上一次修改。

**组合**：动词 + 移动 = 作用范围。`dw` 删一个词，`d$` 删到行尾，`cw` 改一个词。前面加数字是重复：`3w`、`5j`、`7dw`。

**文本对象**：`i`（inner）只要内容，`a`（around）连同边界。`ci(` 改括号内，`ci"` 改引号内，`da'` 删除整个单引号字符串（含引号）。光标只要在括号或引号里面就行，不需要先移到边界。

例：把第 6 行 `print("fizz")` 改成 `print("buzz")`：`:6` 回车 → `ci"` → 输入 `buzz` → `Esc`，共 4 步，不碰鼠标。

学习资源：终端里运行 `vimtutor`（约 30 分钟）；之后在所有编辑器打开 Vim 模式坚持一个月；VimGolf 用最少按键完成编辑挑战。

```quiz
单选：光标在 `foo(bar, baz)` 的 `baz` 上。想把括号里的内容整体换成 `x`，按键最少的是哪个？
- [ ] `dw` 然后 `i` 输入 `x`
- [x] `ci(` 然后输入 `x`
- [ ] `da(` 然后输入 `x`
- [ ] `0` 然后 `cw` 输入 `x`
> `ci(` 是「change inner parenthesis」：删掉括号里的全部内容（保留括号），并进入 Insert 模式，光标在括号内任何位置都行。
> `dw` 只删一个词，`bar,` 还在；`da(` 会连括号一起删掉，得到 `foox`；`0` 跳到行首后 `cw` 改的是 `foo`。
```

### 3. Language Server（LSP）

IDE 的「跳转定义、查引用、悬停看文档、补全字段和方法、整理 import、实时报错」都来自 **language server**：一个独立进程，理解某种语言的语义，通过 **Language Server Protocol** 和编辑器通信。好处是一种语言只需实现一个 server，所有支持 LSP 的编辑器（VS Code、Neovim……）都能用。例：Python 用 Pylance / Pyright，Go 用 gopls，Rust 用 rust-analyzer。

常见坑：Python 的 language server 要知道你用的是哪个解释器 / 虚拟环境，否则会把已安装的包标成 `import could not be resolved`。在 VS Code 里用「Python: Select Interpreter」选项目的 `.venv`（虚拟环境见 [[#Lecture 6 - Packaging and Shipping Code|Lecture 6]]）。项目没写类型标注时，可以在设置里关掉严格的类型检查。

```quiz
单选：VS Code 打开一个 Python 项目，代码能正常运行，但编辑器把 `import numpy` 标红说找不到模块。最可能的原因是？
- [ ] numpy 没装，代码能运行只是巧合
- [x] language server 用的解释器不是项目的虚拟环境，看不到里面装的包
- [ ] LSP 不支持第三方库，只能分析标准库
- [ ] 需要把 numpy 的源码复制到项目目录
> language server 是独立进程，它按配置的解释器路径去找已安装的包。终端里激活了 `.venv` 运行代码，但编辑器选的是系统 Python，就会出现「能跑但标红」。选对解释器即可。
> LSP 完全支持第三方库（跳转定义能跳进库源码）；包装在虚拟环境里就够了，不需要复制源码。
```

### 4. AI 辅助编程的三种形态

| 形态 | 触发方式 | 适合 |
|---|---|---|
| 自动补全 | 打字时在光标处给出续写 | 写样板代码；用函数名、注释、docstring 引导 |
| inline chat | 选中代码 + 写指令 | 改已有代码，如「改成只用标准库」 |
| coding agent | 对话下达任务，agent 自己读写文件、跑命令 | 多文件、多步骤任务（见 [[#Lecture 7 - Agentic Coding|Lecture 7]]） |

补全的质量取决于上下文：函数叫 `extract(contents)` 时模型只能瞎猜，改名 `extract_links` 或加一行注释「提取所有 Markdown 链接」，就能补出正确的 `re.findall`。补全只在光标处插入，像 `import re` 这种应该放在文件顶部的代码，它可能塞进函数体里，要自己挪。工具：VS Code + GitHub Copilot（学生免费）或 Cursor。

### 5. 扩展与远程开发

- **Dev Containers**：把开发工具链装在容器里，项目自带环境定义（`devcontainer.json`），新人打开即用。
- **Remote SSH**：编辑器界面在本地，文件和运行都在远程机器（如云上 GPU 服务器）。
- **Live Share**：多人实时编辑同一文件。

---

## Lecture 4 - Debugging and Profiling

代码做的是你写的，不一定是你想的。调试找「行为不对」，profiling 找「慢 / 吃资源」。

### 1. print 与日志

- **print 调试**：在可疑位置打印变量，缩小范围，再打印，直到定位。简单有效。
- **日志**（logging）是带纪律的 print：有级别（DEBUG / INFO / WARNING / ERROR），可按级别过滤、输出到不同位置、用结构化格式（如 JSON）方便以后检索。修好 bug 后，把有用的 print 改成 `logger.debug(...)` 留下，下次不用改代码就能打开。
- 看别人程序的日志：加 `-v` / `--verbose`（有些支持 `-vvv`）；Linux 服务日志在 `/var/log/` 或用 `journalctl -u 服务名`；macOS 用 `log show` 或「控制台」App。

### 2. 调试器

不知道该打印什么、bug 难复现、程序启动很慢时，用调试器：在某行停下、单步执行、查看任意变量、看调用栈、崩溃后检查现场。

| 操作 | pdb（Python） | gdb | lldb（macOS 自带） |
|---|---|---|---|
| 设断点 | `b 5` / `b func` | `b file.c:5` | `b file.c:5` |
| 运行 / 继续 | `c` | `run` / `c` | `run` / `c` |
| 单步（进入函数 / 不进入） | `s` / `n` | `step` / `next` | `s` / `n` |
| 跑完当前函数 | `r` | `finish` | `finish` |
| 打印变量 | `p x` | `p x` | `p x` |
| 调用栈 | `w` | `bt` | `bt` |
| 值变化时停 | — | `watch x` | `watchpoint set variable x` |

本机实测：`average([2, 4, 6])` 应该返回 4，结果是 3.0。在 return 那行设断点检查：

```text
$ python3 -m pdb avg.py
(Pdb) b 5
(Pdb) c
-> return total / len(xs) - 1
(Pdb) p total, len(xs)
(12, 3)
(Pdb) p total / len(xs)
4.0          # 前面的计算都对，多出来的 "- 1" 就是 bug
```

C / C++ / Rust 要用 `-g` 编译才有行号和变量名（调试符号，DWARF 格式）；做 profiling 时再加 `-fno-omit-frame-pointer`，调用栈才可靠。macOS 上 `gdb` 需要额外代码签名才能调试进程，直接用 `lldb` 更省事。

**record-replay（rr）**：对竞态、依赖时序的「Heisenbug」，加 print 会改变时序让 bug 消失。`rr record ./prog` 录下一次执行，`rr replay` 进入 gdb，可以无限次确定性重放，还能**倒着执行**（`reverse-continue`、`reverse-step`）。典型用法：崩溃时某变量被写坏 → 对它设 watchpoint → `reverse-continue` 直接回到写坏它的那一行。限制：仅 Linux、需要硬件性能计数器（多数云 VM 没有），且 rr 把线程串行化，有些竞态在它下面不出现。

### 3. 系统调用追踪

程序打开文件、分配内存、联网都要经过系统调用。看它调了什么，就能知道它卡在哪、读了哪个配置文件。

- Linux：`strace ./prog`；`-e trace=file` 只看文件相关，`-f` 跟踪子进程，`-p PID` 附加到运行中的进程，`-T` 显示每次调用耗时。
- macOS：`dtruss`（基于 DTrace），需要 `sudo`，且开启 SIP 时无法追踪系统自带程序。
- Linux 进阶：eBPF / `bpftrace` 在内核里跑小程序，开销低、能统计聚合，例如统计全系统每种 syscall 的次数；需要 root。

网络：`sudo tcpdump -i any port 80` 抓包，`-w x.pcap` 存下来用 Wireshark 看。HTTPS 加密后抓包看不到内容，改用浏览器开发者工具的 Network 面板或 mitmproxy。

### 4. 内存错误：sanitizer 与 Valgrind

越界、use-after-free、内存泄漏往往不当场崩溃，而是悄悄写坏别的数据，过很久才出问题。

- **Sanitizer**：编译时插桩，运行时检查，速度够快，可以放进 CI。`-fsanitize=address`（ASan，越界 / UAF / 泄漏）、`thread`（TSan，数据竞争）、`memory`（MSan，读未初始化内存，Apple clang 不支持）、`undefined`（UBSan，如有符号整数溢出）。
- **Valgrind**：不用重新编译，在模拟 CPU 上运行程序，慢很多倍；适合没有源码的程序。`valgrind --leak-check=full ./prog`。主要用于 Linux，Apple Silicon macOS 上不可用。

本机实测（Apple clang 21）：

```c
char *buf = malloc(16);
strcpy(buf, "hi");
free(buf);
buf[0] = 'H';          /* use-after-free */
printf("%s\n", buf);
```

```text
$ cc uaf.c -o uaf && ./uaf
H                                   # 不加检查：看起来完全正常
$ cc -fsanitize=address -g uaf.c -o uaf && ./uaf
ERROR: AddressSanitizer: heap-use-after-free ...
WRITE of size 1 at 0x6020000000d0 thread T0
    #0 ... in main uaf.c:8          # 直接指出第 8 行
freed by thread T0 here: ...
```

AI 擅长解释晦涩的编译错误（C++ 模板、Rust borrow checker）、分析 stack trace 和 ASan 报告，但会编造解释、给出掩盖症状的「修复」，结论要用上面的工具验证。

```quiz
单选：一个 C 程序有 use-after-free，但每次运行输出都正常。为什么需要 ASan？
- [ ] 因为程序其实没有 bug，ASan 只是更严格
- [x] 因为释放后的内存通常还没被复用，写进去不会立刻出错，bug 会在以后某个时刻以别的形式爆发
- [ ] 因为 macOS 会自动修复 use-after-free
- [ ] 因为 ASan 让程序跑得更快
> `free` 只是把内存还给分配器，内容和地址都还在，所以立刻读写往往「看起来没问题」。等这块内存分给别的对象后，写坏的就是别人的数据，崩溃点离真正的 bug 很远。ASan 在访问的瞬间报错并给出行号。
> 这是真 bug，只是暂时没表现；系统不会修复它；ASan 插桩会让程序变慢，而不是更快。
```

### 5. 计时与资源监控

`time` 给出三个数：**real**（墙钟时间，包括等待）、**user**（CPU 在用户态的时间）、**sys**（CPU 在内核态的时间）。real 远大于 user + sys，说明程序在等 I/O 或网络，不是算得慢。

```text
$ /usr/bin/time -p sleep 0.3      # 本机实测
real 0.31
user 0.00
sys 0.00
```

资源监控：`htop` / `btop`（CPU、内存、进程树）、`lsof`（进程打开了哪些文件 / 端口）、`iotop`、`nethogs`。找占用端口的进程：Linux `ss -tlnp | grep :8080`；macOS 没有 `ss`，用 `lsof -nP -iTCP:8080 -sTCP:LISTEN`。

### 6. Profiler

不要猜热点，测出来。

- **tracing profiler** 记录每次函数调用：精确，开销大（如 Valgrind 的 callgrind）。
- **sampling profiler** 每隔固定时间（如 1 ms）采样调用栈：开销小，能用在生产环境（如 Linux `perf`、Python `py-spy`）。

本机 cProfile 实测（`slow()` 对 200 万个数求平方和）：

```text
$ python3 -m cProfile -s cumulative slow.py
   2000009 function calls in 0.445 seconds
   ncalls  tottime  cumtime filename:lineno(function)
        1    0.000    0.445 slow.py:1(slow)
  2000001    0.248    0.248 slow.py:2(<genexpr>)
        1    0.000    0.000 slow.py:3(fast)
```

`tottime` 是函数自身耗时，`cumtime` 包含它调用的子函数。cProfile 属于 tracing 型，200 万次 generator 调用的开销会被它放大。

**火焰图**：纵轴是调用栈层次，横轴宽度是该函数占用的时间比例，一眼看出最宽的「平台」在哪。Linux：`perf record -g ./prog` → `perf script | stackcollapse-perf.pl | flamegraph.pl > out.svg`；也可以用 Speedscope 查看。`perf stat ./prog` 给出 cycles、instructions、IPC、分支预测失败数、缺页等计数器。内存 profiling：Valgrind `massif`、Python `memory-profiler`。

**benchmark**：`hyperfine --warmup 3 'fd -e jpg' 'find . -iname "*.jpg"'` 多次运行、给出均值和方差，比手动 `time` 一次可靠。

```quiz
多选：一个脚本 `time` 结果是 real 10s、user 0.5s、sys 0.2s。下面哪些判断合理？
- [x] 大部分时间在等待（网络、磁盘、sleep 或锁），不是 CPU 计算
- [x] 优化算法的常数因子基本没用
- [ ] 应该换用更快的 CPU
- [ ] 程序一定用了多线程
> real 是墙钟时间，user + sys 只有 0.7s，说明 CPU 只忙了 7%，剩下的时间进程在等待某种资源。应该查它在等什么（`strace` / `dtruss` 看阻塞在哪个系统调用）。
> 换 CPU 对等待无效；多线程计算会让 user 大于 real，这里正相反。
```

---

## Lecture 5 - Version Control and Git

版本控制系统（VCS）把一个目录的状态保存成一系列**快照**，每个快照附带作者、时间和说明。它回答「这行是谁、什么时候、为什么改的」「哪次提交让测试挂了」，并支持多人并行开发、合并冲突。Git 是事实标准。Git 的命令行接口设计得很乱，自顶向下背命令会很痛苦；先理解数据模型，命令就是对模型的操作。

### 1. 数据模型：blob、tree、commit

用伪代码表示：

```
blob   = array<byte>                    // 文件内容，不含文件名
tree   = map<string, tree | blob>       // 目录：名字 → 子目录或文件
commit = struct {
    parents:  array<commit>             // 0 个（首次提交）、1 个、或 2 个以上（merge）
    author:   string
    message:  string
    snapshot: tree                      // 根目录
}
```

三者都是**对象**，以内容的 SHA-1 hash 为 ID 存在 `.git/objects` 里；对象之间用 hash 互相引用，而不是嵌入。本机实测（仓库有 `foo/bar.txt` 和 `baz.txt`）：

```text
$ git cat-file -p HEAD                 # commit：指向根 tree，记录作者和说明
tree 6e19d9e0ff9fca88c2f41ac47894616c45dd98f6
author Demo <demo@example.com> 1768557600 +0000
committer Demo <demo@example.com> 1768557600 +0000

first snapshot
$ git cat-file -p 'HEAD^{tree}'        # 根 tree：名字 → hash
100644 blob cc628ccd10742baea8241c5924df992b5c019f71	baz.txt
040000 tree dc4e513ce4703e199ea241be1660591fde24f3de	foo
$ git cat-file -p HEAD:foo/bar.txt     # blob：只有内容
hello
```

这种**内容寻址**带来三个性质：

1. **去重**：内容相同的文件只存一份。一次提交只改了一个文件，其他文件的 blob 和 tree 直接复用旧的 hash，所以「每次存完整快照」并不浪费空间。
2. **不可变**：改任何内容 hash 都会变。commit 包含父 commit 的 hash，所以改动历史上任意一点，之后所有 commit 的 hash 都会变。
3. **完整性**：hash 对不上就说明数据损坏。

第二次提交后，commit 多了一行 `parent b37e7bf...`，指向上一个 commit。所有 commit 通过 parent 连成一个**有向无环图（DAG）**：分支是分叉，merge commit 有两个 parent，把分叉合回来。

```quiz
单选：修改了上一个 commit 的说明（`git commit --amend`），下面哪个说法正确？
- [ ] 原 commit 对象被就地修改，hash 不变
- [x] Git 创建了一个新 commit 对象（新 hash），并把当前分支指向它；旧 commit 仍在对象库里
- [ ] 原 commit 被立即永久删除
- [ ] 只改了 `.git/HEAD` 文件里的文字
> commit 的 hash 由内容（包括 message）算出，内容变了 hash 必然变，所以不可能「就地修改」。amend 实际是新建一个 commit，再移动分支 ref。旧 commit 没被引用后还会在库里留一段时间，可以用 `git reflog` 找回。
> 「修改历史」在 Git 里都是「新建对象 + 移动 ref」，这也是为什么改过已推送的历史后需要强推。
```

### 2. 引用：branch、HEAD、tag

40 位 hash 记不住，所以有 **ref**：一个名字指向一个 commit。对象不可变，**ref 可变**。

```text
$ cat .git/HEAD
ref: refs/heads/main                       # HEAD 指向分支 main
$ cat .git/refs/heads/main
b37e7bf30bfe12b391b9046a92141568b353ef03   # main 指向一个 commit
```

- **branch** 就是一个文件，里面是一个 commit hash。新建分支只是写一个 41 字节的文件，所以非常便宜。提交时，当前分支自动前移到新 commit。
- **HEAD** 表示「你现在在哪」，决定下一个 commit 的 parent。通常 HEAD 指向某个分支；`git checkout <hash>` 后 HEAD 直接指向 commit，叫 **detached HEAD**，此时的提交不属于任何分支，切走后只能靠 reflog 找回。
- **tag** 是不会移动的 ref，常用来标版本号（`git tag v1.0`）。
- **仓库 = 对象库 + ref 表**。所有 Git 命令要么新增对象，要么移动 ref。

### 3. 暂存区（index）

Git 不直接把工作目录拍成快照，中间有一层**暂存区**：`git add` 把文件当前内容放进暂存区，`git commit` 把暂存区做成快照。这样可以只提交一部分改动，比如把两个功能拆成两个 commit，或者提交 bugfix 但不提交调试用的 print。

本机实测：同时改了 `baz.txt`（功能）和 `foo/bar.txt`（调试 print），只 add 前者：

```text
$ git add baz.txt
$ git status --short
M  baz.txt          # 左列：已暂存
 M foo/bar.txt      # 右列：已修改未暂存
$ git diff --stat           # 工作目录 vs 暂存区
 foo/bar.txt | 1 +
$ git diff --staged --stat  # 暂存区 vs 最新 commit
 baz.txt | 1 +
```

提交后用 `git restore foo/bar.txt` 丢掉调试 print。`git add -p` 能逐块（hunk）选择，同一个文件里的改动也能拆开提交。

| 想做的事 | 命令 |
|---|---|
| 取消暂存（保留修改） | `git restore --staged f`（旧写法 `git reset f`） |
| 丢弃工作目录的修改 | `git restore f`（不可恢复） |
| 临时收起所有修改 | `git stash`，之后 `git stash pop` |
| 不跟踪某些文件 | 写进 `.gitignore`（如 `.DS_Store`、`__pycache__/`、`.venv/`） |

```quiz
单选：`git status --short` 显示 `MM app.py`。这表示什么？
- [ ] `app.py` 被修改了两次，需要提交两次
- [x] `app.py` 有一部分改动已暂存，暂存之后又有新的改动没暂存
- [ ] `app.py` 发生了合并冲突
- [ ] `app.py` 被重命名了
> 左列是暂存区相对最新 commit 的状态，右列是工作目录相对暂存区的状态。两列都是 M，说明 `git add` 之后又改了文件。此时 `git commit` 只会提交暂存时的版本，后来的改动不在里面，这是新手常见的坑。
> 合并冲突显示为 `UU`；重命名显示为 `R`。
```

### 4. 基本命令

```bash
git init                         # 在当前目录建仓库（数据在 .git/）
git status                       # 当前分支、暂存区、工作目录状态
git add <file>                   # 放进暂存区
git commit -m "说明"             # 暂存区 → 新 commit
git log --all --graph --oneline  # 以图的形式看整个 DAG
git diff <rev> <file>            # 和某个版本比较
git show <rev>                   # 查看某个 commit 的说明和改动
git blame <file>                 # 每一行最后是哪个 commit 改的
git help <command>
```

`<rev>` 可以是 hash 前缀（如 `b37e7bf`）、分支名、tag、`HEAD~1`（HEAD 的父 commit）、`HEAD~3`。

### 5. 分支与合并

```bash
git branch                 # 列出分支
git branch feat            # 在 HEAD 处新建分支（不切换）
git switch feat            # 切换；git switch -c feat 是新建并切换
git merge feat             # 把 feat 合并进当前分支
```

merge 有两种结果：

- **fast-forward**：当前分支是目标分支的祖先，没有分叉，Git 只把分支 ref 往前移，不产生新 commit。
- **三方合并**：两边都有新提交。Git 找到共同祖先，比较两边各自的改动，生成一个有两个 parent 的 **merge commit**。

本机实测（官方练习的 recipe 例子）：`salty` 和 `sweet` 两个分支改了同一行 `1 cup sugar`。

```text
$ git merge salty
Fast-forward                    # main 没有新提交，直接前移
$ git merge sweet
CONFLICT (content): Merge conflict in recipe.txt
$ cat recipe.txt
2 eggs
<<<<<<< HEAD
1 cup salt                      # 当前分支（HEAD）的版本
=======
2 cups sugar                    # 被合并分支（sweet）的版本
>>>>>>> sweet
1 cup flour
```

解决：编辑文件到想要的内容、删掉三种标记 → `git add recipe.txt` → `git commit`（或 `git merge --continue`）。也可以 `git mergetool` 用图形工具。合并完成后：

```text
*   d13636d Merge branch 'sweet'
|\
| * 3f31053 sweet
* | 3dd49a6 salty
|/
* 8bf8d6f add recipe
```

`git merge --abort` 放弃这次合并，回到合并前。

### 6. rebase

`git rebase main` 把当前分支上独有的 commit **逐个重新应用**到 main 的最新 commit 之上，得到一条直线历史。因为 parent 变了，这些 commit 都是**新对象**、有新 hash（本机实测 `feature: notes` 从 `a18202c` 变成 `a962547`）：

```text
rebase 前                          rebase 后
* a18202c feature: notes           * a962547 feature: notes   ← 新 commit
| * 7946c05 main: servings         * 7946c05 main: servings
|/                                 * d13636d ...
* d13636d ...
```

| | merge | rebase |
|---|---|---|
| 历史 | 保留真实分叉，多一个 merge commit | 线性，好读 |
| 是否改写已有 commit | 否 | 是（生成新 hash） |
| 冲突 | 一次性解决 | 每个 commit 重放时可能各冲突一次，解决后 `git rebase --continue` |

规则：**不要 rebase 已经推送、别人可能基于它工作的分支**。你改写后旧 commit 在别人那里还在，双方历史分叉，只能强推，别人的工作会乱。只在自己本地、还没分享的分支上 rebase。

`git rebase -i HEAD~3` 交互式 rebase：可以合并（squash）、改说明、删除、重排最近 3 个 commit，用于提交 PR 前整理历史。

```quiz
多选：关于 merge 和 rebase，下面哪些说法正确？
- [x] rebase 后，被重放的 commit 有新的 hash
- [x] fast-forward merge 不产生新的 commit，只移动分支 ref
- [ ] rebase 会修改原来的 commit 对象，所以旧 hash 立刻失效
- [ ] 对已推送到共享远程的分支 rebase 是安全的，因为 Git 会自动同步给所有人
> commit 包含 parent 的 hash，rebase 换了 parent，所以只能新建 commit；旧 commit 对象不变，只是没有 ref 再指向它，reflog 里还能找到。fast-forward 时没有分叉，只需把 ref 往前移。
> 改写共享分支后，别人本地仍是旧 commit，推送会被拒绝，强推又会覆盖别人的提交，所以不安全。
```

### 7. 远程仓库

远程仓库就是另一份完整的 Git 仓库（GitHub、GitLab，或本机另一个目录）。本地会保存它分支的副本，叫**远程跟踪分支**，如 `origin/main`，它只在 fetch / push 时更新。

```bash
git clone <url>                    # 下载仓库，远程默认名 origin
git remote -v                      # 列出远程
git remote add origin <url>
git fetch                          # 下载远程的新对象，更新 origin/*；不动你的分支和文件
git pull                           # = git fetch + git merge（可配置成 rebase）
git push origin main               # 上传对象，并让远程的 main 指向你的 main
git push -u origin main            # 同时设置上游，之后直接 git push / git pull
git clone --depth=1 <url>          # 浅克隆，只取最新快照，快但没有历史
```

本机用一个本地 bare 仓库当 origin 实测：

```text
$ git push -u origin main
 * [new branch]      main -> main
branch 'main' set up to track 'origin/main'.
$ git commit -qam local && git status -sb
## main...origin/main [ahead 1]     # 本地比 origin/main 多 1 个 commit
```

push 被拒（`rejected ... fetch first`）表示远程有你没有的 commit：先 `git pull`（合并或 rebase）再 push。**Git 不等于 GitHub**：Git 是工具，GitHub 是托管服务，Pull Request 是 GitHub 的功能。

### 8. 撤销与进阶

| 场景 | 命令 |
|---|---|
| 改上一个 commit（内容或说明） | `git commit --amend` |
| 撤销已推送的 commit | `git revert <rev>`：新建一个反向 commit，不改写历史 |
| 把分支挪回某个 commit | `git reset --hard <rev>`：工作目录也被覆盖，未提交的修改丢失 |
| 找回「丢失」的 commit | `git reflog`：HEAD 移动的历史记录 |
| 二分查找引入 bug 的 commit | `git bisect start` → `bad` / `good` 逐步标记 |
| 同时检出多个分支到不同目录 | `git worktree add ../dir branch` |

推荐资源：Pro Git 第 1–5 章、Learn Git Branching（浏览器里的交互游戏）、Oh Shit, Git!?!（常见翻车的救法）。

---

## Lecture 6 - Packaging and Shipping Code

**交付**是把源代码变成别人不用复制你的环境也能运行的形式。交付物叫 **artifact**（wheel、二进制、容器镜像……），每种 artifact 都对运行环境有假设。课上用 Python 举例，概念适用于其他语言。

### 1. 依赖与虚拟环境

`import requests` 没装就报 `ModuleNotFoundError`。`pip install requests` 做了四件事：去 PyPI 查包 → 选出适合本平台的文件 → 解析**传递依赖**（requests 还依赖 `certifi`、`idna`、`urllib3` 等）→ 下载解压到 site-packages。

所有项目共用一个 Python 时，A 项目要 `numpy<2`、B 项目要 `numpy>=2` 就冲突了（**dependency hell**）。**虚拟环境**给每个项目一套独立的 site-packages。

本机实测（系统 `/usr/bin/python3` 3.9.6）：

```text
$ /usr/bin/python3 -m venv venv
$ which python3              # 激活前
/opt/miniconda3/bin/python3
$ source venv/bin/activate
$ which python3              # 激活后
.../venv/bin/python3
$ echo $VIRTUAL_ENV
.../venv
$ type deactivate
deactivate is a function
```

**激活只做一件事：把 `venv/bin` 插到 `PATH` 最前面**（再设 `VIRTUAL_ENV`、改提示符），于是 `python`、`pip` 先找到 venv 里的。`deactivate` 是 activate 定义的 shell 函数，负责恢复原来的 PATH。也可以不激活，直接 `venv/bin/python script.py`。新建的 venv 里只有 pip（Python 3.12 之前还附带 setuptools）。

不要往系统自带的 Python 里装包，系统工具可能依赖它。

**uv** 是用 Rust 写的 pip 替代品，接口兼容但快得多，课上强烈推荐：`uv pip install requests`；`uv venv --python 3.12 .venv` 还能指定 Python 版本（本机没有该版本时会自动下载）。

```quiz
单选：激活虚拟环境后，`which python` 指向 `venv/bin/python`。这是怎么做到的？
- [ ] activate 把系统 Python 临时重命名了
- [x] activate 把 `venv/bin` 加到 `PATH` 最前面，shell 先在那里找到 `python`
- [ ] activate 启动了一个新的 shell 进程
- [ ] venv 修改了 `/usr/bin/python` 的符号链接
> 这就是 Lecture 1 的 PATH 查找规则：从左往右，找到第一个就停。`deactivate` 把 PATH 改回去即可退出，所以 activate 必须用 `source` 在当前 shell 里执行。
> activate 不改系统文件，也不启动新 shell。
```

### 2. 打包：pyproject.toml 与 wheel

在 `greet.py` 所在目录 `import greet` 能用，`cd /tmp` 后就报 `ModuleNotFoundError: No module named 'greet'`（本机实测），因为 Python 只在当前目录、已安装的包和 `PYTHONPATH` 里找模块。打包就是把代码安装到一个固定位置。

现代 Python 项目用 `pyproject.toml` 描述（`setup.py`、`requirements.txt` 还能用，但不推荐）：

```toml
[project]
name = "greeting"
version = "0.1.0"
dependencies = ["typer>=0.9"]

[project.scripts]
greet = "greeting:cli"        # 安装后生成命令 greet，调用 greeting.py 里的 cli()

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"
```

`uv build` 生成两个文件：

- `greeting-0.1.0-py3-none-any.whl`：**wheel**，本质是 zip，内含代码和元数据（`.dist-info/METADATA` 记录名字、版本、依赖），安装时直接解压，不用执行任何构建。
- `greeting-0.1.0.tar.gz`：**sdist**（源码包），安装时要先构建。

wheel 文件名里的 tag 说明适用平台：`py3-none-any` 表示任意 Python 3、任意系统和架构；`cp312-cp312-macosx_14_0_arm64` 表示只适用 CPython 3.12、macOS 14+、Apple Silicon。含 C 扩展的包（numpy、torch）要为每个系统 × 架构 × Python 版本各发一个 wheel；找不到匹配的就退回 sdist 从源码编译，需要编译器而且慢。

### 3. 版本号与依赖范围

**语义化版本（SemVer）** `MAJOR.MINOR.PATCH`：

| 变化 | 含义 | 例 |
|---|---|---|
| PATCH | 向后兼容的 bug 修复 | 1.2.3 → 1.2.4 |
| MINOR | 向后兼容的新功能 | 1.2.3 → 1.3.0 |
| MAJOR | 不兼容的改动 | 1.2.3 → 2.0.0 |

1.0 之前的版本（0.x）约定较松，MINOR 变化也可能不兼容；`1.0.0-rc.1` 这种是预发布版本。现实中维护者也会在小版本里意外破坏兼容。**CalVer** 用日期当版本（Ubuntu 24.04），能看出新旧，但不表达兼容性。

Python 依赖写法（PEP 440）：`==2.32.3` 精确、`>=8.0` 下限、`>=1.24,<2.0` 区间、`~=` 兼容版本。`~=` 只放开最后一位，本机用 `packaging` 库实测：

```text
~=2.1.0 接受 ['2.1.0', '2.1.7']      拒绝 2.0.9、2.2.0   # 即 >=2.1.0, <2.2.0
~=2.1   接受 ['2.1.0', '2.9.1']      拒绝 2.0.9、3.0.0   # 即 >=2.1, <3.0
```

### 4. 可复现：锁文件

`pyproject.toml` 写的是**范围**，今天和下个月解析出来的具体版本可能不同。**锁文件**记录解析结果：每个包（含传递依赖）的确切版本、下载地址和 hash。`uv lock` 生成 `uv.lock`，`uv sync --locked` 按锁文件安装；`uv tree` 显示依赖树。

- **库**：`pyproject.toml` 用宽松范围，否则和使用者的其他依赖冲突；
- **应用**：提交锁文件，保证所有人、CI、生产环境装的完全一样。

不升级会积累安全漏洞，升级又可能出问题：用 CI 定期测试新版本、用 Dependabot 自动提醒更新；上线出事就回滚到上一个已知可用的版本。Nix、Bazel 更进一步，连编译器和系统库都固定（hermetic build）。

```quiz
单选：同事说「我这能跑」，你按同一个 `pyproject.toml`（写的是 `pandas>=2.0`）安装后却报错。最根本的修复是？
- [ ] 把 `>=2.0` 改成 `>=1.0`，放宽范围
- [x] 生成并提交锁文件（如 `uv.lock`），大家按锁文件安装同样的确切版本
- [ ] 让所有人都用系统 Python，不用虚拟环境
- [ ] 删掉依赖声明，让每个人自己装
> 范围约束在不同时间会解析出不同版本：同事几个月前装到 2.1，你今天装到更新的版本，行为可能不同。锁文件把解析结果固定下来，这对应用是标准做法。
> 放宽范围只会让结果更不确定；用系统 Python 会引入更多差异；删掉声明等于放弃可复现。
```

### 5. 容器与 Docker

有些依赖不归语言的包管理器管：系统库（OpenSSL、libpq）、编译器、GPU 驱动。**虚拟机**模拟整台电脑、有自己的内核，隔离彻底但重；**容器**把应用和它的文件系统、依赖打包，但**共享宿主机内核**，启动快、开销小，隔离比 VM 弱。

- **镜像（image）** 是只读模板，**容器（container）** 是镜像运行起来的实例，一个镜像可以起多个容器。`docker run -it python:3.12 python` 在容器里开一个 Python REPL，退出即停止。
- **层（layer）**：Dockerfile 里每条 `FROM` / `RUN` / `COPY` 生成一层并缓存。某一层变了，它和之后所有层都要重建。所以**先复制依赖清单装依赖，再复制源代码**，改代码时依赖层能复用缓存：

```dockerfile
FROM python:3.12-slim                       # slim 比完整镜像小很多
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libpq-dev \
    && rm -rf /var/lib/apt/lists/*          # 合成一层，并清掉包缓存
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project   # 依赖层：只要锁文件不变就命中缓存
COPY . .
RUN uv sync --locked --no-dev
```

常见坑：用完整镜像、每个命令单独一层、不固定版本、以 root 运行、把密钥 `COPY` 进镜像（后面的层删掉也还留在之前的层里）。

macOS 注意：Docker Desktop 在 macOS 上其实跑在一个 Linux 虚拟机里，有额外开销；镜像是分架构的，Apple Silicon 是 `linux/arm64`，运行 `linux/amd64` 镜像要靠模拟，明显更慢。

```quiz
单选：Dockerfile 先 `COPY . .` 再 `RUN pip install -r requirements.txt`。每改一行业务代码，重新 build 都要重装所有依赖。原因是？
- [ ] Docker 不支持缓存 pip 安装
- [x] `COPY . .` 这一层因为代码变化而失效，它之后的所有层（包括安装依赖）都必须重建
- [ ] `requirements.txt` 每次 build 都会被 Docker 修改
- [ ] 必须用 `--no-cache` 才能缓存
> 层缓存是按顺序的：某层输入变了，后面全部作废。把 `COPY requirements.txt` 和安装依赖放在 `COPY . .` 之前，只改代码时依赖层就能命中缓存。
> Docker 会缓存任何 `RUN` 层；`--no-cache` 的作用正好相反，是禁用缓存。
```

### 6. 配置、服务编排与发布

- **配置与代码分离**：同一份代码靠配置部署到开发、测试、生产环境。常用环境变量读取：`os.environ.get("DATABASE_URL", "sqlite:///local.db")` 带默认值，`os.environ["API_KEY"]` 缺失时直接报错。复杂配置放 YAML / TOML 文件。**密钥不进版本库**。
- **Docker Compose**：一个 `docker-compose.yml` 声明多个服务（如 web + Redis），`docker compose up` 一起启动；容器之间用服务名当主机名互访（`redis://cache:6379`）。缓存、数据库用成熟的 Redis / PostgreSQL，别自己写。
- **systemd**（Linux）：开机自启、崩溃自动重启，`systemctl start|stop|status myapp`。多机、高可用才需要 Kubernetes，小项目用它是杀鸡用牛刀。
- **发布**：GitHub Releases 给 tag 附上二进制；`pip install git+https://github.com/psf/requests.git@v2.32.3` 直接从仓库装；`uv publish` 上传到 PyPI（练习先用 TestPyPI）。其他中心仓库：crates.io、npm、Docker Hub、Homebrew。Go 没有中心仓库，直接从源码仓库地址拉取。静态网站可以免费放 GitHub Pages。

---

## Lecture 7 - Agentic Coding

**coding agent** 是带工具的对话式 AI：能读写文件、搜索网页、运行 shell 命令，自主完成多步骤任务。形态有 IDE 内置和独立 CLI（Claude Code、Codex、开源的 opencode）。

### 1. agent 是怎么工作的

- **LLM** 对「给定 prompt，后续文本」的概率分布建模，推理就是从中采样。每个模型有固定的 **context window**：输入 + 输出的最大总长度。
- **多轮对话**：模型没有记忆。每次你发新消息，客户端把**整段历史**重新发给模型，一轮一次推理。
- **工具调用**：模型输出一段特定格式的「我要调用工具 X，参数 Y」，harness（agent 程序）真的去执行，把结果拼回 prompt，再推理一次。一个任务往往循环几十次：读文件 → 改代码 → 跑测试 → 看报错 → 再改。核心循环大约 200 行代码就能实现。

```
用户任务 → [模型推理 → 工具调用 → 执行 → 结果拼回上下文] 循环 → 完成
```

典型例子：让 agent「把这个脚本改成用 argparse 的命令行程序，加类型标注并通过类型检查」。它会读文件、编辑、运行 `mypy`，失败就根据报错再改。默认每次调用有风险的工具都要你确认；方向不对可以随时打断、纠正（例如它跑 `python -m mypy` 而你装的是命令行 `mypy`）。合适的心智模型：你是带实习生的经理，它干细活，你给方向、查结果。

```quiz
单选：和 agent 聊了很久后，它开始忘记早先约定的规则、回答质量下降。最可能的原因是？
- [ ] 模型在对话中「学累了」，需要休息
- [x] 历史越来越长，接近或超出 context window，早期内容被压缩或挤掉，长上下文本身也会降低效果
- [ ] 服务器把你的账号降级了
- [ ] 模型每轮都在用你的对话重新训练
> 每轮推理都要把全部历史塞进 context window。历史太长时工具会自动压缩（compaction，把前面的对话总结成摘要），细节会丢；即使没超限，上下文过长也会让模型更难抓住重点。对策是新任务开新对话、把长期规则写进 `AGENTS.md`。
> 推理时模型参数不变，不存在边聊边训练。
```

### 2. 隐私

即使 harness 在本地跑，推理通常在云端：你的代码、文件内容、命令输出都会发给服务商，有些配置下相当于把整个仓库交出去。开源模型可以本地部署，但最强的开源模型需要的硬件大多数人没有。处理公司代码前先看团队规定。

### 3. 适合交给 agent 的任务

| 任务 | 要点 |
|---|---|
| 实现功能 | 需求写到足以引导方向，但别细到你自己把活干完；TDD 很有效：先写（或让它写）测试，你审核测试，再让它实现 |
| 修错误 | 把编译器、linter、测试的报错交给它；最好让它**自己能运行**检查命令，形成反馈循环 |
| 重构 | 从改名到把功能抽成模块 |
| 代码审查 | 审查未提交的改动，或给 PR 链接（需要 web fetch 或 `gh`） |
| 读陌生代码库 | 问「这个功能在哪实现」「请求是怎么流转的」 |
| 当 shell 用 | 「找出 30 天没改过的文件」「把所有 JPEG 缩小一半」，它会选 `find`、`mogrify` 等工具 |
| vibe coding | 完全不手写代码做小应用 |

### 4. 上下文管理与配置

context 有限，而且**给多了反而变差**：只给它需要的。

- **清空**：不相关的新任务开新对话。
- **回退**：走错方向时撤回几步，比追加一条纠正消息干净。
- **压缩（compaction）**：历史太长时自动把前面的对话总结成摘要。
- **`AGENTS.md`**（Claude Code 用 `CLAUDE.md`）：放在仓库根目录，每次会话开始**全文加载**。写反复要说的事：怎么跑测试、改完要跑类型检查、代码风格、文档链接。Claude Code 的 `/init` 能生成初稿。
- **skills**：只把技能的名字和描述放进上下文，需要时才加载全文，适合内容多但不常用的流程。
- **subagent**：主 agent 派出的子 agent，有自己独立的上下文，做完只把结论交回。例：网页调研（子 agent 读十几个页面，主上下文只收到答案），或「对上次提交后改过的 Python 文件跑 mypy 和 ruff」的检查器。
- **MCP（Model Context Protocol）**：把外部系统接给 agent 的开放协议，例如接 Notion 让 agent 读需求文档。
- **`llms.txt`**：网站给 LLM 准备的纯文本文档，比 HTML 省 token。
- **并行 agent**：同一任务跑多个挑最好的结果，或不同任务分给不同 agent；用 `git worktree` 给每个 agent 一个独立工作目录，互不干扰。

```quiz
多选：下面哪些内容适合写进 `AGENTS.md` / `CLAUDE.md`？
- [x] 运行测试的命令，例如 `pytest tests/ -q`
- [x] 「改完 Python 文件后运行类型检查」这类每次都要遵守的规则
- [ ] 一份 300 页的框架完整文档
- [ ] 本次会话临时要修的某个 bug 的详细描述
> 这个文件每次会话都全文加载，所以只放长期有效、经常用到的指令。
> 大篇幅、偶尔才用的资料应该做成 skill 或给链接，否则每次都占满上下文；一次性的任务直接在对话里说。
```

### 5. 风险与边界

- agent 是概率性的下一个 token 预测器，会犯错、会自信地误导。所有输出都要检查正确性和安全性；验证代码有时比写代码还难，关键代码自己写。
- 警惕「调试螺旋」：它反复改同一处、越改越乱时，停下来自己读代码或换思路。
- 很多 agent 有「跳过所有确认」模式（如 Claude Code 的 `--dangerously-skip-permissions`）。直接在本机开等于让它可以执行任意命令，只应在隔离的 VM / 容器（如 devcontainer）里用。
- 过度依赖会让理解停在表面；计算思维仍然是自己的。

```quiz
单选：想让 agent 全自动运行、不再逐个确认命令。最安全的做法是？
- [ ] 在自己的主力电脑上直接打开跳过确认的模式，反正可以随时打断
- [x] 在隔离的容器或虚拟机里运行它，只挂载需要的项目目录
- [ ] 在 `AGENTS.md` 里写「不要执行危险命令」，就可以放心跳过确认
- [ ] 只在晚上无人值守时运行，减少被打断
> 跳过确认后，模型的任何错误（或被网页、文件里的恶意指令诱导）都会直接以你的权限执行。隔离环境把可能的破坏限制在容器内。
> 打断依赖你恰好在看；`AGENTS.md` 里的文字只是建议，模型不保证遵守，不是安全边界；无人值守只会让问题更晚被发现。
```

---

## Lecture 8 - Beyond the Code

好的工程不只是写出能跑的代码，还包括写出别人看得懂、能维护的代码，以及在团队和开源社区里有效沟通。

### 1. 为没有上下文的读者写

读者是未来的同事、维护者，或几个月后的你自己。代码本身说明了**做了什么（what）**，最容易丢的是**为什么（why）**。

**注释**：多数注释没用（`i += 1  # i 加一`）。值得写的几类：

| 类型 | 例子 |
|---|---|
| 有上下文的 TODO | 「TODO：这里是 O(n²)，n<1000 时无所谓；用户超过 1 万要建索引」，而不是「TODO: optimize」 |
| 参考来源 | 算法出自哪篇论文、代码改编自哪里（用永久链接），以及和原版哪里不同 |
| 正确性论证 | 为什么这段不直观的代码是对的 |
| 踩坑记录 | 花了很久才查出来的问题，写下原因，免得别人再踩 |
| 常数的来由 | `TIMEOUT = 30` 为什么是 30；如果是随便定的，就写「随便定的」 |
| 承重的选择 | 「这里必须用有序集合，下游依赖迭代顺序」 |
| 为什么不 | 「没用 X 方法，因为……」，防止别人「优化」出 bug |

**README** 按漏斗结构回答四个问题：这是什么 → 为什么值得用 → 怎么用 → 怎么装。顶部一句话 + 演示，越往下越详细；用法放在安装之前。

**commit message**：「fixed bug」对 `git blame` 毫无帮助。复杂改动按 **Problem → Solution → Implications** 写：

```
修复导出时偶发的空文件

Problem: 导出线程和清理线程同时访问临时目录，清理线程可能在写完前删掉文件。
Solution: 导出完成前持有目录锁；清理线程跳过被锁的目录。
Implications: 导出期间清理会延后；锁超时设为 60s，超过说明导出卡死。
考虑过改用唯一文件名，但旧版客户端依赖固定文件名，所以没用。
```

详细程度和改动复杂度成正比：改错字一行标题就够，竞态修复值得写几段。让 LLM 根据 diff 写说明，得到的基本只有 what；更好的做法是在做这个改动的同一个会话里写（对话里有上下文），或要求它聚焦 why、缺信息时问你。

**拆分 commit**：用 `git add -p` 让每个 commit 只做一件可独立审查的事；重构、新功能、无关的 bug 修复不要混在一起。这样历史清晰，`git bisect` 也能精确定位。

```quiz
单选：下面哪条注释最有价值？
- [ ] `# 遍历列表` 写在 `for x in items:` 上面
- [ ] `# TODO: optimize`
- [x] `# 用 sorted 而不是 set：下游按顺序生成 diff，顺序变了会产生大量无意义改动`
- [ ] `# 作者：张三，2026-01-01`
> 第三条记录了一个「承重的选择」和背后的原因，删掉它，下一个人很可能为了性能改成 `set` 而引入问题。
> 第一条重复了代码本身；没有上下文的 TODO 不告诉读者代价和时机；作者和日期 `git blame` 里都有。
```

### 2. 协作：提 issue、提 PR、做 review

开源项目里用户远多于贡献者，贡献者远多于维护者，**维护者的时间最稀缺**，贡献要信噪比高。

- **好的 bug 报告**：环境（系统、版本、配置）、期望行为 vs 实际行为、精确的复现步骤、已经尝试过什么。先搜已有 issue，有就补充信息，不要重复开。
- **最小可复现示例（MRE）**：删掉一切无关代码，直到再删就不复现。这既省维护者时间，也常常让你自己发现原因。
- 跟进：两周后礼貌问一次可以；每天催、回复「+1 / me too」、贴一大段终端输出不加分析，都是负贡献。
- 先读 `CONTRIBUTING.md`，从文档、错别字这类小改动开始熟悉流程。安全漏洞先私下报告（看有没有 `SECURITY.md`），不要公开发 issue。
- 贡献会受项目许可证约束；GPL 这类 copyleft 许可证可能影响雇主，选许可证可参考 choosealicense.com。
- **PR**：只包含一件事，无关改动会被打回；说明为什么改、为什么这样改、哪里需要重点看；大 PR 要保持 commit 整洁，方便逐个审查。AI 生成的代码，你必须理解并能解释才能提交。维护者对项目长期负责，可能拒绝不符合方向的好意改动。
- **做 review**：针对代码不针对人；意见可执行（「把这些全局变量换成一个配置 dataclass」）；多提问（「X 为空时会怎样？」）；说明理由；区分「必须改」和「个人偏好」；也指出写得好的地方。AI 适合做第一遍审查，但它不了解业务需求，也会自信地出错。
- 收到批评时记住：你的代码不等于你。

### 3. 提问与 AI 礼仪

- 好问题：先说出你目前的理解，问「我理解得对吗」；尽量问能用是 / 否回答的具体问题（「LEFT JOIN 会保留右表没匹配上的行吗？」而不是「JOIN 怎么用？」）；不懂就说不懂；回答不完整就追问；先自己查过。这些原则对问 LLM 同样适用。
- AI 贡献要**披露**，并说清楚哪部分：「全部 vibe coding」和「后端我写的，前端样式让 LLM 做的」差别很大。遵守团队和项目的规定（有的公司出于合规禁止使用）。
- 学习时让 AI 做大部分工作，学到的可能只是怎么写 prompt。面试能不能用 AI，不确定就问；禁止使用工具的考核里偷偷用，被发现后果严重。

```quiz
多选：给一个开源项目报 bug，下面哪些做法能提高被处理的概率？
- [x] 写清楚操作系统、软件版本，以及期望结果和实际结果
- [x] 附上一个删掉无关代码后仍能复现问题的最小例子
- [ ] 在已有的同类 issue 下回复「我也遇到了」
- [ ] 每天在 issue 下提醒维护者尽快处理
> 环境信息和最小复现让维护者能立刻动手排查，省掉来回追问。
> 「我也遇到了」不带新信息，只会给所有订阅者发通知；频繁催促消耗本来就稀缺的维护者时间。要补充，就补充新的环境或复现条件。
```

---

## Lecture 9 - Code Quality

本讲覆盖格式化、lint、测试、pre-commit hook、CI、命令运行器，外加正则表达式。工具有语言专属的（Python 的 Ruff），也有多语言的（Prettier），思路通用。

### 1. 格式化（formatter）

自动统一表层风格：引号、运算符两边的空格、import 排序、过长的行。好处是全队风格一致，review 不再争论空格（bikeshedding）。Black、gofmt 几乎不给配置项，正是为了消除争论；Prettier 可配置，配置文件要提交进仓库。编辑器里设成保存时自动格式化；`.editorconfig` 统一缩进等基础设置。

本机实测 `ruff format`：

```python
# 格式化前
import os, sys
def check(a,b):
    if a:
        if b:
            return 'both'
    return None
```

```python
# ruff format 之后：加空格、统一双引号、函数前空两行
import os, sys


def check(a, b):
    if a:
        if b:
            return "both"
    return None
```

格式化器只改样子，不改语义：`import os, sys` 这种「代码问题」它不管，那是 linter 的事。

### 2. Lint（静态分析）

linter 不运行代码，分析源码找反模式和潜在 bug，比格式化深一层。同一段代码 `ruff check`（本机实测）：

```text
E401   Multiple imports on one line
F401   `os` imported but unused
F401   `sys` imported but unused
SIM102 Use a single `if` statement instead of nested `if` statements
```

- 规则可以按项目选择启用；误报时可以按行（Ruff 用 `# noqa: SIM102`）或按文件关闭。
- 好的 linter 文档会说明每条规则查什么、为什么有问题、该怎么改。输出里带 `[*]` 的规则支持 `ruff check --fix` 自动修。
- **semgrep**：在语法树（AST）层面匹配的「语义 grep」，写自定义规则很容易。例：找出危险的 `shell=True`（可能导致 shell 注入）：`semgrep -l python -e "subprocess.Popen(..., shell=True, ...)"`。

用正则 grep 做同样的事很脆弱。本机实测：`grep -E 'Popen\(.*, shell=True'` 能匹配 `Popen(cmd, shell=True)`，却漏掉了 `Popen(cmd,shell = True)`，因为空格不同。semgrep 匹配的是语法结构，不受空格、换行、参数顺序影响。

```quiz
单选：项目已经用 `ruff format` 统一了格式，还需要 `ruff check` 吗？
- [ ] 不需要，格式化后代码就没问题了
- [x] 需要，格式化只改排版，未使用的 import、可疑的逻辑结构这类问题要靠 linter 发现
- [ ] 不需要，`ruff check` 只是 `ruff format` 的别名
- [ ] 需要，但只在没有测试的项目里才需要
> 上面的实测里，格式化后 `import os, sys` 原样保留，`os`、`sys` 未使用、嵌套 if 这些问题都是 `ruff check` 报出来的。格式化保证语义不变，所以它不会删代码。
> 两者是不同的子命令；lint 和测试互补，不是替代关系。
```

### 3. 测试

| 粒度 | 测什么 |
|---|---|
| 单元测试 | 单个函数 |
| 集成测试 | 多个模块 / 服务之间的配合 |
| 功能测试（端到端） | 完整的用户场景 |

- **TDD**：先写测试再实现。**回归测试**：修 bug 时补一个能复现它的测试，防止再犯。**性质测试**（property-based，Python 的 Hypothesis）：自动生成大量输入，检查不变式，如「排序后长度不变且有序」。
- **mock**：测试时用替身替换数据库、网络 API 等外部依赖，让测试快且确定。
- **覆盖率**：测试执行到了哪些行（Python 用 `coverage run -m pytest` 后 `coverage html` 看逐行报告）。覆盖率只说明「跑到了」，不说明「检查了」：一行被执行但没有任何断言，也算覆盖。关注测试质量，不追数字。

```python
# 示例：pytest 单元测试 + 回归测试（文件名 test_*.py，函数名 test_*）
from stats import average

def test_average_basic():
    assert average([2, 4, 6]) == 4

def test_average_single():          # 回归：曾经在只有一个元素时出错
    assert average([5]) == 5
```

### 4. pre-commit hook 与 CI

- **Git hook**：Git 在特定时机自动运行的脚本（`.git/hooks/pre-commit` 在每次提交前运行，返回非 0 就阻止提交）。`pre-commit` 框架用 `.pre-commit-config.yaml` 管理这些 hook，`pre-commit install` 后每次提交自动跑格式化和 lint。
- **CI（持续集成）**：每次 push、每个 PR、或定时，在干净的机器上自动跑检查。push 时检查保护主分支；PR 时检查拦住贡献者的问题；**定时**检查发现「依赖发了个号称兼容的新版本，结果把我们搞坏了」。**矩阵构建**在多个系统 × 多个语言版本上同时跑测试。CI 里工具用「只检查」模式（如 `ruff format --check`），发现问题就让构建失败，而不是悄悄改文件。

最小的 GitHub Actions 配置（`.github/workflows/ci.yml`）：

```yaml
name: ci
on: [push, pull_request]
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - run: uv sync --locked
      - run: uv run ruff format --check .
      - run: uv run ruff check .
      - run: uv run pytest -q
```

- **CD（持续部署）**：CI 通过后自动部署，比如课程网站每次 push 后自动发布到 GitHub Pages；也可以自动构建二进制或 Docker 镜像。README 顶部的状态徽章显示构建是否通过。
- 不知道怎么配？去看同类优秀开源项目的 `pyproject.toml`、`.github/workflows/`、`DEVELOPMENT.md`。

```quiz
单选：已经有 pre-commit hook 在本地跑 lint 了，为什么还要 CI？
- [ ] CI 只是 pre-commit 的备份，两者完全重复
- [x] hook 可以被跳过或没安装，且只在你的机器上跑；CI 在统一的干净环境里对每次 push / PR 都强制检查，还能跑多平台和定时任务
- [ ] pre-commit hook 只能检查格式，不能跑 lint
- [ ] CI 会自动修复代码，hook 不会
> hook 装在各人本地（`git commit --no-verify` 就能跳过，新人可能根本没装），环境也因人而异。CI 是团队共享的最后一道关，还能跑本地太慢的测试、矩阵构建和定时检查。
> hook 可以跑任何命令；CI 通常用只检查模式，失败就报错，不会替你改代码。
```

### 5. 命令运行器

`uv run ruff check --fix` 这种长命令，用 `just` 写成短的配方（recipe），放在仓库根目录的 `justfile`：

```make
lint:
    uv run ruff check --fix
format:
    uv run ruff format
test:
    uv run pytest -q
```

之后 `just lint`、`just test`。同类机制：Node 的 `package.json` 里的 `scripts`、Hatch 在 `pyproject.toml` 里的 scripts、传统的 `Makefile`。好处是命令本身成为文档，新人和 agent 都知道该跑什么。

### 6. 正则表达式

正则是描述「一组字符串」的小语言，用于代码搜索（`rg "import .* as .*"`）、选择测试（`pytest -k` 用的是关键字表达式，`go test -run` 用的是正则）、编辑器查找替换、程序里的匹配和解析。以下用 Python `re` 语法。

| 写法 | 含义 |
|---|---|
| `.` | 任意一个字符 |
| `[abc]` / `[^abc]` / `[a-f]` | 集合中一个 / 不在集合中 / 范围 |
| `a\|b` | a 或 b |
| `\d` `\w` `\s` `\b` | 数字 / 单词字符 / 空白 / 单词边界 |
| `?` `*` `+` `{N}` | 0 或 1 次 / 0 次以上 / 1 次以上 / 恰好 N 次 |
| `(...)` | 分组并捕获 |
| `^` `$` | 行首 / 行尾 |
| `\.` | 字面的点（特殊字符要转义） |

本机实测：

```python
>>> re.match(r"\d{4}-(\d{2})-\d{2}", "2026-01-14").group(1)
'01'                                   # 捕获组取出月份
>>> bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", "2026-01-99"))
True                                   # 只检查形状，不检查日期是否合法
>>> s = '{"name": "Alyssa P. Hacker", "college": "MIT"}'
>>> re.search(r'"name": "(.*)"', s).group(1)
'Alyssa P. Hacker", "college": "MIT'   # 贪婪：* 尽量多吃，一直吃到最后一个引号
>>> re.search(r'"name": "(.*?)"', s).group(1)
'Alyssa P. Hacker'                     # 非贪婪 *?：尽量少吃
```

- 替换时引用捕获组：VS Code 用 `$1`，Vim 和 sed 用 `\1`。例：把 Markdown 的 `-` 列表符换成 `*`，又不动其他连字符，只匹配行首（可带缩进）：`sed -E 's/^([[:space:]]*)- /\1* /'`（本机实测，`well-known` 里的连字符不受影响）。
- **能力边界**：标准正则只能描述正则语言，无法匹配「任意深度的括号配对」这类结构，所以不要用正则解析 HTML 或 JSON，用真正的解析器（`json.loads`、HTML parser）。lookahead、反向引用这些扩展也改变不了这一点。
- 不同工具方言不同：`grep` 默认是基础正则（`+`、`|` 要加 `-E`）；macOS 的 BSD `sed -E` 不认 `\d`（本机实测不报错、静默不匹配），要写 `[0-9]` 或 `[[:digit:]]`。调试正则用 regex101.com。

```quiz
单选：用 `"name": "(.*)"` 从一行 JSON 里提取 name，结果把后面的字段也带出来了。最直接的修正是？
- [ ] 把 `.*` 改成 `.+`
- [x] 把 `.*` 改成非贪婪的 `.*?`，让它在遇到第一个引号时停下
- [ ] 在正则末尾加 `$`
- [ ] 把双引号改成单引号
> `*` 是贪婪的，会尽量多匹配，再回溯到**最后一个**能让整体匹配成功的引号；`*?` 尽量少匹配，在第一个引号处就停。另一种写法是 `[^"]*`，明确「不含引号的字符」。根本上，解析 JSON 应该用 `json.loads`。
> `.+` 同样贪婪；加 `$` 会让它更确定地吃到行尾；JSON 的字符串只能用双引号。
```

---

## 练习

官方 exercises 没有答案，建议配合 LLM 边做边问。下面是各讲重点题的中文概述。

**Lecture 1（共 17 题）**
- 读懂 `ls -l` 前 10 个字符（文件类型 + 三组 rwx 权限），用 `chmod +x` 让脚本可执行
- glob（`*.txt`、`file?.txt`、`{a,b,c}.txt`）、三种引号的区别
- stdin / stdout / stderr 的重定向，`$?`、`&&`、`||`
- 解释为什么 `cd` 必须是 builtin
- 用 `xargs`、`curl`、`jq`、`awk` 做小任务
- 拆解课上的 SSH 日志 pipeline，再统计自己最常用的 shell 命令（zsh：`history 1 | awk '{print $2}' | sort | uniq -c | sort -n | tail`）

**Lecture 2**
- `touch -- -myfile` 后试着不用 `--` 删掉它；用 `man ls` 拼出「含隐藏文件、人类可读大小、按时间排序、彩色」的 `ls`（macOS：`ls -laht -G`；GNU：`ls -laht --color=auto`）
- `diff <(printenv | sort) <(export | sort)`，解释两者为什么不同
- 写 `marco` / `polo` 两个函数：一个记住当前目录，一个跳回去（用 `source` 加载）
- 反复运行一个 1% 概率失败的脚本直到失败，捕获 stdout / stderr 并统计运行次数
- `Ctrl-Z` 暂停 `sleep 10000`、`bg` 继续、`pgrep` / `pkill` 按名字找和杀；写 `pidwait` 函数，用 `kill -0 PID` 判断进程是否还在
- 建 dotfiles 仓库 + 安装脚本，在新虚拟机上测试
- SSH：生成 ed25519 密钥、写 `~/.ssh/config`、`ssh-copy-id`、用 `LocalForward` 访问 VM 里的 `python -m http.server`、在 `sshd_config` 里禁用密码登录和 root 登录

**Lecture 3**
- 在所有工具里打开 Vim 模式坚持一个月；做一道 VimGolf
- 给自己的项目配好 language server，确认能跳转进依赖库的定义；装一个有用的扩展

**Lecture 4**
- 用调试器找出讲义中归并排序伪代码的 bug（输入 `[3, 1, 4, 1, 5, 9, 2, 6]`）
- Linux：用 rr 录制一个结构体数组越界写的程序，对被写坏的字段设 watchpoint 后 `reverse-continue` 找到元凶
- 用 ASan 找 use-after-free；用 `strace` / `dtruss` 看 `ls -l` 调用了哪些系统调用
- `perf stat`、`perf record` + 火焰图分析一个调用 `sin` / `cos` 的慢程序；用 `hyperfine` 比较 `find` 与 `fd`
- `taskset --cpu-list 0,2 stress -c 3` 时 `stress` 为什么用不满 3 个 CPU（Linux）；找出占用 4444 端口的进程并杀掉

**Lecture 5**
- 用 Learn Git Branching 入门，每个命令都对应到数据模型
- 克隆课程仓库：画出历史图、找出最后修改 `README.md` 的人、用 `git blame` + `git show` 找到 `_config.yml` 中 `collections:` 一行的修改说明
- 从**整个历史**中彻底删除一个敏感文件
- 体验 `git stash`；配置 `git graph` 别名；用 `core.excludesfile` 配全局 gitignore（加 `.DS_Store`）
- 按 salty / sweet 步骤制造并解决一次合并冲突（Lecture 5 第 5 节即该练习的实测过程）

**Lecture 6**
- 激活 venv 前后各存一份 `printenv`，`diff` 找出变化，解释 PATH 为何让 venv 优先、`deactivate` 做了什么
- 写一个带 `pyproject.toml` 的包，装进 venv，`uv lock` 后阅读 `uv.lock`
- 写 Dockerfile + `docker-compose.yml`，让应用和 Redis 一起跑；把包发到 TestPyPI、镜像推到 ghcr.io；用 GitHub Pages 建站

**Lecture 7**
- 同一个小任务分别用手写、AI 补全、inline chat、agent 完成，对比体验
- 用 agent 读懂一个陌生代码库；不手写代码做一个小应用
- 给自己的 agent 写 `AGENTS.md`、一个 skill、一个 subagent，想清楚各自适用场景
- 让 agent 完成 Lecture 9 的 Markdown 列表符替换练习：观察它是否直接改文件，再引导它改用命令行工具
- 在容器或 VM 里安全地配置「跳过确认」模式

**Lecture 8**
- 在 Redis 或 curl 源码里找有用的 TODO、外部文档引用、「为什么不」注释、踩坑记录
- 在一个开源项目的 `git log` 里找一条好的和一条差的 commit message，用 Problem → Solution → Implications 重写差的那条
- 比较三个千星项目的 README；评估一个 good first issue 的信息是否充分；为遇到的 bug 做最小复现
- 读一个有实质 review 的已合并 PR；对比 Stack Overflow 上高赞和被关闭的问题

**Lecture 9**
- 给项目配 formatter、linter、pre-commit；让 agent 修 lint 错误（确保它能自己运行 linter），并仔细审查改动
- 写单元测试，生成 HTML 覆盖率报告，手写测试提高覆盖率，再评估 AI 写的测试质量
- 配置每次 push 运行的 CI，故意引入 lint 错误确认 CI 失败
- 对比正则 grep 与 semgrep 查找 `shell=True`；在编辑器里只替换 Markdown 列表符的 `-`
- 写正则提取 JSON 中的 name（处理贪婪、转义引号），再改用 `json` 模块写一个从 stdin 读 JSON 的命令行程序
