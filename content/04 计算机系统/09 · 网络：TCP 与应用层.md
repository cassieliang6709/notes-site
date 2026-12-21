---
title: 在会丢包和乱序的网络上，TCP 怎么做到既可靠又不把链路堵死？
aliases: [网络：TCP 与应用层]
description: 从编号确认、滑动窗口到拥塞控制，再到 HTTP 与 TLS
tags: [计算机网络, TCP, UDP, 拥塞控制, socket, HTTP, TLS]
source: Stanford CS144, Computer Networking A Top-Down Approach (Kurose & Ross), RFC 9293 / 5681 / 9110 / 8446 / 6455, Jacobson 1988
updated: 2026-12-21
---

TL;DR：TCP 给每个字节编号，对方收到就回确认，没收到就重发，在会丢包的网络上拼出一条可靠的数据流；发送方再根据丢包情况自己调节速度，避免把中间的路由器挤爆。

1. 网络只负责尽力把包送出去，包可能丢、重复或后发先至。TCP 允许一批数据同时在路上，这批数据的上限叫窗口，所以吞吐不会超过窗口大小除以一个来回的时间。
2. 所有发送方都大量重传，会让路由器的队列越塞越满。TCP 从很小的窗口起步，每个来回翻倍，一丢包就砍半再缓慢增加，这套规则叫拥塞控制，共用一条链路的连接会因此分到相近的带宽。
3. TCP 只保证字节有序，不保留消息边界，所以 HTTP 这类上层协议要自己规定一条消息在哪里结束。HTTP 的几次升级，都是在减少建立连接的来回次数，并避免一个丢包拖住所有请求。
4. 数据在网络上是明文，TLS 先让双方用临时密钥算出同一个密码，再用证书证明对面确实是目标网站，之后所有内容都用这个密码加密。

> 前置：[[08 · 网络：从链路到 IP|网络：从链路到 IP]]、[[07 · 文件系统与 IO|文件系统与 IO]]（文件描述符）

## 尽力而为

1970 年代的 ARPANET 跑在电话线和无线电链路上，丢包、损坏和乱序是日常。1974 年 Vint Cerf 和 Bob Kahn 的方案是让中间的网络只管尽力转发，可靠性交给两端的主机。1984 年 Saltzer、Reed 和 Clark 把这个取舍总结成端到端原则：只有通信两端才知道数据是否完整，检查和重传就该放在两端。

1981 年的 RFC 793 把这套做法定型成 TCP。今天你用 `scp` 拷一个 10 GB 的模型权重，最后的校验和一个比特都不会错，靠的就是两端操作系统在不可靠的 IP 之上搭出的这层可靠性。

## 端口与 socket

IP 把包送到了机器，可机器上同时跑着浏览器、ssh、数据库，包该交给谁？传输层在头部加了 16 位的**端口号**。

一条连接由**五元组**唯一确定：协议、源 IP、源端口、目的 IP、目的端口。服务器的端口通常是约定好的（HTTPS 443、SSH 22、DNS 53），客户端的端口由操作系统临时分配。

程序通过 **socket** 使用传输层。在 Unix 里 socket 就是一个文件描述符，`send` 和 `recv` 跟读写文件几乎一样。

1. 服务器：`socket → bind → listen → accept`，`accept` 每接到一个连接就返回一个新的描述符。
2. 客户端：`socket → connect`。

传输层有两个主流选择。**UDP** 几乎什么都不加：端口、长度、校验和，一共 8 字节头，发出去就不管了。**TCP** 提供可靠、有序的**字节流**，这个词有具体后果，下面的代码在本机回环地址上实际运行：

```python
import socket, threading, time
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen()
port = srv.getsockname()[1]
def server():
    conn, addr = srv.accept()
    time.sleep(0.2)                 # 让客户端的两次 send 都先到达内核缓冲区
    print("server recv:", conn.recv(1024))
    conn.sendall(b"ok"); conn.close()
t = threading.Thread(target=server); t.start()
c = socket.create_connection(("127.0.0.1", port))
c.send(b"hello "); c.send(b"world")
print("client got:", c.recv(1024)); c.close(); t.join()

u1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u1.bind(("127.0.0.1", 0))
u2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
u2.sendto(b"hello ", u1.getsockname()); u2.sendto(b"world", u1.getsockname())
time.sleep(0.1)
print("udp recv:", u1.recvfrom(1024)[0], u1.recvfrom(1024)[0])
```

```text
server recv: b'hello world'
client got: b'ok'
udp recv: b'hello ' b'world'
```

TCP 这边客户端 `send` 了两次，服务器一次 `recv` 就拿到拼在一起的 `hello world`。TCP 不保留消息边界，只保证字节的顺序。

UDP 相反，每次 `sendto` 是一个独立的数据报，接收方一次 `recvfrom` 拿一个，边界完整，但丢了就是丢了。

所以任何基于 TCP 的应用协议都要自己定义一条消息在哪里结束：HTTP/1.1 用空行分隔头部，用 `Content-Length` 或分块编码说明正文长度；很多 RPC 框架在每条消息前加一个固定长度的长度字段。新手写 socket 程序最常见的 bug，是假设一次 `recv` 恰好对应对方的一次 `send`。

什么时候选 UDP？

1. 晚到的数据不如不到：实时语音、游戏状态同步。
2. 一问一答，丢了重问就行：DNS。
3. 在 UDP 之上自己实现可靠性：QUIC，后文会讲。

```quiz
单选：客户端用 TCP 依次 `send(b"A"*100)` 和 `send(b"B"*100)`，服务器循环调用 `recv(1024)`。下列哪种情况不可能发生？
- [ ] 第一次 `recv` 返回 200 字节，前 100 个是 A、后 100 个是 B
- [ ] 第一次返回 60 个 A，第二次返回 40 个 A 和 100 个 B
- [x] 第一次返回 100 个 B，第二次返回 100 个 A
- [ ] 第一次返回 100 个 A，第二次返回 100 个 B
> TCP 是有序字节流：边界可以任意合并或切开，但字节顺序一定和发送顺序一致，所以 B 不可能出现在 A 之前。
> 合并（第一项）和切开（第二项）都是正常现象，正好对应 TCP 不保留消息边界。第四项恰好与 send 一一对应，也是可能的，只是不能依赖它。
```

## 可靠传输

要在会丢包的信道上保证对方收到，最朴素的办法是**停等**：发一个包，等对方回确认（ACK），超时没收到就重发。为了区分新包和重发的旧包，每个包要带编号。

这个协议是正确的，却慢得无法接受。北京到旧金山的往返时间（RTT）约 150 ms，每个 RTT 只发 1460 字节，而链路可能是 1 Gbit/s。

既然等待是浪费，自然的修正是不等确认，连续发出多个包。允许已发出但未确认的数据最多有 W 字节，W 就是**滑动窗口**，每个 RTT 最多发出一个窗口的数据：

$$\text{吞吐} \le \frac{W}{\text{RTT}}$$

要把链路跑满，W 至少等于带宽乘以时延，叫带宽时延积（BDP）。下面三个数用代码核对：

```python
def stop_and_wait(mss, rtt):       # 每个往返只发一个段
    return mss / rtt
def window_limited(window, rtt):   # 每个往返最多发出一个窗口
    return window / rtt
print(f"停等：{stop_and_wait(1460, 0.15) / 1e3:.1f} KB/s")
print(f"跑满 1 Gbit/s、RTT 100 ms 需要窗口 {1e9 / 8 * 0.1 / 1e6:.1f} MB")
print(f"64 KB 窗口、RTT 200 ms：{window_limited(65535, 0.2) * 8 / 1e6:.2f} Mbit/s")
```

```text
停等：9.7 KB/s
跑满 1 Gbit/s、RTT 100 ms 需要窗口 12.5 MB
64 KB 窗口、RTT 200 ms：2.62 Mbit/s
```

TCP 头里的窗口字段只有 16 位，上限 64 KB，远不够 12.5 MB，所以后来加了窗口缩放选项。

TCP 的具体机制有五条：

1. 序号按字节编：每个段的 `seq` 是它第一个字节在流中的位置。初始序号（ISN）随机选，防止旧连接的残留包被误认，也增加伪造难度。
2. 累积确认：`ack = n` 表示 n 之前的字节都收到了，下一个要第 n 个。中间缺了一段时，接收方会不断重复发同一个 ack，后面先到的乱序数据暂存在缓冲区。
3. 超时重传：发送方根据测得的 RTT 估计超时时间 RTO（平滑均值加上若干倍偏差），超时就重发最早未确认的段，并把 RTO 翻倍，避免网络已经拥塞时再添流量。
4. 快速重传：等超时太慢。连续收到 3 个重复 ack，说明后面的包都到了，唯独这一个丢了，立即重传。
5. 流量控制：接收方在每个 ACK 里通告缓冲区还剩多少空间（接收窗口 rwnd），发送方的在途数据不能超过它，免得快的发送方淹没慢的接收方。

一个例子：发送方连续发出 seq = 1000、2000、3000、4000 四个 1000 字节的段，2000 那个丢了。

1. 接收方收到 1000，回 `ack=2000`。
2. 收到 3000 和 4000 时仍然缺 2000，两次都回 `ack=2000`。
3. 发送方看到 `ack=2000` 重复了三次，立刻重传 2000。
4. 接收方补齐后直接回 `ack=5000`，一个 ACK 确认缓存里的全部数据。

→ 丢一个包只重传这一个包，不用等超时。

```quiz
单选：一条链路带宽 100 Mbit/s、RTT 200 ms，没有丢包，TCP 的接收窗口固定为 64 KB。吞吐大约是多少？
- [ ] 接近 100 Mbit/s，因为没有丢包
- [x] 约 2.6 Mbit/s，被窗口除以 RTT 限制住了
- [ ] 约 50 Mbit/s，因为一半时间在等 ACK
- [ ] 约 0.3 Mbit/s，相当于停等协议
> 每个 RTT 最多发出一个窗口的数据：`64 KB / 0.2 s ≈ 320 KB/s ≈ 2.6 Mbit/s`。要跑满链路，窗口需要达到 BDP，即 `100 Mbit/s × 0.2 s = 2.5 MB`。
> 没有丢包不等于能跑满，窗口才是这里的上限。一半时间在等没有依据。停等每个 RTT 只发一个段（约 1460 字节），比 64 KB 窗口慢得多。
```

## 建立与关闭连接

可靠传输要求两端对初始序号达成共识，还要确认对方在线，这就是**三次握手**：

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 服务器
    C->>S: SYN, seq=x
    S->>C: SYN+ACK, seq=y, ack=x+1
    C->>S: ACK, ack=y+1
```

为什么不是两次？服务器需要知道客户端确实收到了它的 `y`。如果只有两次，网络里一个滞留很久的旧 SYN 到达服务器，服务器回一个 SYN+ACK 就以为连接建立了，开始分配资源，等待永远不会来的数据。第三次握手让服务器确认对方是此刻在线的真实客户端。SYN 和 FIN 各自占用一个序号，所以 ack 是 x+1。

握手的代价是建立连接前要先花一个 RTT。服务器收到 SYN 后、收到第三个 ACK 前，会把半开的连接放进一个队列；攻击者伪造大量源地址发 SYN 却不回 ACK，就能塞满这个队列，这是 SYN flood。常见的防御 SYN cookie 把连接状态编码进服务器选的序号 y 里，不再提前分配队列项。

关闭时，TCP 的两个方向独立，各关一次，所以是**四次挥手**：

1. A 发 FIN，表示我不再发了；B 回 ACK。
2. B 可能还有数据要发，发完后发自己的 FIN；A 回 ACK。

中间 A 已关、B 未关的状态叫半关闭。

主动关闭的一方发出最后一个 ACK 后进入 **TIME_WAIT**，等 2 倍的最大报文生存时间（2MSL，Linux 上固定为 60 秒）才真正释放。原因有两条：

1. 最后那个 ACK 可能丢了，对方会重发 FIN，这时要有人回应。
2. 这条连接的旧包要在网络里彻底消失，免得被下一个使用相同五元组的新连接收到。

→ 高并发的短连接服务器上常看到大量 TIME_WAIT，它们占着端口号，这也是 HTTP 推崇长连接复用的原因之一。

```quiz
多选：关于握手与挥手，下列哪些说法正确？
- [x] 第三次握手让服务器确认客户端收到了它的初始序号，从而排除滞留的旧 SYN
- [x] 挥手通常是四次，因为两个方向的数据流要各自关闭
- [ ] TIME_WAIT 出现在被动关闭的一方，用来等待对方的数据发完
- [ ] 初始序号从 0 开始，以便接收方计算字节偏移
> 握手的核心是双方各自的序号都要被对方确认。TCP 是全双工的，一方 FIN 只表示自己不再发送，另一方仍可以继续发，所以各关一次。
> TIME_WAIT 在主动关闭方，作用是能重发丢失的最后一个 ACK、并等旧包过期，不是等对方数据。初始序号随机选，相对偏移靠 `seq - ISN` 计算，从 0 开始会让旧连接的包容易混进来。
```

## 拥塞控制

窗口和重传让发送方在一条空闲链路上跑得很快。但中间的路由器队列满了呢？

1986 年 10 月，伯克利劳伦斯实验室到加州大学伯克利分校之间只隔 400 码、3 跳路由，吞吐却从 32 Kbit/s 掉到 40 bit/s。原因是每个发送方丢包后都大量重传，丢包更严重，有效吞吐趋近于零，这叫**拥塞崩溃**。1988 年 Van Jacobson 给 TCP 加上了拥塞控制。

困难在于发送方看不到网络内部，只能从丢包和延迟推测拥堵。TCP 维护一个**拥塞窗口** cwnd，实际在途数据不超过 `min(cwnd, rwnd)`。Reno 算法把 cwnd 的变化分成三段：

1. 慢启动：从 1 个段开始（现代 Linux 是 10 个），每收到一个 ACK 加 1，效果是每个 RTT 翻倍。名字里有「慢」，增长却是指数的，只是起点低。
2. 拥塞避免：cwnd 达到阈值 ssthresh 后，每个 RTT 只加 1，小心地试探。
3. 遇到丢包：收到 3 个重复 ACK，说明网络还能传包，只是轻度拥堵，ssthresh 和 cwnd 都设为当前的一半，继续线性增长，这是快速恢复；发生超时，说明可能严重拥堵，cwnd 直接回到初始值重新慢启动。

线性增加、乘性减小合称 **AIMD**。用几行代码模拟 20 个 RTT，第 9 个 RTT 发生一次 3 个重复 ACK 的丢包：

```python
cwnd, ssthresh, out = 1, 32, []
for rtt in range(1, 21):
    out.append(cwnd)
    if rtt == 9:              # 这一轮丢了包（3 个重复 ACK）
        ssthresh = max(cwnd // 2, 2); cwnd = ssthresh
    elif cwnd < ssthresh: cwnd = min(cwnd * 2, ssthresh)   # 慢启动：指数增长
    else: cwnd += 1                                       # 拥塞避免：线性增长
print(out)
```

```text
[1, 2, 4, 8, 16, 32, 33, 34, 35, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
```

![TCP 滑动窗口、累积确认与慢启动/拥塞避免窗口变化曲线图](../assets/sys09-tcp-window.svg)

为什么丢包后乘性减而不是线性减？多条共享瓶颈的 AIMD 流会收敛到公平分配带宽：每次减半时窗口大的流减得多，线性增长时大家加得一样多，差距逐轮缩小。

Reno 以丢包为信号，在高带宽、高 RTT 的长肥管道上恢复太慢，一次丢包后要几千个 RTT 才能涨回来。后来的算法各改一处：

1. CUBIC（2006 年起成为 Linux 默认）：让窗口按时间的三次函数增长，离上次丢包时的窗口远时涨得快，接近时放慢。
2. BBR（Google，2016）：不等丢包，持续测量瓶颈带宽和最小 RTT，把在途数据维持在 BDP 附近，避免填满路由器缓冲区造成排队延迟（bufferbloat）。

```quiz
单选：TCP Reno 收到 3 个重复 ACK 与发生超时，处理方式为什么不同？
- [ ] 重复 ACK 说明接收方缓冲区满了，应当暂停发送；超时说明链路断了
- [x] 重复 ACK 说明后续包仍在到达，网络只是轻度拥堵，减半即可；超时可能意味着严重拥堵，回到初始窗口重新慢启动
- [ ] 两者没有区别，只是实现上为了省计算量
- [ ] 重复 ACK 时窗口翻倍以尽快补上丢失的数据
> 重复 ACK 本身就是后面的包到了的证据，说明管道还通，所以乘性减小后继续拥塞避免。超时意味着连 ACK 都回不来，保守做法是从头开始探测。
> 接收方缓冲区满由接收窗口 rwnd 表达，不靠重复 ACK。两种信号携带的网络状态信息不同，处理不同并非为了省计算。丢包时增大窗口正是导致拥塞崩溃的行为。
```

## HTTP

1991 年 Tim Berners-Lee 的 HTTP/0.9 只有一条 `GET` 命令。有了可靠的字节流，应用层协议可以简单到纯文本：HTTP/1.1 的请求由请求行、若干头部、一个空行和可选的正文组成。直接用 socket 手写一个请求：

```python
import socket
s = socket.create_connection(("example.com", 80), timeout=10)
s.sendall(b"GET / HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n\r\n")
d = b""
while (b := s.recv(4096)): d += b      # 字节流没有边界，读到对方关闭为止
h, _, body = d.partition(b"\r\n\r\n")
print(h.decode().split("\r\n")[0]); print(len(body), "bytes body"); print(body[:60])
```

```text
HTTP/1.1 200 OK
589 bytes body
b'241\r\n<!doctype html><html lang=en><head><meta charset=utf-8>'
```

正文开头的 `241\r\n` 是**分块编码**（chunked）的块长度，十六进制 `0x241` 等于 577 字节，最后还有一个长度为 0 的块表示结束。服务器边生成边发、事先不知道总长度时就这样分帧，这正是前面说的 TCP 不保留边界、应用自己分帧的实例。

HTTP 是无状态的，每个请求独立，登录状态靠 Cookie 头在每次请求时带上。状态码第一位表示类别：2xx 成功，3xx 重定向，4xx 客户端错误（404 找不到、403 无权限），5xx 服务器错误。方法上，`GET` 不该有副作用，`POST` 提交数据，`PUT` 和 `DELETE` 幂等，重复执行效果相同。

HTTP 的演进几乎全是在和 TCP 的延迟较劲：

1. HTTP/1.0（1996）：每个请求一条 TCP 连接，每次都要握手。
2. HTTP/1.1（1997）：长连接复用，但同一连接上的请求排队，前一个慢，后面全等。
3. HTTP/2（2015）：二进制分帧，多个流在一条连接上交错，解决了排队，却撞上 TCP 的有序性：丢一个包，所有流一起等重传，这叫队头阻塞。
4. HTTP/3（2022）：跑在 QUIC 上，每个流独立重传，握手和 TLS 合并，代价是部分网络限制 UDP。

→ QUIC 绕过 TCP，在 UDP 上重新实现可靠传输和拥塞控制，让每个流各自有序。它跑在用户态，升级不用等操作系统内核。

```quiz
单选：HTTP/2 已经在一条连接上多路复用了很多请求，为什么在丢包较多的移动网络上表现可能还不如开多条 HTTP/1.1 连接？
- [ ] HTTP/2 的二进制分帧需要更多 CPU 解析
- [ ] HTTP/2 每个请求仍要重新握手
- [x] 所有流共享一条 TCP 连接，一个包丢失会让后续字节全部等待重传，所有流一起停顿
- [ ] HTTP/2 不支持 Cookie，需要额外往返
> TCP 只交付有序字节流，丢一个段会阻塞它之后所有已到达的数据，不管属于哪个流。多条独立连接里只有丢包的那条受影响。这正是 QUIC 要解决的问题。
> 解析开销不是网络层面的瓶颈。HTTP/2 正是靠连接复用避免了重复握手。HTTP/2 完全支持 Cookie 等全部 HTTP 语义，变的只是帧格式。
```

## 长连接推送

HTTP 的模型是客户端问、服务器答。聊天消息、训练进度、大模型逐字输出这类场景需要服务器主动推，有两种做法。

**SSE**（Server-Sent Events）仍是普通 HTTP：服务器返回一个 `Content-Type: text/event-stream` 的响应，然后不结束，每有新事件就写一段 `data: ...` 加空行。下面的服务器每 0.3 秒推一次，用 socket 读到的数据一段一段到达：

```python
import http.server, socket, threading, time
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(3):
            self.wfile.write(f"data: tick {i}\n\n".encode()); self.wfile.flush()
            time.sleep(0.3)
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
s = socket.create_connection(srv.server_address)
s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\nAccept: text/event-stream\r\n\r\n")
t0 = time.time()
while (b := s.recv(4096)):
    print(f"{time.time() - t0:.1f}s", b)
```

```text
0.0s b'HTTP/1.0 200 OK\r\nServer: BaseHTTP/0.6 Python/3.13.11\r\nDate: Mon, 21 Dec 2026 03:08:30 GMT\r\nContent-Type: text/event-stream\r\n\r\n'
0.0s b'data: tick 0\n\n'
0.3s b'data: tick 1\n\n'
0.6s b'data: tick 2\n\n'
```

SSE 只能服务器到客户端单向推，浏览器断线后会自动重连。HTTP/1.1 下每条 SSE 占一条连接，同一域名在浏览器里只允许约 6 条，HTTP/2 的多路复用解除了这个限制。

**WebSocket**（RFC 6455）先发一个带 `Upgrade: websocket` 的 HTTP 请求，服务器回 `101 Switching Protocols`，之后这条 TCP 连接不再讲 HTTP，改用 WebSocket 自己的帧格式双向收发。服务器要证明它读懂了升级请求，做法是把客户端给的 `Sec-WebSocket-Key` 拼上协议固定的常量，做 SHA-1 再 Base64：

```python
import base64, hashlib
key = "dGhlIHNhbXBsZSBub25jZQ=="                       # RFC 6455 里的示例 Sec-WebSocket-Key
guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"         # 协议固定的常量
print(base64.b64encode(hashlib.sha1((key + guid).encode()).digest()).decode())
```

```text
s3pPLMBiTxaQ9kYGzzhZRbK+xOo=
```

这个值与 RFC 示例里的 `Sec-WebSocket-Accept` 一致。

1. 只需要服务器单向推（行情、日志、模型输出）：SSE，复用 HTTP 的认证、代理和重连。
2. 需要双方随时互发（协同编辑、游戏）：WebSocket。

## TLS

到目前为止所有内容都是明文：路径上的任何路由器、同一 Wi-Fi 下的任何人，都能读甚至改你的 HTTP 内容，[[08 · 网络：从链路到 IP|网络：从链路到 IP]] 里也看到 DNS 可以被随意劫持。

1990 年代网购兴起，Netscape 在 1994 到 1995 年推出 SSL，后来标准化为 **TLS**（1.0 在 1999 年，1.3 在 2018 年，RFC 8446）。它夹在 TCP 和 HTTP 之间，要同时解决三件事：别人看不到（加密）、别人改不了（完整性）、对面确实是 `example.com` 而不是冒充者（认证）。

难点在于双方事先没有共享的密钥。1976 年 Diffie 和 Hellman 给出的办法是：双方各自交换一个公开值，各自用自己的私密值算出同一个共享密钥，窃听者只看到公开值，算不出它。TLS 1.3 的握手按这个思路展开：

1. 客户端发 ClientHello：支持的加密套件、一个临时的 Diffie-Hellman 公钥、要访问的域名（SNI）。
2. 服务器回 ServerHello 和自己的临时 DH 公钥。双方各自用对方的公钥和自己的私钥算出同一个共享密钥，之后的消息都已加密。
3. 服务器发来**证书**（包含它的长期公钥，由证书机构 CA 签名）和一个用长期私钥对握手内容的签名。客户端用系统内置的根 CA 验证证书链，确认域名匹配，再验证签名，证明对方持有证书对应的私钥。
4. 双方用共享密钥派生出对称密钥（如 AES-GCM、ChaCha20-Poly1305），后续数据都用快速的对称加密传输。

→ 整个握手只要 1 个 RTT（TLS 1.2 要 2 个）。临时 DH 密钥用完即弃，带来**前向保密**：服务器的长期私钥日后泄露，之前录下的流量也无法解密。

`curl -v` 能看到这些步骤的结果。本机经过了代理，连接地址是 198.18.x.x 的假地址，但 TLS 端到端，证书仍来自服务器本身：

```text
* Connected to example.com (198.18.3.108) port 443
* ALPN: curl offers h2,http/1.1
* SSL connection using TLSv1.3 / AEAD-CHACHA20-POLY1305-SHA256 / [blank] / UNDEF
* ALPN: server accepted h2
* Server certificate:
*  subject: CN=example.com
*  subjectAltName: host "example.com" matched cert's "example.com"
*  issuer: C=US; O=SSL Corporation; CN=Cloudflare TLS Issuing ECC CA 3
> GET / HTTP/2
> Host: example.com
< HTTP/2 200
< alt-svc: h3=":443"; ma=86400
```

`ALPN` 是在握手里顺便协商上层协议，这里谈成了 HTTP/2。响应头 `alt-svc` 告诉浏览器这个站也提供 HTTP/3，下次可以改走 QUIC。

证书的 `subjectAltName` 匹配上了域名，签发者是一个中间 CA，它本身又由根 CA 签名。中间的代理无法冒充 `example.com`，因为它拿不到受信任 CA 为这个域名签的证书，除非你在系统里手动信任了它的根证书。

```quiz
多选：关于 HTTPS，下列哪些说法正确？
- [x] 证书的作用是把服务器的公钥和域名绑定起来，并由客户端信任的 CA 担保
- [x] 握手之后的大量数据用对称加密传输，因为它比公钥运算快得多
- [ ] 使用 HTTPS 后，路径上的观察者无法得知你访问的是哪个网站
- [ ] 服务器长期私钥泄露后，过去录下的 TLS 1.3 流量都能被解密
> 认证靠证书链，加密数据靠握手派生的对称密钥，这是公钥与对称加密的分工。
> 观察者仍能看到目的 IP，以及通常是明文的 SNI 域名和 DNS 查询，所以访问了哪个网站并不保密，保密的是内容。TLS 1.3 只使用临时 DH 交换，长期私钥只用于签名，泄露也不能解密过去的流量，这就是前向保密。
```

## 冷启动往返

在浏览器输入 `https://example.com` 之后：

1. DNS 解析出 IP。
2. TCP 三次握手，1 个 RTT。
3. TLS 握手，1 个 RTT。
4. 发出 HTTP 请求并收到响应，1 个 RTT。

→ 冷启动至少 3 个 RTT 才能看到第一个字节，跨洋时将近半秒。CDN 把服务器放到离你近的地方来缩短 RTT；HTTP/3 把 TCP 和 TLS 握手合成 1 个 RTT，恢复会话时甚至 0 RTT。这些办法都在削减往返。

![TCP 三次握手 → TLS 密钥协商 → HTTP/2 多路复用与 SSE/WebSocket 对比图](../assets/sys09-tls-http.svg)

## 延伸阅读

- Stanford CS144 讲义与 Minnow 实验说明（cs144.github.io），亲手实现一个 TCP
- Kurose & Ross, *Computer Networking: A Top-Down Approach*，第 2–3 章
- RFC 9293（TCP）、RFC 5681（TCP 拥塞控制）、RFC 9110（HTTP 语义）、RFC 8446（TLS 1.3）、RFC 6455（WebSocket）
- Van Jacobson, *Congestion Avoidance and Control*（SIGCOMM 1988）
- Saltzer, Reed, Clark, *End-to-End Arguments in System Design*（1984）
- Ilya Grigorik, *High Performance Browser Networking*（hpbn.co，免费在线）

<details class="course-glossary">
<summary>术语速查</summary>

- `端口`：传输层头部里的 16 位编号，用来区分同一台机器上的不同程序。
- `五元组`：协议、源 IP、源端口、目的 IP、目的端口，唯一确定一条连接。
- `socket`：Unix 里程序使用传输层的接口，本身是一个文件描述符。
- `字节流`：TCP 交付的数据形式，保证字节顺序，不保留每次发送的边界。
- `RTT`：数据发出到收到对方确认的往返时间。
- `滑动窗口`：允许已发出但未确认的数据上限，吞吐不超过窗口除以 RTT。
- `BDP`：带宽时延积，跑满链路所需的在途数据量。
- `累积确认`：ack 等于 n 表示 n 之前的字节都已收到。
- `RTO`：重传超时时间，由测得的 RTT 动态估计。
- `快速重传`：收到 3 个重复 ack 就立即重发丢失的段，不等超时。
- `rwnd`：接收窗口，接收方通告自己缓冲区还剩多少空间。
- `cwnd`：拥塞窗口，发送方根据网络拥堵程度自己维护的在途数据上限。
- `AIMD`：线性增加、乘性减小，拥塞避免阶段 cwnd 的调节规则。
- `TIME_WAIT`：主动关闭方发出最后一个 ACK 后等待 2MSL 的状态。
- `SYN flood`：伪造大量 SYN 不回 ACK，塞满服务器半开连接队列的攻击。
- `队头阻塞`：前面的数据没到齐，后面已到达的数据也无法交给应用。
- `QUIC`：基于 UDP 实现可靠传输、拥塞控制和 TLS 的传输协议，HTTP/3 跑在它上面。
- `SSE`：服务器通过一个不结束的 HTTP 响应向客户端单向推送事件。
- `WebSocket`：HTTP 升级后改用自有帧格式的双向长连接。
- `TLS`：夹在 TCP 和 HTTP 之间，提供加密、完整性与身份认证的协议。
- `前向保密`：长期私钥泄露后，过去录下的流量仍无法解密。
- `ALPN`：TLS 握手中顺便协商上层协议（如 h2）的扩展。

</details>
