---
title: 状态机架构与链路追踪 (LangGraph, Observability & Timeout)
description: LangGraph 状态机、超时重试幂等熔断、Trace/Span 链路追踪
type: 技术深入
stage: 生产级 AI 架构
updated: 2026-10-22
tags:
  - LangGraph
  - Agent
---

# 05 · 状态机架构与链路追踪 (LangGraph, Observability & Timeout)

> **前置知识**：Agent（让 LLM 自主决定调用哪些工具、分几步完成任务的程序）与 ReAct（“思考 → 行动 → 观察”循环）的基本概念；Python 的 `TypedDict`、装饰器与 `asyncio` 基础；系列总览见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/00 · 生产级 AI 架构全景图 (Architecture Overview)|00 · 全景图]]；护栏检查什么见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/04 · 三层安全护栏与结构化输出 (Guardrails & Structured Outputs)|04 · 护栏与结构化输出]]，离线评估见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/03 · 评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)|03 · 评估与回归]]。

> [!abstract] 要点
> - LangGraph = 显式 State + Node（函数）+ Edge（固定/条件），把“下一步做什么”从 prompt 挪到代码里。
> - 节点返回的是 **State 的部分更新**；字段默认覆盖，`Annotated[list, operator.add]` 这类 reducer 才是追加。
> - checkpointer + `thread_id` 让图可暂停、可恢复、可多轮；`interrupt()` + `Command(resume=...)` 实现人工审批。
> - 防死循环三件套：State 里的迭代计数 + 条件边收敛、`recursion_limit`、节点级超时。
> - 重试只针对**可重试错误**（超时、429、5xx），指数退避 + jitter；有副作用的操作必须带**幂等键**。
> - Trace 是一棵 Span 树：每个 LLM 调用、检索、工具调用一个 Span，记录耗时、token、输入输出（注意脱敏）。

## 一、为什么选用 LangGraph (状态机架构)？

- 传统 ReAct Agent 自由度过高，容易陷入死循环或在工具调用间迷失：每一步做什么由模型在 prompt 里自己决定，代码只负责“模型说调工具就调”，循环何时结束、出错走哪条路都不由代码控制。
- **LangGraph 核心优势**：将 Agent 表达为**有向有环图 (Directed Cyclic Graph)**。状态 (State) 显式流动，节点 (Node) 代表计算/LLM/工具，边 (Edge) 代表确定性或条件分支决策。模型只在节点内部做局部决定（写一条 SQL），“下一步去哪”由边上的代码决定，可以测试、可以加上限。

**状态机的四个部件：**

- **State**：整张图共享的一份数据（一个 dict）。所有节点从它读输入，往它写输出；它也是 checkpoint 存档的对象。字段的合并规则由 reducer 决定。
- **Node**：一个函数，输入当前 State，返回一个只包含要修改字段的 dict（部分更新）。节点里可以调 LLM、查数据库、调工具，也可以是纯 Python 逻辑。
- **Edge**：固定边 `a → b` 表示 a 执行完一定执行 b；**条件边**挂一个路由函数，读 State 返回一个 key，再按映射表决定下一个节点。循环就是一条指回前面节点的条件边。
- **Checkpoint**：每执行完一步就把 State 存一份快照，按 `thread_id` 归档。有了它，图可以在中途暂停（等人审批）、进程挂了从最后一步恢复、多轮对话接着上次的状态继续。

**执行模型（super-step）**：LangGraph 借鉴 Pregel 的按步执行。每个 super-step 里，所有被触发的节点并行运行；各节点返回的更新在这一步结束时统一按 reducer 合并进 State，然后根据边决定下一步触发哪些节点。没有节点被触发（都走到了 `END`）时图结束。所以“两个并行节点写同一个普通字段”会出问题：同一步里一个字段收到两个值，又没有 reducer 告诉框架怎么合并。在 langgraph 1.0.9 上实测会抛 `InvalidUpdateError: At key 'x': Can receive only one value per step. Use an Annotated key to handle multiple values.`

| 概念 | 说明 |
|---|---|
| `StateGraph(State)` | State 通常是 `TypedDict`（也可用 Pydantic）；所有节点读写同一份 State |
| Node | 普通函数 `fn(state) -> dict`，返回要更新的字段 |
| Reducer | `Annotated[list[str], operator.add]` 表示该字段合并方式是追加；消息列表常用 `add_messages` |
| `add_edge(a, b)` | 固定边；`START` / `END` 是特殊节点 |
| `add_conditional_edges(src, router, mapping)` | `router(state)` 返回一个 key，按 mapping 跳转 |
| `compile(checkpointer=...)` | 每一步（super-step）后把 State 存档；配合 `config={"configurable": {"thread_id": ...}}` |
| `interrupt(payload)` | 在节点内暂停图并把 payload 抛给调用方；用 `Command(resume=value)` 恢复，`interrupt()` 的返回值就是 value。**需要 checkpointer** |
| `recursion_limit` | 单次调用允许的最大 super-step 数，超出抛 `GraphRecursionError`；默认值随版本变化（老版本 25；langgraph 1.0.9 源码中为 10000，可用环境变量 `LANGGRAPH_DEFAULT_RECURSION_LIMIT` 覆盖），生产中**显式设置** |

```quiz
单选：State 里有一个字段 `logs: list[str]`，**没有**加 reducer。节点 A 先返回 `{"logs": ["a"]}`，之后节点 B 返回 `{"logs": ["b"]}`。B 执行完后 `logs` 是什么？
- [ ] `["a", "b"]`，LangGraph 默认会把列表追加起来
- [x] `["b"]`，没有 reducer 时字段默认被覆盖
- [ ] `["a"]`，字段一旦写入就不能再改
- [ ] 直接报错，节点不能返回 State 里已有的字段
> 正确：节点返回的是 State 的部分更新，普通字段按"覆盖"合并。想要追加，需要写成 `Annotated[list[str], operator.add]`，正文可运行版本里的 `logs` 就是这样定义的。
> 错项：追加只在声明了 reducer 时发生；字段可以被后续节点更新；返回已有字段正是更新 State 的方式。（两个**并行**节点同时写一个无 reducer 的字段才会报错或互相覆盖。）
```

## 二、LangGraph 状态机实现范例（条件分支与循环修复）

生成 SQL → 校验 → 不合格就回去重新生成，最多 3 轮。循环上限写在条件边的路由函数里，而不是靠 prompt 让模型自己停：

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# 1. 定义图状态 (State)
class AgentState(TypedDict):
    question: str
    sql: str
    error: str
    iterations: int

# 2. 定义节点 (Nodes)
def generate_sql_node(state: AgentState):
    iterations = state.get("iterations", 0) + 1
    # 模拟 SQL 生成逻辑
    return {"sql": "SELECT count(*) FROM orders;", "iterations": iterations}

def validate_sql_node(state: AgentState):
    sql = state["sql"]
    if "DELETE" in sql.upper():
        return {"error": "包含敏感词 DELETE"}
    return {"error": ""}

# 3. 条件边路由 (Conditional Edge)
def should_continue(state: AgentState):
    if state["error"] and state["iterations"] < 3:
        return "re_generate"
    return END

# 4. 构建状态图 (Graph Construction)
workflow = StateGraph(AgentState)

workflow.add_node("generate_sql", generate_sql_node)
workflow.add_node("validate_sql", validate_sql_node)

workflow.set_entry_point("generate_sql")
workflow.add_edge("generate_sql", "validate_sql")
workflow.add_conditional_edges(
    "validate_sql",
    should_continue,
    {"re_generate": "generate_sql", END: END}
)

app = workflow.compile()
```

### 加上 checkpointer + interrupt 人审的可运行版本

以下代码在 `langgraph 1.0.9` 上实测可运行（不调用 LLM，节点逻辑为模拟），两次 `print` 的输出如注释所示：

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

class State(TypedDict):
    question: str
    sql: str
    error: str
    iterations: int
    logs: Annotated[list[str], operator.add]   # reducer：追加而不是覆盖

def generate_sql(state: State) -> dict:
    n = state.get("iterations", 0) + 1
    return {"sql": "SELECT count(*) FROM orders", "iterations": n, "logs": [f"gen#{n}"]}

def validate_sql(state: State) -> dict:
    err = "" if state["sql"].lstrip().upper().startswith("SELECT") else "not read-only"
    return {"error": err, "logs": ["validate"]}

def human_approve(state: State) -> dict:
    decision = interrupt({"sql": state["sql"], "ask": "执行这条 SQL 吗？"})
    return {"logs": [f"human:{decision}"]}

def route(state: State) -> str:
    if state["error"] and state["iterations"] < 3:
        return "retry"
    if state["error"]:
        return "give_up"          # 超过次数：结束或转人工兜底
    return "ok"

g = StateGraph(State)
g.add_node("generate_sql", generate_sql)
g.add_node("validate_sql", validate_sql)
g.add_node("human_approve", human_approve)
g.add_edge(START, "generate_sql")
g.add_edge("generate_sql", "validate_sql")
g.add_conditional_edges("validate_sql", route,
    {"retry": "generate_sql", "ok": "human_approve", "give_up": END})
g.add_edge("human_approve", END)

app = g.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t1"}, "recursion_limit": 20}

out = app.invoke({"question": "上个月订单数？"}, cfg)
print(out["__interrupt__"])                     # 图停在 human_approve，返回待审批内容
out = app.invoke(Command(resume="yes"), cfg)    # 同一 thread_id 恢复
print(out["logs"])                              # ['gen#1', 'validate', 'human:yes']
```

要点：

- `InMemorySaver` 仅用于开发；生产用 Postgres / Redis / SQLite 等持久化 checkpointer。
- 恢复时节点会**从头重新执行**到 `interrupt()` 处，所以 `interrupt()` 之前不要放有副作用的操作（或保证其幂等）。
- `thread_id` 是会话隔离单位，不同用户 / 会话不能共用。
- checkpoint 是按 super-step 存的完整历史，不只是最新状态。用 `app.get_state_history(cfg)` 能列出每一步的快照：对一个 `START → a → b → END`、每个节点往字符串字段 `x` 追加自己名字的小图，实测输出（从新到旧）是 `{'x': 'ab'}`（next 为空，step 2）、`{'x': 'a'}`（next 为 `b`，step 1）、`{'x': ''}`（next 为 `a`，step 0）、`{}`（next 为 `__start__`，step -1）。每个快照记录了“当时的 State”和“下一步要执行哪些节点”，所以可以从任意一步恢复或分叉重跑（time travel）。

```quiz
单选：某个节点先调用接口给用户发了一条通知，然后调用 `interrupt()` 等待人工审批。审批通过、用 `Command(resume=...)` 恢复后，会发生什么？
- [ ] 从 `interrupt()` 那一行之后继续执行，通知只发一次
- [x] 节点从头重新执行到 `interrupt()`，通知会再发一次
- [ ] 整个图从 START 重新执行，所有节点都重跑
- [ ] 恢复失败，因为节点里有副作用的操作不允许和 `interrupt()` 共存
> 正确：恢复时这个节点会从头重新执行，到 `interrupt()` 处直接拿到 resume 的值。所以 `interrupt()` 之前不要放有副作用的操作，或者保证它幂等。
> 错项：节点不是从中断那一行继续执行的；已经完成的前序节点靠 checkpointer 存档，不会重跑；框架不会检查副作用，所以这种 bug 不会报错，只会悄悄重复执行。
```

## 三、超时、重试、幂等与熔断

| 机制 | 解决的问题 | 做法 |
|---|---|---|
| 超时 (Timeout) | 下游卡死拖垮整条链路 | 每次 LLM / 工具调用设超时，并设整条请求的总预算（deadline） |
| 重试 (Retry) | 瞬时故障 | 只重试超时、429、5xx、连接错误；400 / 鉴权错误 / 校验错误不要盲目重试 |
| 指数退避 + Jitter | 重试风暴 | `delay = min(cap, base · 2^attempt)`，再乘随机因子；有 `Retry-After` 头时优先遵守 |
| 幂等 (Idempotency) | 重试导致重复扣款 / 重复发消息 / 重复写库 | 写操作带 idempotency key，服务端按 key 去重；checkpoint 恢复也依赖这一点 |
| 熔断 (Circuit Breaker) | 下游持续故障时还在不停请求 | 错误率超阈值后短时间直接失败或降级，再半开探测 |
| 降级 (Fallback) | 主模型不可用 | 切备用模型 / 返回检索原文 / 转人工 |

```python
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type

class RetryableError(Exception):
    """超时、429、5xx 等可重试错误统一包装成这个类型"""

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=10),   # 1s 起步、指数增长、带抖动、上限 10s
    retry=retry_if_exception_type(RetryableError),
    reraise=True,
)
async def call_tool(payload: dict) -> dict:
    try:
        return await asyncio.wait_for(_do_call(payload), timeout=15)  # 单次调用超时
    except asyncio.TimeoutError as e:
        raise RetryableError("tool timeout") from e

async def _do_call(payload: dict) -> dict:
    ...  # 真实的 HTTP / DB 调用；写操作要在 payload 里带 idempotency_key
```

**超时要按“总预算”传递**：单次调用设 15 秒，链路上有 5 步，最坏就是 75 秒，用户早就走了。更好的做法是请求进来时定一个截止时间（deadline），每一步的超时取“剩余预算”：

```python
import asyncio
import time

async def step(name: str, cost: float, deadline: float) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"{name}: 总预算已用完")
    # 单步超时取"剩余预算"，前面的步骤慢了，后面的步骤自动收紧
    return await asyncio.wait_for(asyncio.sleep(cost, result=name), timeout=remaining)

async def main() -> None:
    deadline = time.monotonic() + 1.0   # 整条请求 1 秒预算
    for name, cost in [("retrieve", 0.3), ("rerank", 0.4), ("generate", 0.6)]:
        try:
            print("done", await step(name, cost, deadline))
        except (TimeoutError, asyncio.TimeoutError):
            print("timeout at", name)   # 这里接降级：例如直接返回检索原文
            break

asyncio.run(main())
```

输出 `done retrieve`、`done rerank`、`timeout at generate`：前两步用掉 0.7 秒，generate 只剩约 0.3 秒预算，而它需要 0.6 秒，于是超时并走降级。`asyncio.wait_for` 超时时会取消内部的协程，不会让它在后台继续跑。

**熔断器的三个状态**：
- **Closed（闭合）**：正常放行请求，同时统计最近一段时间的错误率。
- **Open（断开）**：错误率超过阈值后进入，所有请求立即失败或走降级，不再打到下游，给它恢复的时间。
- **Half-open（半开）**：Open 持续一段冷却时间后，放少量探测请求过去；成功就回到 Closed，失败就回到 Open。

熔断和重试是互补的：重试应对“偶发一次失败”，熔断应对“下游已经持续挂了”，否则每个请求都重试 3 次，会把本已过载的下游压得更死。

注意重试会**叠加**：SDK 自带重试 × tenacity 重试 × 图里的修复循环，三层相乘可能远超预期，要统一规划次数与总超时。

```quiz
多选：关于超时、重试与幂等，下面哪些说法正确？
- [x] 429、5xx、超时这类瞬时错误适合重试；400、鉴权失败、校验错误不应盲目重试
- [ ] 重试间隔固定为 1 秒最稳妥，加随机抖动只会让行为不可预测
- [x] 扣款、发消息这类写操作要带 idempotency key，否则重试可能造成重复执行
- [x] SDK 每次最多尝试 3 次、tenacity 最多尝试 3 次、图里最多修复 3 轮，最坏情况下一次请求可能调用下游 27 次
- [ ] 有了重试就不需要熔断，下游故障时多试几次总能成功
> 正确：只重试可重试错误；写操作靠幂等键去重；多层重试是相乘关系，要统一规划次数和总超时。
> 错项：固定间隔会让大量客户端同时重试，形成重试风暴，指数退避加 jitter 正是为了错开；下游持续故障时不停重试只会雪上加霜，熔断让请求在一段时间内直接失败或降级。
```

## 四、可观测性全链路追踪 (Observability)

### 1. OpenTelemetry 核心概念

| 概念 | 含义 |
|---|---|
| Trace | 一次请求的完整调用树，所有 Span 共享同一个 `trace_id` |
| Span | 一个操作单元：名称、开始/结束时间、`parent_span_id`、attributes（键值）、events、status |
| Context Propagation | 跨服务传递 trace 上下文，HTTP 中通常是 W3C `traceparent` 头 |
| Exporter / Collector | 把 Span 发往后端（Jaeger、Tempo、Langfuse 等，支持 OTLP 协议的都行） |
| GenAI 语义约定 | OTel 为 LLM 调用定义的 `gen_ai.*` 属性（模型名、input/output tokens 等），仍在演进中 |

```python
from opentelemetry import trace

tracer = trace.get_tracer(__name__)   # 未配置 SDK 时是 no-op，不影响业务

def retrieve(query: str) -> list[str]:
    with tracer.start_as_current_span("retrieve") as span:
        span.set_attribute("retrieval.top_k", 50)
        docs = ["..."]
        span.set_attribute("retrieval.num_docs", len(docs))
        return docs
```

**Trace 和 Span 的关系**：一次用户请求是一个 Trace；请求里的每个操作是一个 Span；Span 通过 `parent_span_id` 指向调用它的那个 Span，于是整个 Trace 是一棵树。例如：

```
trace_id=4bf9…  request                      0 ms ──────────────── 2300 ms
├─ input_guardrail                           0 ─ 40
├─ route (llm, 120 tokens)                  40 ── 260
├─ retrieve.bm25                           260 ── 300
├─ retrieve.dense                          260 ──── 340
├─ rerank (50 candidates)                  340 ───── 620
└─ llm.generate (3100 in / 280 out tokens) 620 ─────────────── 2250
```

瀑布图上 BM25 和 dense 的时间段重叠，说明它们是并行的；`llm.generate` 占了总耗时的约 70%，优化先从这里下手。跨服务时，上游通过 `traceparent` 头把 `trace_id` 和当前 `span_id` 传给下游，下游创建的 Span 就挂在同一棵树上。

一个 RAG 请求建议的 Span 结构：`request` → `input_guardrail` → `route` → `retrieve.bm25` / `retrieve.dense` → `rerank` → `llm.generate` → `output_guardrail`。每个 LLM Span 记录模型、token 数、耗时；这样“哪一步慢、哪一步贵”在瀑布图上一目了然。

### 2. Langfuse 接入（LangChain / LangGraph 回调）

```python
import os
from langfuse.callback import CallbackHandler

# 配置 Langfuse 可观测性凭据
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-..."
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-..."
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com"

langfuse_handler = CallbackHandler()
# 使用：app.invoke(inputs, config={"callbacks": [langfuse_handler], **cfg})
```

> [!note] 版本提示
> 上面是 Langfuse Python SDK v2 的导入路径；v3（基于 OpenTelemetry 重写）改为 `from langfuse.langchain import CallbackHandler`。凭据放环境变量 / 密钥管理，不要写进代码仓库。

### 3. 线上要盯的指标

- 延迟：P50 / P95 / P99，分阶段（检索、rerank、生成、首 token 时间 TTFT）。
- 成本：每请求 token 数与费用，按路由分支 / 租户拆分。
- 质量信号：用户反馈、拒答率、护栏拦截率、校验重试率、`GraphRecursionError` 次数。
- 回流：把差评 / 失败 Trace 转成回归样本，进入 03 的评估集。

**采样**：高 QPS 下每条 Trace 都存，存储成本很高。两种做法：
- **头部采样 (head-based)**：请求开始时就按比例（如 10%）决定这条 Trace 记不记，简单、开销小，但出错的请求也可能恰好没被采到。
- **尾部采样 (tail-based)**：先把 Span 都收集到 Collector，等整条 Trace 结束后再决定保留与否，可以“错误和慢请求全留、正常请求按比例留”，代价是 Collector 要缓存完整 Trace，资源消耗更大。

```quiz
单选：线上希望"所有报错和超过 5 秒的慢请求都完整保留 Trace，正常请求只保留 5%"。应该用哪种采样方式？
- [ ] 头部采样：请求开始时按 5% 的比例决定是否记录
- [x] 尾部采样：等整条 Trace 结束后，根据是否报错、总耗时再决定保留
- [ ] 不采样，全部存下来再定期删除正常请求
- [ ] 只记录 `llm.generate` 这一个 Span，其他 Span 都不记
> 正确：是否报错、是否慢，只有在请求结束后才知道，所以必须先收集完整 Trace 再决定，这就是尾部采样，代价是 Collector 要缓存完整 Trace。
> 错项：头部采样在请求开始时就做决定，那时还不知道它会不会出错，95% 的错误请求会被丢掉；全量存储正是采样要避免的成本问题；只留一个 Span 就看不出慢在哪一步。
```

## 五、常见坑

- 忘了 reducer：两个并行节点同时写一个普通字段会报错或互相覆盖。
- 修复循环只靠 `recursion_limit` 兜底，没有业务层的 `iterations` 上限和友好的失败出口。
- `interrupt()` 前执行了写操作，恢复时被执行第二次。
- 所有用户共用一个 `thread_id`，状态串号。
- Trace 里记录了完整 prompt 和用户 PII 却没脱敏，可观测平台成了数据泄露点（对应 04 的 PII 护栏）。
- 只有 Trace 没有采样策略，高 QPS 下存储成本爆炸。

## 六、自测题

> [!question]- LangGraph 与传统的 ReAct Agent 相比有什么核心优势？如何防止 Agent 在生产环境中无限死循环？
> ReAct Agent 依赖 Prompt 控制循环，缺乏确定性的状态转换图，易导致无法预测的死循环。LangGraph 将工作流建模为显式的有向图，拥有强类型的全局 State。对于死循环防护，可以在状态图中引入三重机制：1. **State 记录 iteration 计数器**；2. **条件边 (Conditional Edge) 强制收敛**：当 `iterations >= 3` 时强行切断路由进入 END 或 Human-in-the-loop 兜底；3. **设置 Node 级别 Timeout 超时**。全链路挂载 Langfuse/LangSmith 追踪 Trace ID，可精确定位卡顿与高耗时节点。
