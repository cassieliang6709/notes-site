---
title: 生产级 AI 架构全景图 (Architecture Overview)
description: 生产级 RAG/Agent 的四道防线、请求主链路与意图路由
type: 架构全景
stage: 生产级 AI 架构
updated: 2026-10-22
tags:
  - RAG
  - Agent
  - LangGraph
---

# 00 · 生产级 AI 架构全景图 (Architecture Overview)

> **前置知识**：知道 LLM 的基本用法（prompt、API 调用），了解 RAG（Retrieval-Augmented Generation，检索增强生成：先从知识库检索相关文本，再让 LLM 基于这些文本回答）的基本思路；会读 Python 代码。

> [!abstract] 要点
> - 把 LLM 当作容易犯错的“概率引擎”，外围用确定性代码包住：护栏、校验、状态机、追踪、评估。
> - 一条请求的主链路：输入护栏 → 意图路由 → 混合检索 + Rerank → 上下文组装 → 状态机执行 → 输出校验 → 流式返回 + Trace + Eval。
> - 四道防线各管一类故障：检索质量（答不准）、安全与结构（被注入、格式坏）、确定性控制（死循环、卡死）、可观测 + 评估（改动变好变坏说不清）。
> - 意图路由是所有分支共用的入口，本质是一个用结构化输出约束到枚举值的小分类任务，路由错了后面全错。

## 一、从 Demo 到 Production-Ready 的四大防线

Demo 版 RAG 通常是“query → 向量检索 top-k → 拼进 prompt → 回答”一条直线，任何一步出错都直接暴露给用户。生产级系统的原则是**不把信任完全交给大模型**：每一类可预见的故障都有一段确定性代码兜住。

| 防线 | 解决的问题 | 详见 |
|---|---|---|
| 检索质量（混合检索 + Rerank + 上下文组装） | 漏召回、噪声上下文、上下文被切碎 | 01、02 |
| 安全与结构（三层 Guardrails + Schema 校验） | 注入、越权、格式不合法、高危命令 | 04 |
| 确定性控制（状态机 + 超时/重试/熔断） | 死循环、卡死、重复副作用 | 05 |
| 可观测 + 评估闭环（Trace + Eval + CI） | 改了 prompt 不知道变好还是变坏、线上问题无法定位 | 03、05 |

各防线对应的笔记：

- [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/01 · 文本切片与高级检索 (Chunking, Hybrid Search & Reranker)|01 · 切片与检索]]：切片参数、BM25 / Dense / HNSW、RRF 融合、Reranker、召回漏斗。
- [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/02 · 多模态 RAG 与父子文档检索 (Multimodal RAG & Parent-Doc)|02 · 上下文组装与多模态]]：检索单元 ≠ 生成单元（Parent-Doc、Sentence Window、Contextual Retrieval），表格 / 图片 / PDF 入库路线。
- [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/03 · 评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)|03 · 评估与回归]]：Recall@k / MRR / nDCG、RAGAS 与 RAG Triad、LLM-as-judge 偏差、合成测试集、CI 门禁。
- [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/04 · 三层安全护栏与结构化输出 (Guardrails & Structured Outputs)|04 · 护栏与结构化输出]]：Prompt Injection 纵深防御、PII、JSON mode / strict 输出 / constrained decoding、Pydantic 校验 + 重试修复。
- [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/05 · 状态机架构与链路追踪 (LangGraph, Observability & Timeout)|05 · 状态机与可观测性]]：LangGraph StateGraph / 条件边 / checkpointer / interrupt，超时、重试、幂等、熔断，OpenTelemetry / Langfuse。

```quiz
单选：一个 Text-to-SQL Agent 上线后偶尔陷入"生成 SQL → 执行报错 → 再生成"的无限循环，一直不返回。按四大防线，最直接对应的是哪一条？
- [ ] 检索质量：加强混合检索和 Rerank
- [ ] 安全与结构：加输入层的 Prompt Injection 检测
- [x] 确定性控制：用状态机限制循环次数，并加超时 / 熔断
- [ ] 可观测 + 评估：给 prompt 加更多 few-shot 示例
> 正确：死循环、卡死属于确定性控制要解决的问题，靠状态机里的循环上限、超时和熔断兜住，而不是指望模型自己停下来。
> 错项：检索质量解决漏召回和噪声上下文；输入护栏防的是注入和越权；可观测与评估能帮你发现和定位问题，但不能阻止循环，而且加 few-shot 也不属于这条防线。
```

## 二、核心模块与请求主链路

```mermaid
flowchart TD
    subgraph Input ["1. 输入处理 & 护栏"]
        U["用户请求"] --> IG["输入层护栏 (Input Guardrails)<br/>Prompt注入/敏感词/PII脱敏"]
        IG --> Intent["意图路由 (Intent Router)<br/>Text-to-SQL vs Doc-RAG"]
    end

    subgraph Retrieval ["2. 检索 & 重排引擎"]
        Intent --> Hybrid["混合检索 (Hybrid Search)<br/>BM25 + Dense Vector"]
        Hybrid --> Rerank["Reranker 打分重排<br/>Top-50 -> Top-3~5"]
        Rerank --> ParentDoc["父子文档提取 (Parent-Doc)<br/>补充完整上下文"]
    end

    subgraph AgenticState ["3. 状态机执行 (LangGraph)"]
        ParentDoc --> StateGraph["LangGraph 状态图"]
        StateGraph --> NodeSQL["Node 1: 生成/修复 SQL"]
        StateGraph --> NodeDB["Node 2: 执行数据库查询"]
        StateGraph --> NodeSummarize["Node 3: 总结回答"]
        StateGraph --> GuardProcess["中间层护栏 (Process Guardrails)<br/>超时/循环次数/权限校验"]
    end

    subgraph Output ["4. 输出校验 & 可观测性"]
        NodeSummarize --> OG["输出层护栏 (Output Guardrails)<br/>JSON Schema校验/事实核验"]
        OG --> SSE["流式输出 (SSE Streaming)"]
        OG --> Trace["可观测性链路 (Langfuse / LangSmith)<br/>Trace ID / Token 成本 / 耗时瀑布图"]
        OG --> Eval["Eval 测试集 (RAG Triad & CI/CD)"]
    end
```

每一段为什么存在：

1. **输入护栏**：在花钱调大模型之前拦掉注入、越权和超长输入，并把手机号等 PII 脱敏，后面的日志和模型都看不到明文。
2. **意图路由**：不同问题走不同管道。统计类问题（“上个月销售额”）要查数据库，文档检索找不到精确聚合值；闲聊不需要检索，走检索只会浪费延迟。
3. **混合检索 + Rerank**：BM25 抓字面匹配（型号、错误码），向量抓语义；两路各召回几十条，用 RRF 合并，再用更准但更慢的 Cross-Encoder 精排到 3–5 条。这是一个“召回漏斗”：前面便宜、量大，后面昂贵、量小。
4. **上下文组装**：命中的是小 chunk，交给 LLM 的是它所在的完整段落（父子文档），避免答案缺前因后果。
5. **状态机执行**：生成 SQL → 执行 → 报错就修复，这种带循环的流程写成显式的图，循环次数和超时由代码控制。
6. **输出校验**：结构化输出先按 JSON Schema 校验，再查业务规则（只读 SQL、必须带引用），不通过就带错误信息重试。
7. **Trace + Eval**：每一步记录耗时和 token，线上能定位慢在哪；同一批测试集在每次改动后重跑，判断是变好还是变坏。

## 三、核心 Python 实现切片：意图路由 (Intent Router)

路由本质是一个**小分类任务**：用结构化输出把 LLM 的回答限制在枚举值里。`with_structured_output(RouteQuery)` 会把 Pydantic 类转成 JSON Schema 交给模型（通过 tool calling 或服务端的 JSON Schema 结构化输出，取决于 `method` 参数和模型支持），返回后再解析成 `RouteQuery` 对象。`Literal[...]` 在 schema 里变成 `enum`，模型只能在这三个值里选（各方案保证到什么程度见 04）。

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

class RouteQuery(BaseModel):
    destination: Literal["sql_db", "vector_rag", "direct_chat"] = Field(
        description="选择目标管道"
    )

system_prompt = "你是一位路由专家，分析用户输入并将其分类到正确的后端处理管道。"
route_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}")
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
structured_router = llm.with_structured_output(RouteQuery)
router_chain = route_prompt | structured_router

# 示例调用
result = router_chain.invoke({"question": "上个月盒马生鲜项目的总销售额是多少？"})
print(result.destination)  # 输出: sql_db
```

路由的工程要点：

- **小模型 + temperature=0**：路由在每条请求的关键路径上，延迟和成本会被放大；temperature=0 让同一输入的分类尽量稳定（API 端仍不保证完全确定）。
- **留兜底类**（如 `direct_chat` / `unknown`），不要强迫模型在不合适的类里硬选。
- **先规则后模型**：明显的关键词/正则可以先走规则，命不中再调 LLM，省调用。
- **`Field(description=...)` 会进 schema**：每个类别写清楚“什么样的问题归这一类”，比在 system prompt 里泛泛描述更有效。
- **路由也要评估**：准备带标签的 query 集看混淆矩阵（哪类最常被误判成哪类）；路由错了，后面检索再好也白搭（评估方法见 03）。

```quiz
多选：关于意图路由（Intent Router）的设计，下面哪些做法是合理的？
- [x] 用结构化输出把结果限制在 `Literal` 枚举里，再用 `temperature=0` 让分类稳定
- [ ] 路由决定后续所有流程，应该用最大、最强的模型
- [x] 保留 `direct_chat` / `unknown` 这样的兜底类
- [x] 明显能用关键词或正则判断的请求先走规则，规则命不中再调 LLM
- [ ] 路由只是一个分类步骤，不需要单独评估，只看最终回答质量即可
> 正确：枚举限制 + 低温度让输出可控；兜底类避免模型硬塞进不合适的类；先规则后模型省调用。
> 错项：路由在每条请求的关键路径上，延迟和成本会被放大，应该用小模型；路由错了后面检索再好也白搭，所以要用带标签的 query 集单独看混淆矩阵。
```

## 四、自测题

> [!question]- 从 Demo 到 Production-Ready 的 RAG 系统，最核心的改变有哪些？
> 核心变化是从“单向 Prompt+Vector”演变为“闭环控制系统”。具体包括四个方面：1. **确定性控制**：用 LangGraph 状态机收敛 Agent 自由度，防止无限死循环；2. **混合检索+Rerank**：使用 BM25 + 向量检索通过 RRF 融合，再经由 Cross-Encoder (如 BGE-Reranker) 将 Top-50 精简至 Top-3~5 极高相关上下文；3. **三层 Guardrails**：输入防注入/PII、过程防超时越权、输出强类型 Pydantic Schema 校验；4. **可观测性与 Eval 闭环**：通过 Trace ID 监控全链路耗时，并集成 RAG Triad 进行 CI/CD 回归测试。
