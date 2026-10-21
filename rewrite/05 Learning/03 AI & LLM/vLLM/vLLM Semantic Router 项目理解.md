---
title: vLLM Semantic Router 项目理解
tags: [vLLM, LLM-routing, 开源项目, AI-Infra]
description: 按请求内容在多个 LLM 间选模型的路由层：流程、机制、评测与排错
updated: 2026-10-22
source: https://github.com/vllm-project/semantic-router
---

# vLLM Semantic Router 项目理解

> **前置知识**：HTTP 请求与反向代理 / 网关（如 Envoy：负责转发请求的代理服务器）；LLM 服务的 OpenAI 兼容接口（`model` + `messages`）；YAML。推理引擎本身见 [[05 Learning/03 AI & LLM/vLLM/AI Infra新手答疑-vLLM从入门到精通|vLLM 新手答疑]]。

> [!abstract] 要点
> - 应用只调一个模型名，Router 按请求内容选模型并记录理由；目标是质量不降、成本 / 延迟下降。和负载均衡的区别：负载均衡看机器状态，Router 看请求内容。
> - 流程：Signal → Projection → Decision → Algorithm → Model，以 Envoy ExtProc 的方式挂在网关上。
> - 路由在每条请求的必经路径上，所以分类模型用约 300M 的 encoder，Rust 推理嵌在 Go 进程内，把开销压到毫秒级。
> - 调试：`vllm-sr route preview` 只看决策，`route probe` 真发请求并检查空回答 / `finish_reason: length`。
> - 有效性判据：同一批题上质量不低于最强单模型、成本更低（sr-bench），而不是分类器准确率。

- Repo：https://github.com/vllm-project/semantic-router （约 5.9k star，2026-09 仍在活跃开发）
- 文档：https://vllm-sr.ai ｜ Playground：https://app.vllm-sr.ai/playground
- 相关笔记：[[05 Learning/03 AI & LLM/vLLM/vLLM小课堂（一）：如何在vLLM中接入一个模型|vLLM 小课堂（一）]]

## 1. 它解决什么问题

一个服务后面往往有多个模型：小而便宜的、大而贵的、本地部署的、云端 API。不同请求需要的能力差别很大（"今天星期几"和"证明这个定理"），全部发给最强的模型浪费钱和时间，全部发给小模型质量不够。

| 没有 Router | 有 Router |
| --- | --- |
| 所有请求都发给最贵的大模型 | 简单问题交给小模型，难题交给大模型 |
| 路由逻辑写死在应用代码里 | 路由逻辑写在 YAML 配置里，改配置不用改应用 |
| 带 PII 的请求也可能发到云上 | 检测到 PII 就只发给本地模型 |
| jailbreak 请求直接到达模型 | 先检测，再拦截或转到有防护的路径 |
| 换模型要改每个客户端 | 客户端的模型名不变，后面的模型池可以换 |

## 2. 它在系统里的位置

它**不是 AI Gateway**，是 Gateway 之上的一个决策层。

```mermaid
flowchart LR
    C[Client<br/>model=auto] --> E[Envoy]
    E <-->|ExtProc gRPC| R[Semantic Router<br/>Go]
    R --> M1[小模型 qwen3-8b]
    R --> M2[大模型 qwen3-32b]
    R --> M3[云端 API]
    E --> M1 & M2 & M3
```

- Envoy 负责网络转发：TLS、连接、负载均衡。
- Router 以 **Envoy ExtProc**（External Processing）的方式挂在 Envoy 上：Envoy 收到请求后先交给 Router，Router 改写请求头和 body（比如把 `model` 字段改成选中的模型），再由 Envoy 转发。
- Router 会写一个 header `x-vsr-selected-model` 作为记录。

**ExtProc 怎么工作**：Envoy 处理一个 HTTP 请求时分几个阶段（请求头、请求体、响应头、响应体）。配置了 ExtProc 后，Envoy 在每个阶段通过一条 gRPC 双向流把内容发给外部服务，等它回复"原样放行 / 修改后放行 / 直接返回某个响应"再继续。Router 主要在**请求体**阶段工作：读 `messages` 做分类，改写 `model` 字段和 header；在响应阶段可以记录结果、写语义缓存。好处是网络层的东西（TLS、重试、负载均衡）全留给 Envoy，Router 只管决策；代价是每个请求多一次进程间 gRPC 往返。

**和 llm-d 的分工**（常被问到）：

| | Semantic Router | llm-d |
| --- | --- | --- |
| 决定 | 用**哪个模型 / 模型池** | 用池子里**哪个副本（Pod）** |
| 依据 | 请求内容、策略、语义特征 | 负载、prefix cache 命中、副本健康状态 |

先由 Router 选定模型池，llm-d 再在池内挑副本。两者不做同一个决定。

```quiz
单选：一条请求经过 Semantic Router 和 llm-d，最终落到 `qwen3-8b` 的第 3 个 Pod 上。下面哪种分工描述是对的？
- [ ] Semantic Router 根据 Pod 负载选中第 3 个 Pod，llm-d 再决定用哪个模型
- [x] Semantic Router 根据请求内容选中 `qwen3-8b` 这个模型池，llm-d 再根据负载、prefix cache 命中等在池内选中第 3 个 Pod
- [ ] 两者都在做"选哪个模型"，部署一个就够了
- [ ] Semantic Router 就是 AI Gateway，负责 TLS 和负载均衡
> 正确：Router 看请求内容和策略决定用哪个模型（池），llm-d 看副本状态决定用哪个副本，两者不做同一个决定。
> 错项：第一项把两者的职责颠倒了；Router 不是 Gateway，TLS、连接、负载均衡由 Envoy 负责，Router 是挂在 Envoy 上（ExtProc）的决策层。
```

## 3. 核心流程：Signal → Projection → Decision → Algorithm → Model

| 阶段 | 做什么 | 例子 |
| --- | --- | --- |
| **Signal** | 从请求里提取特征 | 领域（数学/代码/商业）、复杂度、关键词、embedding 相似度、输入模态、jailbreak、PII |
| **Projection** | 把几个 signal 合成一个分数或等级 | 把 safety + hazard 加权合成一个 risk 等级 |
| **Decision** | 用 `AND / OR / NOT` 规则匹配路由，多条命中时选出一条 | `domain == business` → business 路由 |
| **Algorithm** | 在这条路由的候选模型里选一个，或者让多个模型协作 | static、Elo、Hybrid；Fusion（多模型作答 + judge） |
| **Plugin** | 在选中的路径上附加处理 | 语义缓存、Memory、RAG、上下文压缩、Shadow Dispatch |

### Signal 是怎么算出来的

- **分类类 signal**（领域、jailbreak、modality 等）：把请求文本送进一个 encoder（BERT / ModernBERT 这类双向 Transformer），取句子表示（如 `[CLS]` 位置的向量）过一个线性层 + softmax，得到每个类别的概率。encoder 只做一次前向、不生成文本，几百 M 参数在 CPU / 小 GPU 上就能做到毫秒级。
- **PII**：做 **token 级分类**（每个 token 标成"人名 / 电话 / 邮箱 / 非 PII"等），而不是整句分类，这样能定位并打码具体片段。
- **embedding 相似度**：把请求编码成向量，和每条路由预先配置的示例句向量算余弦相似度，超过阈值就算命中。适合"写不出关键词规则，但能举几个例子"的场景。
- **关键词 / 复杂度**：规则或启发式（长度、是否含代码块等），成本最低。

### Algorithm：Elo 选模型

当一条路由有多个候选模型时，`Elo` 算法给每个模型维护一个评分 R，按历史对比结果（哪个模型的回答更好，来自用户反馈或 judge）更新：

$$E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}},\quad R_A \leftarrow R_A + K\,(S_A - E_A)$$

E_A 是按当前评分预期 A 赢的概率，S_A 是实际结果（赢 1、平 0.5、输 0）。爆冷（低分模型赢了高分模型）时评分变化大，符合预期时变化小。选择时在评分和成本之间权衡。

### 语义缓存（plugin）

把请求的 embedding 和缓存里历史请求的 embedding 比较，余弦相似度超过阈值就直接返回缓存的回答，不调模型。
- **取舍**：阈值低，命中率高、省钱，但"问法相近、意思不同"的请求（"北京今天天气" vs "上海今天天气"）会错误命中；阈值高则命中率低。和时间相关、和用户相关的问题不应该进缓存。

### 多条路由同时命中怎么办（Decision 规则）

1. 先比 `tier`：数字小的优先。
2. 同一 tier 内，有条件的路由排在兜底路由（catch-all）前面。
3. 再按 `routing.strategy`：`priority` 比优先级数字；`confidence` 比置信度。只有所有候选的分数是**同一种**时才比 confidence，否则退回 priority。
4. Signal 出错时结果是 **unknown**，不当成 0 或 false。`on_unknown` 配置决定这时跳过路由、照样匹配，还是直接拒绝请求。

```quiz
单选：一条请求同时命中两条路由：safety 路由（`tier: 1`，`priority: 50`）和 business 路由（`tier: 2`，`priority: 200`），`routing.strategy` 为 `priority`。最终哪条路由胜出？
- [x] safety 路由，因为先比 tier，数字小的优先
- [ ] business 路由，因为它的 priority 数字更大
- [ ] 两条都执行，请求被同时发给两个模型
- [ ] 结果是 unknown，按 `on_unknown` 配置处理
> 正确：Decision 规则先比 `tier`，tier 不同就直接决定，根本轮不到比 priority。这也是为什么 jailbreak 检测为真时 safety 路由能压过业务路由。
> 错项：priority 只在同一 tier 内才比较；多条命中时只选出一条；unknown 是 signal 出错时的结果，与多条命中无关。
```

## 4. 走一条请求（trace）

配置（摘自 `config/config.yaml`，有删减）：

```yaml
decisions:
  - name: static_business_route
    priority: 200
    tier: 2
    rules:
      operator: AND
      conditions:
        - type: domain
          name: business
    modelRefs:
      - model: qwen3-8b
        use_reasoning: false
    algorithm:
      type: static
    plugins:
      - type: shadow_dispatch      # 抽样复制一份请求给 qwen3-32b 做对比
        configuration:
          model: qwen3-32b
```

请求（trace 里的分数如 `p = 0.91` 为示意值）：`{"model": "auto", "messages": [{"role":"user","content":"帮我写一份季度销售复盘提纲"}]}`

| 步骤 | 发生什么 | 状态 |
| --- | --- | --- |
| 1 | Envoy 收到请求，交给 Router（ExtProc） | `model = auto` |
| 2 | Signal：domain 分类器（Vela-Domain） | `domain = business, p = 0.91` |
| 3 | Signal：jailbreak / PII 检测 | `jailbreak = false, pii = none` |
| 4 | Decision：`static_business_route` 的条件 `domain == business` 满足 | 命中 1 条路由，tier 2 |
| 5 | Algorithm：`static`，候选只有一个 | 选中 `qwen3-8b`, reasoning 关闭 |
| 6 | Router 改写 body 和 header | `model = qwen3-8b`, `x-vsr-selected-model: qwen3-8b` |
| 7 | Plugin：Shadow Dispatch 抽中这条请求 | 异步把副本发给 `qwen3-32b`，结果只写进 Replay，不影响用户收到的回答 |
| 8 | Envoy 转发给 qwen3-8b，返回结果 | 用户拿到 8B 的回答 |
| 9 | Replay 记录：每个 signal 的值、命中的路由、选择原因 | 可以用 `vllm-sr route preview` 复查 |

如果第 3 步 `jailbreak = true`，而且配置了 safety 路由（tier 数字比 business 路由小），就会是 safety 路由胜出：把请求转到有防护的路径，或者直接拦截。v0.4 里 safety 路由还能覆盖客户端指定的模型。

## 5. 技术栈和代码结构

| 目录 | 语言 | 内容 |
| --- | --- | --- |
| `src/semantic-router/` | Go | 主程序。`pkg/extproc` 对接 Envoy，`pkg/classification` 负责 signal，`pkg/decision` 负责规则匹配，`pkg/selection` 和 `pkg/looper` 负责选模型和多模型协作，`pkg/cache` 是语义缓存 |
| `candle-binding/` | Rust | 用 Hugging Face Candle 跑 BERT/ModernBERT 分类模型，通过 FFI 给 Go 调用 |
| `onnx-binding/` `openvino-binding/` | Rust/C++ | 其他推理后端 |
| `src/vllm-sr/` | Python | CLI：`vllm-sr serve / route preview / route probe` |
| `training/` | Python | 训练 router 用的分类模型 |
| `dashboard/` | TS/React | 管理界面、Playground |
| `deploy/` | Helm / Operator | K8s 部署 |
| `config/recipes/` | YAML | 预置方案：accuracy、balance、privacy、agent 等 |
| `bench/` | Python | sr-bench 评测 |

**为什么分类用 Rust 而不是 Python**：分类在每个请求的必经路径上，要求低延迟。如果分类模型跑在单独的 Python 服务里，每个请求要多一次网络调用和序列化；Go 通过 FFI（Foreign Function Interface，直接调用编译好的 C ABI 函数）在同一进程内调 Rust 写的推理代码，省掉这次跨进程往返，也不用多维护一个服务。

## 6. 自研模型（Hugging Face: `llm-semantic-router`）

- **Vela 1.0**：15 个 307M 的 encoder，每个负责一种 signal，包括 Domain、Feedback、Modality、FactCheck、Guard（jailbreak）、Safety、Hazard、Shield、PII、Halu（幻觉）、Embedding、Reranker、Omni（多模态 embedding）。
- **Decision 1.0**：6 个 decoder（0.6B–9B：Kai、Lex、Eos、Sol、Nox、Lux），输入一组候选选项，输出每个选项的概率分布。模型已发布，**还没接进 Router**，这是 v0.5 的工作。

**为什么 signal 用 encoder、决策用 decoder**：signal 是固定类别的分类，encoder 双向看完整句、一次前向出结果，又小又快；"在若干候选里选一个"需要理解候选的描述并比较，decoder 更灵活，但更慢更大，所以单独作为可选的一层。

## 7. 版本线

| 版本 | 时间 | 重点 |
| --- | --- | --- |
| 项目发布 | 2025-09 | 按领域分类选模型，决定是否开 reasoning |
| v0.1 Iris | 2026-01 | 第一个正式版 |
| v0.2 Athena | 2026-03 | Signal-Decision 架构 |
| v0.3 Themis | 2026-06 | 有状态路由、DSL、Replay、fleet simulator |
| v0.4 Hermes | 2026-09（发布中） | 虚拟模型名对应 MoM recipe；Vela / Decision 模型；Fusion、Workflows；Shadow Dispatch；sr-bench |
| v0.5 Ariadne | 下一版 | 见下 |

## 8. Roadmap（v0.5 Ariadne）

总纲：[issue #2287](https://github.com/vllm-project/semantic-router/issues/2287)。按 7 个 Workgroup 推进：

| Workgroup | v0.5 方向 |
| --- | --- |
| MoM & Routing | 可移植、带版本的 MoM：模型池 + recipe + 评测结果打包在一起 (#2971) |
| Router Models & Runtime | 提高 Vela / Decision 质量，降低 Decision 推理成本 (#3194, #4084) |
| Data Plane & Networking | `/v1/messages`、`/v1/chat/completions`、`/v1/responses` 三个接口 GA (#2358) |
| Agentic & Context | 长时间 agent 任务的上下文优化 (#2984) |
| Evaluation & Quality | SR Bench 2.0：评测完整 agent workflow 和多轮会话 |
| Enterprise & Environment | 配置的版本化激活和回滚 (#2326) |
| DevEx & Ecosystem | 从第一个请求到修改 recipe 的引导流程 (#2690) |

**明确不做**：多租户配额、计费、virtual API key、agent 执行引擎。

## 9. 怎么判断路由有没有用（sr-bench）

不看分类器准确率，看这个：**同一批题目上**，mixture 的质量是否不低于最强的单个模型，同时成本更低。

- 成本节省 = `100 × (1 − mixture 成本 / baseline 成本)`
- baseline 是在同一批题目上表现最好的**单个**模型，不是每题挑最优的 oracle。
- 没跑到或没打分的题不算 0 分，要单独报告覆盖率。

```quiz
多选：按 sr-bench 的思路评估一个路由方案是否有效，下面哪些做法是对的？
- [ ] 只要 domain 分类器的准确率足够高，路由就是有效的
- [x] 在同一批题目上，比较 mixture 和表现最好的单个模型：质量不低于它、成本更低才算有效
- [ ] baseline 应该取"每道题都挑出最优模型"的 oracle，这样对比最严格
- [x] 没跑到或没打分的题不算 0 分，而是单独报告覆盖率
> 正确：判据是端到端的质量和成本，对比对象是同题上最强的单个模型。
> 错项：分类器准确率高不代表路由后整体质量和成本更好；baseline 是最强的单个模型，不是每题挑最优的 oracle，oracle 是实际系统达不到的上界。
```

## 10. 多轮 / agent 场景的坑

对话中途换模型会丢掉 prefix cache（新模型要把整段历史重新 prefill 一遍，长对话时首 token 延迟和成本都会上升），不同模型的工具调用格式和风格也不同，上下文会不连贯。所以：

- 默认**同一个会话固定一个模型**（需要同时带 `x-session-id` 和 `x-conversation-id` 两个 header，只带一个不生效）。
- 只有配置了明确的升级策略才换模型。"更便宜"本身不是换模型的理由。

## 11. 排查错误路由

按顺序检查，停在第一个不符合预期的阶段：

```
signal → decision → algorithm / model → plugin → endpoint → fallback → final model
```

1. `vllm-sr route preview`：只跑 signal 和 decision，不调模型，看它会选哪条路由、为什么。
2. `vllm-sr route probe`：真的发一次请求。HTTP 200 不算成功，还要检查回答是否为空、是否只有 reasoning、是否 `finish_reason: length`。

## 12. 参与贡献

- Slack：vLLM Slack 的 `#semantic-router` 频道
- 社区会：APAC 场在每月第二个周三，北京时间 9:00–10:00
- 可以直接接的 issue：带 `accepted` + `ready-for-dev` 标签
- 入口文档：`CONTRIBUTING.md`、`AGENTS.md`
