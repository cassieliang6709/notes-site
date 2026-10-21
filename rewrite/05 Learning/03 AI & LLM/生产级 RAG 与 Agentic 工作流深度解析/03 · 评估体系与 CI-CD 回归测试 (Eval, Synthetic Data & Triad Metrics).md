---
title: 评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)
description: 检索指标、RAG Triad、RAGAS、LLM 评委偏差与 CI 门禁
type: 技术深入
stage: 生产级 AI 架构
updated: 2026-10-22
tags:
  - RAG
  - 评估
---

# 03 · 评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)

> **前置知识**：RAG 的检索与生成链路见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/01 · 文本切片与高级检索 (Chunking, Hybrid Search & Reranker)|01 · 切片与检索]]；了解 pytest 和 CI（持续集成：每次提交代码时自动跑测试）的基本概念。线上 Trace 与延迟监控见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/05 · 状态机架构与链路追踪 (LangGraph, Observability & Timeout)|05 · 状态机与可观测性]]。

> [!abstract] 要点
> - 分两层评：**检索层**（Recall@k、Precision@k、MRR、nDCG，需要标注相关文档）和**生成层**（Faithfulness、Answer Relevancy 等，多用 LLM-as-judge）。
> - RAG Triad（TruLens）三条边：Context Relevance 比 query↔context，Groundedness 比 answer↔context，Answer Relevance 比 answer↔query——分别防检索噪声、幻觉、答非所问。
> - RAGAS 四件套：faithfulness、answer_relevancy、context_precision、context_recall；后两者需要 ground truth。
> - LLM-as-judge 有位置偏差、长度偏差、自我偏好；要用人工标注子集校准。
> - CI 门禁看**相对基线的回退**而不只看绝对阈值，并固定 judge 模型与 temperature。

## 一、评估分层

RAG 的输出质量由检索和生成两段共同决定。只看最终答案，分数掉了也不知道该修哪一段，所以每一层单独有指标。

| 层 | 指标 | 需要什么标注 | 定位什么问题 |
|---|---|---|---|
| 检索 | Recall@k / Hit Rate@k、MRR、nDCG@k、Context Precision / Recall | query → 相关文档 id（或参考答案） | 切片、embedding、BM25、融合、rerank 是否有效 |
| 生成 | Faithfulness / Groundedness、Answer Relevancy | 大多只需 query + context + answer | 幻觉、答非所问、拒答策略 |
| 端到端 | 答案正确率（与参考答案对比）、人工打分 | 参考答案 | 整体可用性 |
| 系统 | P50/P95 延迟、Token 成本、错误率 | 无（来自 Trace，见 05） | 性能回退 |

### 检索指标定义

记某个 query 的检索结果为排好序的列表，相关文档集合为 R（来自人工或合成标注）。以下都是单个 query 的值，对整个评估集取平均即得系统指标。

- **Recall@k**：`|前 k 个结果 ∩ R| / |R|`，相关文档里有多少比例被找回来了。只有 1 个相关文档时即 Hit Rate@k（命中为 1，否则为 0）。RAG 里最重要的检索指标，因为召回阶段漏掉的文档，后面的 Reranker 和 LLM 都看不到。
- **Precision@k**：`|前 k 个结果 ∩ R| / k`，前 k 个里有多少是相关的。衡量塞进 prompt 的噪声比例；k 固定时，相关文档少的 query 天然拿不到高 Precision。
- **MRR**：第一个相关文档排名的倒数，再对所有 query 取平均：$\text{MRR}=\frac{1}{|Q|}\sum_q \frac{1}{\text{rank}_q}$。只关心“第一个对的排第几”，适合只用 top-1 的场景，不反映后面还有没有其他相关文档。
- **nDCG@k**：$\text{DCG@k}=\sum_{i=1}^{k}\frac{rel_i}{\log_2(i+1)}$，再除以理想排序的 DCG；支持分级相关性（0/1/2…）。分母 `log2(i+1)` 让排得越靠后的相关文档贡献越小；除以理想排序（IDCG，把所有相关文档按相关度从高到低排）后落在 0–1 之间，不同 query 之间可比。另一种常见写法把分子换成 `2^rel - 1`，更强调高相关文档，比较结果时要确认用的是同一种。

```python
def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)

def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0

# 对整个评估集取平均即得 Recall@k / MRR
```

Precision@k 和 nDCG@k 的实现与一个数值例子：

```python
import math

def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / k

def dcg(rels: list[int]) -> float:
    return sum(r / math.log2(i + 1) for i, r in enumerate(rels, start=1))

def ndcg_at_k(rels: list[int], all_rels: list[int], k: int) -> float:
    # 理想排序要用该 query 的全部相关文档，而不只是检索到的那些，否则漏召回不会被惩罚
    ideal = dcg(sorted(all_rels, reverse=True)[:k])
    return dcg(rels[:k]) / ideal if ideal > 0 else 0.0

print(precision_at_k(["d3", "d1", "d7", "d2"], {"d1", "d2"}, 3))
rels = [0, 2, 1]                 # 检索结果前 3 名的分级相关性
all_rels = [2, 2, 1]             # 标注里该 query 共有三篇相关文档
print(round(dcg(rels), 3), round(ndcg_at_k(rels, all_rels, 3), 3))
```

输出 `0.3333333333333333` 和 `1.762 0.468`：DCG = 0 + 2/log2(3) + 1/log2(4) ≈ 0 + 1.262 + 0.5；理想排序 [2, 2, 1] 的 DCG ≈ 2 + 1.262 + 0.5 = 3.762；nDCG ≈ 1.762 / 3.762 ≈ 0.468。第 1 名放了不相关文档、另一篇高相关文档没召回，都被扣了分。

```quiz
单选：某个 query 的检索结果依次是 `[d3, d1, d7, d2]`，相关文档集合是 `{d1, d2}`。这个 query 的 Recall@3 和 MRR 分别是多少？
- [x] Recall@3 = 0.5，MRR = 0.5
- [ ] Recall@3 = 0.33，MRR = 0.5
- [ ] Recall@3 = 1.0，MRR = 0.5
- [ ] Recall@3 = 0.5，MRR = 0.25
> 正确：前 3 个里只有 d1 是相关的，覆盖了 2 个相关文档中的 1 个，Recall@3 = 1/2；第一个相关文档 d1 排在第 2 位，MRR = 1/2。
> 错项：0.33 是错用了"相关数 / k"（那是 precision@3）；1.0 是把排第 4 的 d2 也算进了前 3；0.25 是把最后一个相关文档 d2 的排名拿来算，而 MRR 只看第一个相关文档。
```

```quiz
单选：两个检索系统在某个 query 上的 Recall@5 都是 1.0（两篇相关文档都在前 5），但 A 把它们排在第 1、2 位，B 排在第 4、5 位。哪个指标能区分出 A 更好？
- [ ] Recall@5，因为它会给排在前面的文档更高权重
- [x] nDCG@5，因为排名越靠后的相关文档贡献越小
- [ ] Precision@5，因为 A 的前 5 里相关文档更多
- [ ] 都区分不了，两个系统在这个 query 上等价
> 正确：nDCG 的每一项除以 `log2(位置+1)`，同样的相关文档排得越靠后贡献越小，所以 A 的 nDCG 更高（MRR 也能区分）。
> 错项：Recall@5 只看前 5 里有没有，不看位置；两个系统前 5 里都是 2 篇相关，Precision@5 都是 0.4；对只用前几条的 RAG 来说排序位置有实际影响，并不等价。
```

## 二、RAG 三元组评估体系 (RAG Triad Metrics)

RAG 的一次回答涉及三样东西：用户 Query、检索到的 Context、LLM 生成的 Answer。RAG Triad 在这三者之间两两比较，每条边一个指标：

```
        [用户 Query]
       /            \
  (1) Context Relevance  (3) Answer Relevance
     /                \
[检索 Context] ------ [LLM Answer]
       (2) Groundedness
```

1. **Context Relevance (上下文相关性)**：比较 Context 和 Query。检索到的 Context 是否切中用户 Query？（防检索噪声）TruLens 的做法是对每个检索到的 chunk 单独判断它与 query 的相关度再汇总。
2. **Groundedness / Faithfulness (立足度/忠实度)**：比较 Answer 和 Context。LLM Answer 的每一句声明是否能在 Context 中找到推导依据？（防幻觉）做法是先把回答拆成一条条 claim，再逐条到 context 里找支持证据。
3. **Answer Relevance (回答相关性)**：比较 Answer 和 Query。LLM Answer 是否真正解答了用户 Query？（防答非所问）

三条边两两组合即可定位问题：Context Relevance 低 → 查检索；Context 好但 Groundedness 低 → 查 prompt / 模型；两者都好但 Answer Relevance 低 → 查问题理解或路由。

三条都不需要参考答案，所以可以直接在线上流量上跑。它们共同的盲区是**答案本身是否正确**：context 里的信息过期了，回答忠实地复述它，三项都可能很高。要测正确性，仍需要带参考答案的端到端评估。

```quiz
单选：评估发现 Context Relevance 很高，但 Groundedness 很低：检索到的内容是对的，回答里却有大量 context 中找不到依据的说法。应该优先排查哪里？
- [ ] 检索：换 embedding 模型或调 Reranker
- [x] 生成：prompt 是否要求只依据 context 回答，以及模型本身是否爱编
- [ ] 路由：意图分类是否把问题分错了管道
- [ ] 评估集：说明 ground truth 标错了
> 正确：Context 好说明检索没问题；Groundedness 低就是幻觉，问题出在生成这一层（prompt 约束、模型选择）。
> 错项：Context Relevance 低才该查检索；Answer Relevance 低才考虑问题理解或路由；Groundedness 只比较 answer 和 context，根本不需要 ground truth。
```

## 三、RAGAS 指标定义

| 指标 | 计算思路 | 需要 ground truth |
|---|---|---|
| **faithfulness** | 把 answer 拆成若干 claim，判断每条能否由 context 推出；= 被支持的 claim 数 / claim 总数 | 否 |
| **answer_relevancy** | 由 answer 反向生成若干个可能的问题，计算它们与原 question 的 embedding 余弦相似度均值；答非所问或冗余会拉低分数 | 否 |
| **context_precision** | 检索结果中相关的 chunk 是否排在前面；对每个相关位置的 precision@k 取平均（排序敏感） | 是（用参考答案判断相关性） |
| **context_recall** | 把参考答案拆成 claim，看有多少能在检索到的 context 中找到依据 | 是 |

几个指标的细节：

- **faithfulness 例子**：answer 是“Recall@10 为 94.2%，系统上线于 2023 年”，拆成两条 claim；context 只支持第一条，faithfulness = 1/2 = 0.5。
- **answer_relevancy 为什么反向生成问题**：如果回答切题，从它反推出的问题应该和原问题很像；如果回答跑题或塞了大量无关内容，反推出的问题就会偏离。它不检查答案对不对，只检查是否切题。
- **context_precision 公式**：`Σ_{k=1..K} (Precision@k × v_k) / (前 K 个里相关 chunk 的总数)`，v_k 在第 k 个 chunk 相关时为 1、否则为 0。例如检索结果相关性为 [1, 0, 1]：Precision@1 = 1，Precision@3 = 2/3，结果 = (1 + 2/3) / 2 ≈ 0.83；若顺序是 [0, 1, 1]，结果 = (1/2 + 2/3) / 2 ≈ 0.58。相关 chunk 越靠前分越高。

注意：faithfulness 高 ≠ 答案正确——context 本身错了，忠实复述也是错的。所以要配合 context_recall / 端到端正确率一起看。

### 使用 Ragas 框架自动化评估 Python 切片

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset

# 构造评估数据集
eval_data = {
    "question": ["DocQA 系统的召回率是多少？"],
    "answer": ["DocQA 系统的 Recall@10 达到了 94.2%。"],
    "contexts": [["DocQA 系统采用了 BM25 和 Dense Vector 混合检索，Recall@10 达到 94.2%。"]],
    "ground_truth": ["DocQA 系统的 Recall@10 召回率为 94.2%。"]
}

dataset = Dataset.from_dict(eval_data)

# 运行 Ragas 自动化评估
results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)

print(results)
```

> [!note] 版本提示
> 上面是 Ragas 0.1.x 的列名写法。0.2 起推荐 `EvaluationDataset`，字段改为 `user_input` / `response` / `retrieved_contexts` / `reference`，指标也有类形式（如 `Faithfulness()`）。按安装版本查文档。

```quiz
单选：检索结果中 3 个 chunk 的相关性依次是 `[0, 1, 1]`。按 RAGAS 的 context_precision 公式，结果约为多少？
- [ ] 0.67，因为 3 个里有 2 个相关
- [x] 0.58，即 `(1/2 + 2/3) / 2`
- [ ] 0.83，即 `(1 + 2/3) / 2`
- [ ] 1.0，因为所有相关 chunk 都被检索到了
> 正确：只在相关位置累加 Precision@k：第 2 位 Precision@2 = 1/2，第 3 位 Precision@3 = 2/3，再除以相关 chunk 数 2，约 0.58。
> 错项：0.67 是普通的 Precision@3，不看排序；0.83 是相关性为 `[1, 0, 1]` 时的结果；"相关的都检索到了"是 context_recall 关心的事，context_precision 衡量的是相关 chunk 有没有排在前面。
```

## 四、LLM-as-judge 的偏差与对策

**LLM-as-judge**：用一个 LLM 按评分标准（rubric）给另一个模型的输出打分或两两比较。faithfulness、answer_relevancy 这类指标内部都是 LLM 在判断。它便宜、能扩展，但 judge 本身有系统性偏差，分数不能直接当成真值。

| 偏差 | 表现 | 对策 |
|---|---|---|
| 位置偏差 (Position Bias) | 两两比较时偏好第一个（或第二个）答案 | 交换顺序各评一次，不一致记为平局 |
| 长度偏差 (Verbosity Bias) | 偏好更长、更“详细”的答案 | rubric 明确“冗余扣分”；控制长度后再比 |
| 自我偏好 (Self-enhancement) | 偏好与自己同源模型的输出 | judge 与被测模型用不同模型家族 |
| 打分不稳定 | 同一样本多次打分波动 | temperature=0；用二元/少档位（0/1、1–3）代替 1–10；多次取多数 |
| 与人类不一致 | judge 分数和业务方判断对不上 | 抽 50–100 条人工标注，算 judge 与人的一致率，校准 prompt |

位置、长度、自我偏好三类偏差见 Zheng et al., 2023（MT-Bench / Chatbot Arena 论文）。

实践要点：让 judge **先给理由再给分**；给出 rubric 和少量带分示例；能用规则判断的（JSON 合法、是否包含引用、数值是否相等）就别用 LLM。

```quiz
多选：用 LLM-as-judge 两两比较新旧两版回答，下面哪些做法能减轻 judge 的偏差？
- [x] 交换两个答案的顺序各评一次，结果不一致就记为平局
- [x] judge 模型和被测模型使用不同的模型家族
- [ ] 用 1–10 的细粒度打分，区分度更高
- [x] 抽 50–100 条人工标注，计算 judge 与人的一致率，据此校准 prompt
- [ ] 在 rubric 里鼓励"越详细越好"，让 judge 更容易区分
> 正确：交换顺序对付位置偏差；换模型家族对付自我偏好；人工标注子集用来校准 judge 与人类判断的差距。
> 错项：1–10 档位多反而打分不稳定，应该用二元或少档位；鼓励"越详细越好"会放大长度偏差，rubric 应该明确冗余扣分。
```

## 五、测试集构建与 CI/CD 门禁

### 1. 测试集来源

- **合成数据 (Synthetic)**：用 LLM 从文档块生成 (question, ground_truth, 来源 chunk)；可按难度类型分层（单跳事实、多跳推理、需要拒答）。Ragas 提供 testset generator。来源 chunk 就是这条样本的相关文档，天然得到检索指标需要的标注。
- **线上日志回流**：从 Trace 里挑差评、低分、失败的真实 query，人工标注后加入回归集（见 05）。
- **对抗样本**：Prompt Injection、越权请求、知识库外问题（期望拒答），与 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/04 · 三层安全护栏与结构化输出 (Guardrails & Structured Outputs)|04 · 护栏与结构化输出]] 的护栏一起测。

合成数据的坑：问题措辞常常和原文高度重合，会**高估**检索效果——要人工抽检，并混入真实 query。

### 2. CI 门禁设计

- 固定：评估集版本、judge 模型版本、temperature、随机种子。
- 门禁规则：绝对阈值（如 Faithfulness < 0.90 阻断）+ **相对主分支基线回退**（如下降超过 0.03 阻断）。
- 小集合跑在 PR 上（几十条，快），全量集合跑在 nightly。
- 评估结果连同 commit hash 存档，方便回溯“哪次改动让分数掉了”。

```python
# tests/test_rag_regression.py —— pytest 门禁的最小骨架
import json

BASELINE = {"faithfulness": 0.92, "context_recall": 0.85}
MAX_DROP = 0.03

def test_no_regression():
    with open("eval_results.json") as f:   # 由评估脚本产出
        current = json.load(f)
    for metric, base in BASELINE.items():
        assert current[metric] >= base - MAX_DROP, f"{metric} 回退: {current[metric]:.3f} < {base - MAX_DROP:.3f}"
```

实际使用时 BASELINE 应来自主分支上一次的评估结果，而不是写死的常数。

`MAX_DROP` 不能随便取：评估集只有 50 条时，单条样本从 1 变 0 就让均值变动 0.02，几条样本的随机波动就会越过 0.03。样本越少，门禁阈值要越宽，或者对同一配置多跑几次看波动范围再定。

## 六、常见坑

- 只测生成指标，不测检索指标——分数低了不知道是哪一层的问题。
- 测试集太小（几十条）却按 0.01 的差异做决策；样本量小时波动远大于此。
- judge 模型悄悄升级，分数整体漂移，被误判为代码改动的效果。
- 评估集和 few-shot 示例 / 知识库重叠，造成数据泄漏。
- 没有“应拒答”样本，模型越来越爱编答案也测不出来。

## 七、自测题

> [!question]- 在无人工标注标签的情况下，如何构建 RAG 的 CI/CD 自动化回归测试？
> 生产级的做法是结合 **Synthetic Test Dataset 生成** 与 **RAG Triad 评估**。首先利用 LLM 解析业务文档库，自动合成包含 (Query, Context, Ground_Truth) 的合成测试集；然后在 Git CI/CD 流水线（如 GitHub Actions）中运行 Ragas / TruLens 评估脚手架，自动计算 Faithfulness、Context Precision 和 Answer Relevance 三大指标。若新 Commit 导致得分低于阈值（如 Faithfulness < 0.90），自动阻断 Merge。
