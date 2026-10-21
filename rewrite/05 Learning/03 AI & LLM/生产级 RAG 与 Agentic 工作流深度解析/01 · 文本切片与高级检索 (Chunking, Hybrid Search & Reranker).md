---
title: 文本切片与高级检索 (Chunking, Hybrid Search & Reranker)
description: chunk 取舍、BM25+向量混合检索、RRF 与重排
type: 技术深入
stage: 生产级 AI 架构
updated: 2026-10-22
tags:
  - RAG
---

# 01 · 文本切片与高级检索 (Chunking, Hybrid Search & Reranker)

> **前置知识**：RAG 的整体链路见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/00 · 生产级 AI 架构全景图 (Architecture Overview)|00 · 全景图]]；embedding（把文本映射成向量，语义相近的文本向量也相近）和向量相似度（点积 / cosine）的基本概念。

> [!abstract] 要点
> - 切片是“完整性 vs 精准度”的取舍：常见起点 256–1024 tokens、overlap 10–20%，按 token 计，优先按结构切，再用评估集调参。
> - BM25 管“字面精确匹配”（型号、错误码、人名），Dense 管“语义泛化”，两者互补 → 混合检索。
> - 两路分数量纲不同，**RRF** 只看排名（`1/(k+rank)` 求和，k=60），不需要归一化；加权线性融合要先归一化，对分数分布敏感。
> - 召回漏斗：每路 Top-20~100 → 融合 → Cross-Encoder Rerank → Top-3~10 进 prompt。Bi-Encoder 快、可预计算，用于召回；Cross-Encoder 准、贵，只用于精排。
> - HNSW 三个旋钮：`M`（图的度）、`efConstruction`（建图质量）、`efSearch`（查询召回 vs 延迟）。

## 一、文本切片策略 (Chunking Strategies)

**Chunk** 是检索的最小单位：文档被切成一段段，每段单独算 embedding、单独建 BM25 索引，检索返回的就是这些段。切片要解决两个问题：embedding 模型有最大输入长度；LLM 的上下文窗口有限，只能放进少数几段。

### 1. 三种切法

| 策略 | 机制 | 优点 | 痛点 |
|---|---|---|---|
| 固定长度 (Fixed-size) | 例如每 500 tokens 一切，50 tokens 重叠 | 简单、可预测、速度快 | 机械截断，可能把一句话或一个 Markdown 表格切成两半，损坏语义 |
| 按结构 (Structure-Aware) | 提取 Markdown `#`/`##`/`###` 标题层级，或 HTML 的 `<article>`、`<section>`、`<p>` 标签；`RecursiveCharacterTextSplitter` 按 `\n\n`→`\n`→空格 逐级回退也属此类 | 边界贴合作者的语义单元 | 依赖文档格式干净；章节长度不均 |
| 语义切片 (Semantic) | 计算相邻句子的 embedding 相似度，相似度**陡降**（距离超过阈值，说明主题转变）处切开 | 主题内聚 | 每句都要算 embedding，慢；阈值难调 |

**递归切分**的工作方式：给一个分隔符优先级列表（默认 `["\n\n", "\n", " ", ""]`）。先按段落 `\n\n` 切；切出的某段仍超过 `chunk_size`，就对这一段改用下一级分隔符 `\n` 再切，还超就按空格，最后按单个字符硬切。切完后再把相邻的小段合并，直到接近 `chunk_size`。效果是“能在段落边界断就不在句中断”。中文文本里空格很少，要把 `"。"`、`"！"`、`"？"` 等加进分隔符列表，否则一大段中文会直接退化成按字符硬切。

**语义切分**的工作方式：先切成句子，对每句（或相邻几句组成的小窗口）算 embedding，计算相邻两句的余弦距离；距离超过某个阈值（常用全文距离分布的某个百分位，如 95 分位）的位置视为主题切换点，在那里断开。代价是入库时每句都要过一次 embedding 模型，而且切出的 chunk 长度不受控，可能出现很长或很短的块。

### 2. 参数取舍

| 参数 | 常见区间 | 调大 | 调小 |
|---|---|---|---|
| `chunk_size` | 256–1024 tokens（FAQ/短问答偏小，叙述性长文偏大） | 上下文更完整，但 embedding 被多个主题“平均”，检索变钝；占 prompt 预算 | 检索更精准，但答案可能被切碎、缺前因后果 |
| `chunk_overlap` | chunk_size 的 10–20% | 降低“答案正好跨边界”的概率 | 索引更小、重复更少 |

为什么太大会“稀释”：一个 chunk 只有一个向量。chunk 里同时讲了 A、B、C 三件事，它的向量大致落在三者之间，和“只问 A”的 query 的相似度就比不过一个只讲 A 的短 chunk。另一方面，top-k 个大 chunk 会很快占满上下文窗口：5 个 1000-token 的 chunk 就是 5000 tokens，留给对话历史和回答的空间变少，费用也按 token 线性增长。

为什么太小会丢上下文：一句“它的保修期是两年”单独成块，检索也许能命中，但“它”指什么已经被切到别的块里，LLM 拿到这句也答不对。

- chunk_size 必须小于 embedding 模型的最大输入长度，否则会被**静默截断**。
- **按 token 而不是字符计**：模型的长度上限和计费都按 token 算。LangChain 的 `chunk_size` 默认按**字符**计（`length_function=len`），不是 token；中文 1 个 token 大约对应 1–2 个汉字，随 tokenizer 变化。要按 token 切，可以用 `RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)`，或者把 `length_function` 换成 embedding 模型自己的 tokenizer 计数。
- overlap 是重复存储：overlap=20% 意味着索引大约多 20% 的文本，检索结果里相邻两块也会有重复内容。
- “小块检索 + 大块生成”的矛盾，用父子文档解决，见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/02 · 多模态 RAG 与父子文档检索 (Multimodal RAG & Parent-Doc)|02 · 上下文组装与多模态]]。

```quiz
多选：关于切片参数，下面哪些说法正确？
- [x] `chunk_size` 调大后上下文更完整，但一个 chunk 的 embedding 会被多个主题"平均"，检索变钝
- [x] 适当的 `chunk_overlap` 能降低答案正好落在两个 chunk 边界上的概率
- [ ] chunk 超过 embedding 模型的最大输入长度时，模型会自动拆成多个向量，不会丢内容
- [x] LangChain 的 `chunk_size` 默认按字符数计，不是按 token 数
- [ ] `chunk_size` 越小越好，因为检索越精准，回答质量也一定越高
> 正确：chunk 大小是"完整性 vs 精准度"的权衡；overlap 专门处理跨边界问题；LangChain 默认 `length_function=len`，按字符计。
> 错项：超长 chunk 会被静默截断，尾部内容永远检索不到；chunk 太小虽然检索精准，但答案可能被切碎、缺前因后果，回答质量不一定更高。
```

## 二、召回：BM25 与 Dense Retrieval

### 1. BM25

BM25 是经典的**稀疏检索**打分函数：把 query 拆成词，对每个词看它在文档里出现了几次、这个词有多罕见、文档有多长，加权求和。

$$\text{score}(D,Q)=\sum_{q_i\in Q}\text{IDF}(q_i)\cdot\frac{f(q_i,D)\,(k_1+1)}{f(q_i,D)+k_1\left(1-b+b\cdot\frac{|D|}{\text{avgdl}}\right)}$$

- $f(q_i,D)$：词频；$|D|$：文档长度；avgdl：平均文档长度。
- **IDF（逆文档频率）**：词越罕见权重越高。Lucene / Elasticsearch 用 `IDF = ln(1 + (N - n + 0.5) / (n + 0.5))`，N 是文档总数，n 是包含该词的文档数。N=1000 时，n=1 的词 IDF≈6.50，n=100 时≈2.30，n=900 时≈0.11。“的”“是”这种几乎每篇都有的词贡献接近 0，错误码 `E1042` 这种只出现几次的词权重很高，这正是 BM25 擅长精确匹配的原因。`rank_bm25` 的 `BM25Okapi` 用不加 1 的版本，出现在一半以上文档里的词 IDF 会变成负数，库里用 `epsilon` 乘平均 IDF 兜底。
- **$k_1$：词频饱和**。词频项 `f·(k1+1)/(f+k1·…)` 随 f 增大趋于上限 `k1+1`，而不是线性增长。取 k1=1.2、文档长度等于平均长度时：f=1 → 1.0，f=2 → 1.375，f=5 → 1.774，f=10 → 1.964，上限 2.2。一个词出现 10 次只比出现 1 次多拿不到一倍分，堆关键词的文档拿不到不成比例的高分。常用 1.2–2.0（Lucene / Elasticsearch 默认 1.2；`rank_bm25` 的 `BM25Okapi` 默认 1.5）。越大，词频重复的收益越久才饱和。
- **$b$：长度归一化强度**，默认 0.75；b=0 不做长度惩罚，b=1 完全按长度归一化。长文档天然包含更多词、更多重复，不惩罚的话长文档总是占便宜。同样 f=3、k1=1.2、b=0.75：文档长度是平均的 0.5 倍时词频项≈1.76，等于平均时≈1.57，2 倍时≈1.29。
- 中文必须先**分词**（jieba 等），否则按空格 split 整句只是一个 token。

```quiz
单选：用 BM25（k1=1.2）检索时，一篇文档把关键词"退款"重复堆了 50 次，另一篇正常写了 3 次（两篇长度相同）。下面哪个说法最准确？
- [ ] 堆词那篇的"退款"得分大约是另一篇的 16 倍，BM25 无法防御关键词堆砌
- [x] 词频项有上限 `k1+1`，3 次时已接近饱和，50 次只比 3 次略高
- [ ] BM25 会识别重复词并把堆词文档降权到 0
- [ ] 两篇得分完全相同，因为 BM25 只看词是否出现，不看次数
> 正确：词频项 `f·(k1+1)/(f+k1·长度因子)` 随 f 增大趋近 `k1+1 = 2.2`，3 次约 1.57，50 次约 2.15，差距远小于次数之比。
> 错项：线性增长是 TF-IDF 的原始做法，BM25 的 k1 正是为了让它饱和；BM25 没有"识别作弊"的机制，只是收益递减；它也不是二值匹配，次数仍然有影响，只是影响有上限。
```

```python
# pip install rank_bm25 jieba
import jieba
from rank_bm25 import BM25Okapi

corpus = [
    "DocQA 系统采用了 BM25 和 Dense Vector 混合检索",
    "Agent 框架采用了记忆分层管理机制",
    "服务器 CPU 平均使用率为 45%",
]
tokenized = [list(jieba.cut(doc)) for doc in corpus]
bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

query = list(jieba.cut("混合检索 BM25"))
print(bm25.get_scores(query))              # 每篇文档的分数 (numpy array)
print(bm25.get_top_n(query, corpus, n=2))  # 直接返回 top-n 原文
```

### 2. Dense Retrieval 与 Bi-Encoder

**Dense Retrieval（稠密检索）**：用一个 embedding 模型把 query 和每个文档分别编码成一个固定维度的向量（如 512 维），用向量相似度排序。“分别编码”的结构叫 **Bi-Encoder**：文档向量和 query 无关，可以离线算好存进向量库，查询时只需编码 query 再做一次最近邻搜索。它能匹配“换了说法但意思相同”的文本（“怎么退货”↔“退款流程”），这是 BM25 做不到的；代价是对罕见专有名词、编号、数字不敏感，因为这些在向量里只是被“平均”进去的一小部分信息。

```python
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
doc_emb = encoder.encode(corpus, normalize_embeddings=True)   # 离线预计算、入库
q_emb = encoder.encode(["混合检索怎么做？"], normalize_embeddings=True)
scores = q_emb @ doc_emb.T   # 归一化后点积 = cosine similarity
```

- 归一化后 cosine 与 inner product 等价；向量库的距离度量要和训练时一致。
- 部分模型（如 BGE、E5）对 query 有推荐的指令前缀，查模型卡，不加会掉点。

### 3. ANN 索引：HNSW 参数

向量多了以后，逐个算相似度（暴力 Flat 检索）太慢，于是用 **ANN（近似最近邻）索引**，用少量召回损失换数量级的速度。**HNSW** 是最常用的一种：把向量连成多层的“邻近图”，上层稀疏、下层稠密；查询时从顶层入口开始，每层贪心地走向离 query 更近的邻居，再下到更稠密的一层继续，最后在底层的候选集合里取 top-k。

| 参数 | 含义 | 调大的效果 |
|---|---|---|
| `M` | 每个节点在每层保留的最大邻居数（图的度），常见 16–64 | 召回↑、内存↑、建索引变慢 |
| `efConstruction` | 建图时候选队列大小，常见 100–500 | 图质量↑（召回↑），建索引变慢；查询速度基本不受影响 |
| `efSearch`（`ef`） | 查询时候选队列大小，必须 ≥ top-k | 召回↑、延迟↑；**唯一能在线上动态调**的旋钮 |

其它索引：IVF（先聚类，查 `nprobe` 个簇）+ PQ（量化压缩）适合超大规模省内存；数据量几万条以内暴力 Flat 检索就够了。

```quiz
单选：HNSW 索引已经上线，现在发现召回率偏低，希望不重建索引就提升召回（可以接受延迟变高）。应该调哪个参数？
- [ ] 调大 `M`
- [ ] 调大 `efConstruction`
- [x] 调大 `efSearch`
- [ ] 把 BM25 的 `b` 调成 0
> 正确：`efSearch` 是查询时的候选队列大小，调大后召回上升、延迟上升，而且是唯一能在线上动态调的旋钮。
> 错项：`M` 和 `efConstruction` 都作用在建图阶段，改了要重建索引；BM25 的 `b` 控制的是长度归一化，与向量索引的召回无关。
```

## 三、混合检索 (Hybrid Search) & RRF 融合

**混合检索**：BM25 和向量检索各跑一遍，把两份结果合并成一份。两路的错误类型不同（一个漏同义改写，一个漏精确编号），合并后召回率通常高于任意单路。

难点在合并：BM25 分数无上界、cosine 在 [-1,1]，直接加权求和需要先归一化且对分布敏感。**RRF（Reciprocal Rank Fusion，Cormack et al., 2009）只用排名**：

$$RRF\_Score(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

- $r_m(d)$：文档 d 在第 m 路结果中的排名（从 1 开始）；没出现在某路就不贡献分数。
- $k=60$ 是原论文的经验值：k 越大，头部与尾部的差距越平缓，单一路的第 1 名不至于“一票定胜负”。k=60 时第 1 名得 1/61≈0.0164，第 10 名得 1/70≈0.0143，差距不大；所以**在多路都排得靠前**的文档才会胜出。

为什么用排名而不是原始分数：同一个 query 下 BM25 可能给出 12.0、11.5、3.0，换一个 query 可能是 45、44、43；cosine 常常挤在 0.75–0.85 的窄区间里。分数的绝对值和分布每个 query 都不一样，跨路相加没有稳定含义。排名对任何单调变换都不变，不需要调参也不需要归一化。代价是丢掉了“差距”信息：某一路第 1 名远远领先第 2 名，RRF 也只当它是“第 1 名”。

```python
def reciprocal_rank_fusion(results_list: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    # RRF 算法：将多个检索源（如 BM25 与 Dense Vector）的排序结果进行融合。
    rrf_score = {}
    for docs in results_list:
        for rank, doc_id in enumerate(docs):
            if doc_id not in rrf_score:
                rrf_score[doc_id] = 0.0
            rrf_score[doc_id] += 1.0 / (k + rank + 1)  # enumerate 从 0 开始，所以 +1

    # 按 RRF 得分降序排列
    sorted_docs = sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs

# 例：reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
# b 在两路都靠前 → 排第一
```

这个例子的实际输出：b 0.03252（1/62 + 1/61）、a 0.03227（1/61 + 1/63）、d 0.01613、c 0.01587。a 虽然在第一路排第 1，但第二路只排第 3，总分仍略低于两路分别第 2、第 1 的 b。

**加权线性融合**：`score = α·norm(dense) + (1-α)·norm(bm25)`，先把每路分数归一化到 [0,1]（常用 min-max：`(s - min) / (max - min)`，或 z-score），再按权重 α 相加。它保留了分数差距，在有评估集调 α 时可能比 RRF 更好；坑在于归一化放大或压缩差距：

```python
def min_max(scores: dict[str, float]) -> dict[str, float]:
    lo, hi = min(scores.values()), max(scores.values())
    return {d: (s - lo) / (hi - lo) if hi > lo else 1.0 for d, s in scores.items()}

bm25 = {"a": 12.0, "b": 11.5, "c": 3.0}
dense = {"a": 0.82, "b": 0.80, "d": 0.79}
nb, nd = min_max(bm25), min_max(dense)
print({d: round(v, 3) for d, v in nd.items()})   # 0.82 vs 0.79 这么小的差距被拉成 1 vs 0
alpha = 0.5
fused = {d: alpha * nd.get(d, 0.0) + (1 - alpha) * nb.get(d, 0.0) for d in bm25.keys() | dense.keys()}
print(sorted(((d, round(s, 3)) for d, s in fused.items()), key=lambda x: -x[1]))
```

输出：

```
{'a': 1.0, 'b': 0.333, 'd': 0.0}
[('a', 1.0), ('b', 0.639), ('c', 0.0), ('d', 0.0)]
```

向量相似度 0.79 的 d 和 0.82 的 a 其实很接近，min-max 后一个是 0 一个是 1；d 在向量这一路的贡献直接消失。另外 min/max 由当前这批候选决定，候选集一变，同一文档的归一化分数也变。

| 融合方式 | 需要分数归一化 | 可调参数 | 适用 |
|---|---|---|---|
| RRF | 否 | k | 默认首选，各路分数不可比时 |
| 加权线性 `α·dense + (1-α)·bm25` | 是（min-max / z-score） | α | 有评估集可以调 α 时 |
| 直接交给 Reranker | 否 | 每路 top-k | 两路 union 后统一精排 |

```quiz
单选：融合 BM25 和向量检索两路结果时，为什么 RRF 通常比"直接把两路分数相加"更省心？
- [ ] RRF 会重新调用 embedding 模型，给每篇文档算一个更准的分数
- [x] 两路分数量纲不同（BM25 无上界、cosine 在 -1 到 1），RRF 只看排名，不需要先做归一化
- [ ] RRF 只保留两路都出现的文档，自动过滤噪声
- [ ] RRF 的 k 越小越好，能让每路的第 1 名直接胜出
> 正确：RRF 每篇文档的分数是各路 `1/(k + 排名)` 之和，只依赖排名，所以分数不可比也能融合。
> 错项：RRF 不重新打分；只在一路出现的文档也会得分，只是那一路贡献为 0；k 越大头尾差距越平缓，取 60 正是为了避免单路第 1 名"一票定胜负"。
```

```quiz
单选：用 min-max 归一化后做 `0.5·dense + 0.5·bm25` 加权融合，向量相似度分别为 0.82、0.80、0.79 的三篇文档，归一化后会怎样？
- [x] 变成 1、约 0.33、0，原本很小的差距被拉成最大差距
- [ ] 保持 0.82、0.80、0.79 不变，min-max 只作用于 BM25
- [ ] 全部变成 1，因为它们都很相关
- [ ] 变成 0.33、0.33、0.33，三篇平分权重
> 正确：min-max 把当前候选里的最小值映射到 0、最大值映射到 1，0.03 的原始差距被放大成 1，排在最后的那篇在向量这一路的贡献直接归零。
> 错项：两路都要归一化，否则量纲不一致；只有最大值等于最小值时才会全部变成同一个值；min-max 是线性映射，不会把不同分数变成相同。
```

## 四、重排模型 (Reranker)

**Reranker**：拿召回阶段的几十个候选，对每个 (query, 文档) 对重新打一个更准的相关性分数，再按新分数排序，只保留前几名进 prompt。

### 1. Bi-Encoder vs Cross-Encoder

| | Bi-Encoder（召回） | Cross-Encoder（精排） |
|---|---|---|
| 输入 | Query、Doc 分别编码成向量 | (Query, Doc) 拼接后一起过 Transformer |
| 交互 | 只在最后点积 | 每一层都有 Query↔Doc 的 cross-attention |
| 能否预计算 | 能，Doc 向量离线入库 | 不能，每对都要实时前向 |
| 成本 | 一次 ANN 查询，毫秒级 | O(候选数) 次前向 |
| 精度 | 较低 | 较高 |
| 典型用法 | 从百万级里召回 Top-50~100 | 把 Top-50 精排到 Top-3~10 |

为什么 Cross-Encoder 准：Bi-Encoder 要把整篇文档压缩成一个向量，而且压缩时不知道 query 是什么，只能保留“大意”。Cross-Encoder 把 `[CLS] query [SEP] doc` 拼成一条序列，query 的每个 token 在每一层都能 attend 到 doc 的每个 token，能判断“query 问的是 2023 年，doc 里写的是 2022 年”这种细节，最后从 `[CLS]` 位置输出一个相关性分数。

为什么慢、所以只重排 top-k：分数依赖具体的 query，没法离线算；每个候选都要完整跑一次 Transformer 前向，成本与“候选数 × 序列长度”成正比（attention 部分还是长度的平方）。对 100 万篇文档做一次 Cross-Encoder 就是 100 万次前向，根本不可行；对 50 个候选做则是几十到几百毫秒。所以先用便宜的 Bi-Encoder + BM25 把范围缩到几十，再交给 Cross-Encoder。

另有 late interaction（ColBERT）：token 级向量 + MaxSim，介于两者之间。文档的每个 token 都存一个向量（可预计算），查询时 query 的每个 token 找文档里最相似的 token、取最大相似度再求和；比单向量细，比 Cross-Encoder 便宜，代价是存储量大很多（MaxSim 的小例子见 02 的 ColPali 部分）。

### 2. Python 实现

采用 **Cross-Encoder 架构**（如 `BGE-Reranker-Large`、`Cohere Rerank`）：

```python
from sentence_transformers import CrossEncoder

# 加载 Cross-Encoder 重排模型
reranker = CrossEncoder("BAAI/bge-reranker-large")

query = "DocQA 系统的混合检索召回率是多少？"
documents = [
    "DocQA 系统采用了 BM25 和 Dense Vector 混合检索，Recall@10 达到 94.2%。",
    "Agent 框架采用了记忆分层管理机制，支持持久化存储。",
    "系统运维日志显示上周服务器 CPU 平均使用率为 45%。"
]

# 构造 (Query, Document) 字符串对
pairs = [[query, doc] for doc in documents]
scores = reranker.predict(pairs)

# 组合并排序
reranked_results = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
for doc, score in reranked_results[:2]:
    print(f"Score: {score:.4f} | Doc: {doc}")
```

- Rerank 分数是相对排序依据，不同模型量纲不同；做“低于阈值就拒答”时，阈值要在自己的评估集上标定。
- 延迟大头在这里：候选数 × 文本长度。控制每路 top-k、截断过长 chunk、用 GPU 批量 `predict`。
- Reranker 也有最大输入长度（常见 512 tokens），query + doc 超长会被截断，doc 尾部的信息不参与打分。

```quiz
多选：关于 Bi-Encoder 和 Cross-Encoder，下面哪些说法正确？
- [x] Bi-Encoder 的文档向量可以离线预计算入库，所以适合从百万级文档里召回
- [x] Cross-Encoder 把 Query 和 Doc 拼起来一起过 Transformer，每一层都有交互，所以更准
- [ ] Cross-Encoder 的文档表示也能预先算好，查询时只需一次点积
- [ ] 召回阶段漏掉的文档，可以靠 Reranker 重新找回来
- [x] Reranker 的延迟主要取决于候选数和文本长度
> 正确：Bi-Encoder 快、可预计算，用于召回；Cross-Encoder 准但每对都要实时前向，只用于把 Top-50 精排到少数几条。
> 错项：Cross-Encoder 的打分依赖具体的 (Query, Doc) 对，无法预计算；Reranker 只能对已召回的候选重排，召回阶段漏掉的它看不到，所以要关注召回阶段的 Recall@k。
```

## 五、查询侧增强

| 方法 | 做法 | 适用 |
|---|---|---|
| Query Rewrite | 用 LLM 把口语/多轮指代改写成独立检索 query | 多轮对话 |
| Multi-Query | 生成多个改写 query 分别召回，再 RRF 融合 | 问题表述多样 |
| HyDE | 先让 LLM 写一个“假想答案”，用它的 embedding 去检索 | 问题短、文档长，语义差距大 |
| Metadata Filter | 按时间/部门/文档类型先过滤再检索 | 有结构化属性的企业文档 |

这些方法都多一次 LLM 调用，增加延迟和成本。HyDE 的“假想答案”可能包含编造的细节，它只用来检索，不能当作回答内容；Query Rewrite 改写错了（指代消解错），后面检索全偏，要把改写后的 query 记进 Trace 方便排查。

## 六、常见坑

- 中文 BM25 没分词，或分词器在建索引和查询时不一致。
- embedding 模型换了没重建索引（新旧向量不在同一空间）。
- chunk 超过 embedding 模型最大长度被截断，尾部内容永远检索不到。
- 只看 Top-1 命中调参，忽视 Recall@k——Reranker 只能重排，不能救回召回阶段漏掉的文档。检索指标的定义和算法见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/03 · 评估体系与 CI-CD 回归测试 (Eval, Synthetic Data & Triad Metrics)|03 · 评估与回归]]。
- 塞太多 chunk 进 prompt：模型对长上下文中间部分利用较差（“Lost in the Middle”，Liu et al., 2023），重要的放首尾。
- 表格被固定长度切碎 → 表格单独作为 chunk 处理（见 02）。

## 七、自测题

> [!question]- 为什么仅仅依靠向量检索（Vector Search）无法满足生产级 RAG 要求？Reranker 解决了什么问题？
> 向量检索基于语义 Embedding，擅长理解同义词和泛化语义，但在**精准匹配（专有名词、错误码、产品型号、精确数值）**上极易失效，且基于 Bi-Encoder 独立计算点积损失了 Query 与 Doc 间的深层交叉注意力。因此生产级架构采用 **BM25 + 向量检索** 通过 RRF 融合召回 Top-50，再利用 **Cross-Encoder Reranker** 针对 (Query, Doc) 字符串对做全局 Cross-Attention 打分，精简出 Top-3~5 极高相关上下文，既解决精准匹配漏检，又消除了“Needle in a Haystack”噪声问题。
