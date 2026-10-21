---
title: 多模态 RAG 与父子文档检索 (Multimodal RAG & Parent-Doc)
description: 小块检索大块生成的父子文档机制，及表格、图片、PDF 的入库路线
type: 技术深入
stage: 生产级 AI 架构
updated: 2026-10-22
tags:
  - RAG
  - 多模态
---

# 02 · 多模态 RAG 与父子文档检索 (Multimodal RAG & Parent-Doc)

> **前置知识**：切片、向量检索与 Reranker 的基本做法见 [[05 Learning/03 AI & LLM/生产级 RAG 与 Agentic 工作流深度解析/01 · 文本切片与高级检索 (Chunking, Hybrid Search & Reranker)|01 · 切片与检索]]。

> [!abstract] 要点
> - 核心矛盾：检索单元要**小**（向量特征纯、命中准），生成单元要**大**（上下文完整）→ 解耦两者。
> - Parent-Doc：只给小 child chunk 建向量，命中后按 `parent_id` 换成大 parent 给 LLM。
> - 同类思路：Sentence Window（命中句 ± N 句）、Multi-Vector（索引摘要/假设问题，返回原文）、Contextual Retrieval（给每个 chunk 前置一段文档级上下文再入库）。
> - 多模态三条路线：**先转文本**（OCR / 版面解析 / VLM 描述）走普通 RAG；**多模态 Embedding**（CLIP、ColPali 类）直接检索图像；**摘要检索 + 原图生成**（用文字摘要检索，命中后把原图交给 VLM）。
> - 表格不要被切碎：整表作为一个单元，索引“表格摘要”，返回原表（Markdown/HTML）。

## 一、父子文档检索架构 (Parent-Document Retriever)

### 1. 核心冲突与解耦

- **检索单位**：越小越好（如 100–200 tokens），向量聚类精准，不会混杂无关干扰信息。
- **生成单位**：越大越好（如 1000 tokens 或整个章节），上下文完整，包含完整的段落逻辑与前因后果。

一个 chunk 只能有一个大小，所以普通切片只能在两者之间折中（见 01 的参数取舍）。父子文档的做法是**存两份**：小的用来查，大的用来答。

### 2. 机制实现

将大文档拆分为**大块父文档 (Parent Document)** 和**小块子文档 (Child Chunk)**。
向量数据库中**仅索引 Child Chunk** 的向量，但每个 Child Chunk 记录了 `parent_id`。检索命中 Child Chunk 后，自动映射并**替换为 Parent Document 投喂给 LLM**。

```mermaid
graph LR
    D[原文档] --> P1[Parent 1 ~1000 tok]
    D --> P2[Parent 2]
    P1 --> C1[child 1a ~200 tok]
    P1 --> C2[child 1b]
    C1 -. 向量索引 .-> V[(Vector DB)]
    C2 -. 向量索引 .-> V
    P1 -. 按 id 存 .-> KV[(DocStore / KV)]
    Q[Query] --> V -->|命中 child, 取 parent_id| KV --> LLM
```

具体步骤（以 LangChain 的 `ParentDocumentRetriever` 为例）：

1. **入库**：`parent_splitter` 把原文切成 parent，每个 parent 分配一个 uuid；`child_splitter` 再把每个 parent 切成 child，child 的 metadata 里写上所属 parent 的 id（LangChain 默认字段名是 `doc_id`）。child 写进向量库，parent 以 `id → 原文` 写进 docstore（一个 KV 存储）。
2. **查询**：用 query 在向量库里搜 child（默认取 top-4），按命中顺序收集它们的 parent id 并去重，再用这些 id 到 docstore 批量取出 parent 原文返回。

例子：一份 10,000 token 的手册，parent 1000 tokens、child 200 tokens，大约得到 10 个 parent、50 个 child。query 命中的 4 个 child 若来自 2 个 parent，最终交给 LLM 的是这 2 个 parent，约 2000 tokens。

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain_community.vectorstores import Chroma
from langchain_core.stores import InMemoryStore  # 原写法 langchain_storage 不存在；旧版也可用 langchain.storage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

# 1. 定义父子切片器
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)

# 2. 定义向量库 (存 Child) 与 KV 存储 (存 Parent)
vectorstore = Chroma(collection_name="split_parents", embedding_function=OpenAIEmbeddings())
store = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

# 3. 入库与检索
# retriever.add_documents(docs)              # docs: list[Document]，内部自动切父/子并写两个存储
# parents = retriever.invoke("召回率是多少？")  # 返回的是 parent 文档
```

> [!note] 版本提示
> LangChain 1.x 把 `langchain.retrievers` 这类旧链/检索器迁到了 `langchain-classic` 包；Chroma 集成推荐用独立包 `langchain-chroma`。按自己装的版本确认 import 路径。

### 3. 生产注意

- `InMemoryStore` 进程重启即丢 → 生产用 Redis / Postgres / 对象存储做 docstore。
- 不传 `parent_splitter` 时，**整篇原文档就是 parent**：文档很长时会撑爆 prompt。
- 多个 child 命中同一个 parent 要**去重**（LangChain 的实现内部已按 id 去重，自己实现时别漏）；多个 parent 要按 rerank 分数排序后截断到 token 预算。
- 返回的 parent 数量受 child 的 top-k 限制：child 取 4 个，最多得到 4 个 parent。想要更多上下文，调的是 child 检索的 k，而不是 parent 的大小。
- Rerank 打分用 child 还是 parent？child 短、打分快且准；parent 更贴近最终上下文。常见做法是对 child 打分、按 parent 聚合取 max。

```quiz
多选：把 Parent-Doc 检索从 demo 搬到生产，下面哪些是需要处理的问题？
- [x] `InMemoryStore` 进程重启就丢，docstore 要换成 Redis / Postgres 等持久存储
- [x] 不传 `parent_splitter` 时整篇原文档就是 parent，长文档会撑爆 prompt
- [x] 多个 child 命中同一个 parent 时要去重，再按分数排序截断到 token 预算
- [ ] 向量库里应该同时索引 parent 的向量，否则检索不准
- [ ] parent 已经很完整，所以 top-k 取得越多越好
> 正确：这三条都是正文"生产注意"里的点：持久化、parent 大小、去重与截断。
> 错项：只索引 child 正是这个方案的核心，parent 向量会被多个主题稀释，检索变钝；parent 大、top-k 又多，会超出 prompt 预算，关键信息还可能落在长上下文中间被忽略。
```

## 二、同类“小检索、大生成”方案对比

| 方案 | 索引什么 | 返回什么 | 优点 | 代价 |
|---|---|---|---|---|
| Parent-Doc | 小 child chunk | 所属 parent chunk | 实现简单，LangChain 内置 | 需要额外 docstore |
| Sentence Window | 单句 | 命中句前后各 N 句（LlamaIndex `SentenceWindowNodeParser`） | 粒度最细，窗口可调 | 句子切分质量依赖语言 |
| Multi-Vector | 摘要 / LLM 生成的“假设问题” / 原文多份向量 | 原文 | 摘要能表示表格、图片等难直接 embedding 的内容 | 入库要调 LLM，成本高 |
| Contextual Retrieval | 在每个 chunk 前拼一段由 LLM 生成的“这段在全文中讲什么”，再做 embedding 和 BM25 | 原 chunk | 解决 chunk 丢失文档级指代（“该公司”是谁） | 每个 chunk 一次 LLM 调用（可借 prompt caching 降本） |
| 直接大 chunk | 大块 | 大块 | 最简单 | 向量被稀释，检索变钝 |

各方案的机制：

- **Sentence Window**：每个句子单独成一个节点做 embedding，同时把它前后各 N 句的原文存进节点 metadata（LlamaIndex 里叫 `window`）。检索命中后，后处理器（`MetadataReplacementPostProcessor`）把节点文本替换成 metadata 里的窗口再交给 LLM。相当于 child=单句、parent=动态窗口的父子文档，不需要单独的 docstore。
- **Multi-Vector**：一份原文对应多个“检索入口”。例如对一张表格让 LLM 写一段摘要，对一段 FAQ 让 LLM 生成 3 个用户可能的问法，这些文本各自 embedding，metadata 都指向同一个原文 id。用户的问法更像“假设问题”而不是原文，因此更容易命中。
- **Contextual Retrieval**：入库时把“整篇文档 + 当前 chunk”交给 LLM，让它写 50–100 tokens 的说明（例如“本段出自某某集团 2023 年三季度财报的营收部分”），拼到 chunk 前面再做 embedding 和 BM25 索引。整篇文档在每次调用里都相同，用 prompt caching 可以只付一次全文的输入费用。

Contextual Retrieval 由 Anthropic 在 2024 年提出。其博客在自己的测试集上报告 top-20 检索失败率：基线 5.7%；只用 contextual embedding 降到 3.7%（-35%）；再加 contextual BM25 降到 2.9%（-49%）；再叠加 rerank 降到 1.9%（-67%）。

```quiz
单选：一份财报被切片后，某个 chunk 只写着"该公司第三季度营收同比增长 20%"。用户问"某某集团三季度营收增长多少"，这个 chunk 检索不到。最对症的方案是？
- [ ] Sentence Window：命中句前后各取 N 句
- [x] Contextual Retrieval：入库前给每个 chunk 前置一段"这段在全文中讲什么"的上下文，再做 embedding 和 BM25
- [ ] 把 `chunk_size` 调小，让向量更精准
- [ ] 换一个更大的 embedding 模型
> 正确：问题是 chunk 丢失了文档级指代，"该公司"是谁不在 chunk 里。Contextual Retrieval 把这段信息补进被索引的文本，向量和 BM25 都能匹配上公司名。
> 错项：Sentence Window 扩展的是返回给 LLM 的内容，前提是先命中，而这里根本检索不到；切更小会让指代更容易丢；模型再大也无法从文本里读出不存在的公司名。
```

## 三、多模态 RAG (Multimodal RAG) 的主流路线

**多模态 RAG**：知识库里除了纯文本，还有扫描件、图表、截图、表格等。问题在于普通文本 embedding 和 BM25 都读不了图片，必须决定“用什么表示去检索”和“生成时给模型看什么”。

```mermaid
graph TD
    A[PDF / Word 复杂文档] --> B{处理路线}
    B -->|路线 1: Vision-LLM 文本化| C[使用 GPT-4o / Marker / LayoutParser 提取文本与表格]
    C --> D[存入标准文本 RAG 管道]
    B -->|路线 2: 多模态 Embeddings| E[CLIP / Nomic-Embed-Vision 向量化图片]
    E --> F[图像+文本统一向量库检索]
```

| 维度 | 路线 1：先转文本 | 路线 2：多模态 Embedding |
|---|---|---|
| 做法 | OCR / 版面分析 / VLM 把页面、图表转成文本或 Markdown，再走 01 的流程 | 图像与文本映射到同一向量空间（CLIP）；或把整页截图做 patch 级向量（ColPali，late interaction） |
| 优点 | 复用现有文本栈；BM25 能用；可审计、可调试 | 保留版式、图形信息；不依赖 OCR 质量 |
| 缺点 | 解析错误会传到下游；图表信息有损 | 向量多、存储大；生成阶段仍需 VLM 读图 |
| 适合 | 以文字和表格为主的合同、报告、财报 | 扫描件、图表密集、版式即信息的文档 |

**路线 1 的机制**：OCR 识别文字；版面分析模型先检测页面上的区域（标题、正文、表格、图片、页眉）及阅读顺序，再分别处理，避免双栏排版被按行读成交错的句子；对图表可以让 VLM 写一段文字描述。产出的 Markdown 走普通切片和检索。

**路线 2 的机制**：
- **CLIP 类**：图像编码器和文本编码器用图文对做对比学习训练，让“一张狗的照片”和“a photo of a dog”的向量靠近。于是可以用文字 query 直接检索图片。每张图只有一个向量，适合整图语义（“产品外观图”），对图中的小字和细节不敏感。
- **ColPali 类**：把整页截图切成很多 patch，用视觉语言模型给每个 patch 输出一个向量，query 的每个 token 也各有一个向量；打分用 late interaction 的 **MaxSim**：每个 query token 取与它最相似的 patch，再把这些最大值相加。

```python
def maxsim(q_vecs: list[list[float]], d_vecs: list[list[float]]) -> float:
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    # 每个 query token 只取与它最像的那个文档 patch，再把各 token 的最大值相加
    return sum(max(dot(q, d) for d in d_vecs) for q in q_vecs)

query = [[1.0, 0.0], [0.0, 1.0]]                  # 2 个 query token 向量
page_a = [[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]]     # 3 个 patch 向量
page_b = [[0.7, 0.7], [0.6, 0.6]]
print(round(maxsim(query, page_a), 2), round(maxsim(query, page_b), 2))  # 1.8 1.4
```

page_a 分别有一个 patch 精确对应 query 的两个 token，得分 1.8；page_b 的 patch 都“有点像但不精确”，只得 1.4。单向量方案会把一页平均成一个点，这种局部精确匹配就被抹平了。代价是每页要存几百到上千个向量。

**路线 3：摘要检索 + 原图生成**（Multi-Vector 的多模态版本）：入库时让 VLM 给每张图、每个表写文字摘要，摘要进文本索引，原图存进 docstore；检索命中摘要后，把**原图**连同问题交给 VLM 生成答案。检索端复用文本栈（BM25 也能用），生成端不损失图像信息。代价是入库时每张图一次 VLM 调用，生成模型必须支持图像输入。

### 表格与复杂 PDF 的处理要点

- **表格整表为一个单元**：转成 Markdown / HTML 保留行列结构；用 LLM 生成表格摘要作为检索入口（Multi-Vector），命中后返回原表。
- **保留元数据**：页码、章节标题、文档名写进 chunk metadata，用于过滤和引用溯源（回答里给出“第 X 页”）。
- **标题继承**：把所属章节标题前置到每个 chunk 文本里，是 Contextual Retrieval 的低成本版本。
- **页眉页脚、目录、水印**先清洗，否则会在大量 chunk 里重复，污染 BM25 的 IDF。
- 大表格超过 chunk 上限时，按行分组切，但每组都重复表头，否则后面的行失去列名含义。

```quiz
单选：一批扫描版的工程图纸说明书，信息主要在图形和版式里，OCR 质量也不稳定。按本文的对比，更合适的入库路线是？
- [ ] 路线 1：先 OCR 转成文本，再走普通文本 RAG，因为能复用 BM25
- [x] 路线 2：用多模态 Embedding（如 ColPali 类的整页 patch 向量）直接检索页面图像
- [ ] 两条路线都不行，扫描件只能人工整理
- [ ] 直接抽取 PDF 文本层入库即可
> 正确：扫描件、图表密集、版式即信息的文档适合路线 2，它保留版式和图形信息，不依赖 OCR 质量。代价是向量多、存储大，生成阶段仍需要能读图的 VLM。
> 错项：路线 1 的解析错误会传到下游，图表信息也有损，适合以文字和表格为主的文档；扫描版 PDF 直接抽文本层往往得到空串或乱码。
```

```quiz
单选：ColPali 类模型给整页截图打分时，用的 MaxSim 是怎么算的？
- [ ] 把所有 patch 向量取平均得到一个页面向量，再和 query 向量做点积
- [x] query 的每个 token 向量找与它点积最大的那个 patch，再把这些最大值相加
- [ ] 把 query 和整页图片拼接后过一遍 Cross-Encoder 输出一个分数
- [ ] 只取整页里与 query 最相似的那一个 patch 的分数
> 正确：MaxSim 对每个 query token 分别取最大相似度再求和，所以 query 的每个部分都要在页面某处找到对应，局部精确匹配不会被平均掉。
> 错项：取平均是单向量方案，会抹平局部细节；拼接后联合打分是 Cross-Encoder，无法预计算页面表示；只取一个 patch 会忽略 query 的其他 token。
```

## 四、常见坑

- 父 chunk 太大 + top-k 太多 → prompt 超预算，或关键信息落在长上下文中间被忽略。
- child 和 parent 用了不同的切分规则，导致 child 跨两个 parent，`parent_id` 映射混乱。
- 修改文档后只更新了向量库，没同步 docstore（或反过来），出现“孤儿” child。
- 扫描版 PDF 直接抽文本得到空串 / 乱码，没有 OCR 兜底也没有告警。
- 多模态路线只做了检索，生成阶段的模型却不支持图像输入。

## 五、自测题

> [!question]- 请解释 Parent-Document (父子文档) 检索的技术原理，它解决了传统切片的什么痛点？
> 传统切片面临“检索精准度”与“生成上下文完整度”的矛盾。切片太小缺乏上下文，切片太大向量特征模糊。父子文档检索通过解耦存储与检索解决此问题：将长文档切分为大块父文档和小块子文档，向量库中仅对小子文档建立索引以提高检索命中精度；当检索命中子文档后，系统自动通过 `parent_id` 提取完整的父文档投喂给 LLM。
