# 第五章 · 检索与 RAG

> 让 LLM 基于外部知识回答问题——Embeddings + VectorStore + RetrievalQA 的完整实现。

---

## 一、设计动机

### 1.1 问题：LLM 的知识是冻结的

大语言模型（LLM）的本质是一个**参数化知识库**：训练阶段把海量文本压缩进模型权重，推理阶段只能"回忆"训练数据中见过的内容。这意味着：

- **训练数据有截止日期**：GPT-4 的训练数据截止到 2023 年 4 月，之后发生的事它不知道
- **无法访问你的私有数据**：你的公司文档、个人笔记、内部数据库都不在训练数据中
- **无法实时获取信息**：今天的天气、最新股价、实时新闻都拿不到
- **容易产生幻觉（Hallucination）**：不知道的事情它可能瞎编一个看起来合理的答案

来看一个典型场景：

```python
llm.invoke("我们公司的退货政策是什么？")
# → "我不知道你们公司的退货政策"  ← 知识不在训练数据中

llm.invoke("2024 年巴黎奥运会金牌榜前三名是哪些国家？")
# → "我无法访问实时数据"  ← 训练数据截止在事件之前

llm.invoke("LangChain 0.3 版本有什么新特性？")
# → 可能瞎编一个看似合理的答案  ← 幻觉
```

传统解决方案是**微调（Fine-tuning）**：把新知识再训练进模型权重。但这有几个问题：

| 问题 | 说明 |
|------|------|
| 成本高 | 需要大量 GPU 算力，几小时到几天 |
| 更新慢 | 每次知识更新都要重新训练 |
| 不可解释 | 知识融进权重，无法追溯来源 |
| 易遗忘 | 新知识可能覆盖旧知识（灾难性遗忘） |
| 难以审计 | 无法知道模型"知道"什么、"不知道"什么 |

### 1.2 解决方案：RAG（检索增强生成）

RAG（Retrieval-Augmented Generation，检索增强生成）的核心思想：

> **先检索相关知识，再让 LLM 基于知识回答**，而非凭记忆瞎编。

这相当于"开卷考试"——不让模型凭记忆答题（容易记错），而是给它参考资料让它阅读后回答。

完整流程分两个阶段：

```mermaid
flowchart LR
    Q[用户问题] --> R[1. 检索]
    R -->|top-k 文档| C[2. 组装上下文]
    C -->|context + question| L[3. LLM 生成]
    L --> A[回答]

    subgraph 离线建库
        D[原始文档] --> S[切分]
        S --> E[嵌入]
        E --> V[向量库]
    end

    Q -.-> V

    style Q fill:#e1f5fe
    style R fill:#fff3e0
    style L fill:#c8e6c9
    style A fill:#c8e6c9
    style V fill:#fce4ec
```

#### 离线建库（一次性，或定期更新）

1. **加载文档**：用 `TextLoader` / `PDFLoader` 等读取原始数据
2. **切分为小块**：用 `TextSplitter` 把长文档切成 chunk（每块几百字）
3. **嵌入为向量**：用 `Embeddings` 把每块文本转为高维向量
4. **存入向量库**：用 `VectorStore` 存储向量 + 原文 + 元数据

#### 在线查询（每次提问）

1. **嵌入问题**：用同一个 `Embeddings` 把用户问题转为向量
2. **相似度搜索**：在向量库中找 top-k 最相似的文档块
3. **组装上下文**：把检索到的文档块拼接为 `context` 字符串
4. **填入提示词**：把 `context` 和 `question` 填入提示词模板
5. **LLM 生成**：调用 LLM 基于 "context + question" 生成回答

### 1.3 为什么 RAG 优于微调（在知识更新场景）

| 维度 | RAG | 微调 |
|------|-----|------|
| 知识更新 | 重建向量库（分钟级） | 重新训练（小时/天级） |
| 计算成本 | 检索 + 1 次 LLM 调用 | 大量训练数据 + GPU 训练 |
| 可解释性 | 可展示检索到的文档作为引用 | 黑盒，无法追溯 |
| 幻觉风险 | 低（有据可查） | 中（可能记住错误知识） |
| 数据隐私 | 文档可保留在本地向量库 | 数据进入模型权重，难以删除 |
| 实时性 | 可随时增删文档 | 需重新训练才能更新 |
| 适合场景 | 事实性问答、文档检索、知识库 | 风格学习、能力注入、领域适配 |

**关键洞察**：RAG 把"知识"从模型权重中**外置**到向量库，让知识和模型解耦。模型只负责"阅读理解"，知识库负责"提供资料"。

### 1.4 RAG 的本质：分离关注点

RAG 体现了软件工程中**分离关注点**的思想：

- **模型关注推理**：LLM 只负责语言理解和生成
- **向量库关注检索**：VectorStore 只负责高效相似度搜索
- **嵌入模型关注语义**：Embeddings 只负责把文本压缩到语义空间
- **切分器关注结构**：TextSplitter 只负责把长文档切成合适粒度

每个组件职责单一，可独立替换。这正是 Mini-LangChain 用 5 个独立类（`Embeddings` / `VectorStore` / `TextSplitter` / `BaseLoader` / `RetrievalQA`）来组织 RAG 的原因。

---

## 二、架构设计

### 2.1 五大组件总览

```mermaid
graph TB
    subgraph "数据层"
        DOC[Document<br/>text + metadata]
    end

    subgraph "嵌入层"
        EMB[Embeddings<br/>text → vector]
        FE[FakeEmbeddings<br/>SHA256 哈希]
        OE[OpenAIEmbeddings<br/>真实 API]
    end

    subgraph "存储层"
        VS[VectorStore<br/>抽象]
        IM[InMemoryVectorStore<br/>numpy 余弦相似度]
    end

    subgraph "处理层"
        SP[TextSplitter<br/>文档切分]
        LD[BaseLoader<br/>文档加载]
    end

    subgraph "应用层"
        RAG[RetrievalQA<br/>检索增强问答]
    end

    LD --> DOC
    DOC --> SP
    SP --> DOC
    EMB --> FE
    EMB --> OE
    VS --> IM
    IM --> RAG
    EMB --> IM

    style RAG fill:#c8e6c9
    style IM fill:#e1f5fe
    style FE fill:#fff3e0
    style DOC fill:#fce4ec
```

### 2.2 类层次表

| 组件 | 抽象基类 | 教学实现 | 官方实现 | 关键方法 |
|------|----------|----------|----------|----------|
| 嵌入 | `Embeddings` | `FakeEmbeddings` (SHA256) | 30+ 种 (OpenAI, HuggingFace, Cohere...) | `embed_query`, `embed_documents` |
| 向量库 | `VectorStore` | `InMemoryVectorStore` (numpy) | 50+ 种 (FAISS, Chroma, Pinecone, Weaviate...) | `add_texts`, `similarity_search`, `as_retriever` |
| 切分器 | `TextSplitter` | `Character` / `Recursive` | 20+ 种 (Markdown, Code, HTML, Token...) | `split_text`, `split_documents` |
| 加载器 | `BaseLoader` | `TextLoader` | 80+ 种 (PDF, HTML, Notion, GitHub...) | `load`, `lazy_load` |
| RAG 链 | - | `RetrievalQA` | RetrievalQA (已 deprecated) | `invoke`, `from_llm_and_retriever` |
| 文档 | `Document` (dataclass) | 同左 | 同左 | `text`, `metadata` |

### 2.3 数据流图

```mermaid
sequenceDiagram
    participant U as 用户
    participant RAG as RetrievalQA
    participant R as Retriever
    participant VS as VectorStore
    participant E as Embeddings
    participant L as LLM
    participant P as PromptTemplate

    Note over U,L: 离线建库阶段
    U->>E: embed_documents(chunks)
    E-->>U: vectors
    U->>VS: add_texts(chunks, vectors)

    Note over U,L: 在线查询阶段
    U->>RAG: invoke("猫是什么？")
    RAG->>R: retriever("猫是什么？")
    R->>VS: similarity_search("猫是什么？", k=2)
    VS->>E: embed_query("猫是什么？")
    E-->>VS: query_vec
    VS->>VS: scores = vectors @ query_vec
    VS->>VS: top_k = argsort(scores)[::-1][:k]
    VS-->>R: [Document, Document]
    R-->>RAG: docs
    RAG->>RAG: context = format_documents(docs)
    RAG->>P: invoke({context, question})
    P-->>RAG: prompt_text
    RAG->>L: invoke(prompt_text)
    L-->>RAG: "猫是哺乳动物"
    RAG-->>U: "猫是哺乳动物"
```

### 2.4 Document 数据结构

整个 RAG 流程中流转的基本单元是 `Document`：

```python
@dataclass
class Document:
    text: str                              # 文本内容
    metadata: dict[str, Any] = field(...)  # 元数据（来源、页码、章节等）
```

`metadata` 的设计很重要：

- **可追溯**：记录文档来源（文件路径、页码、URL）
- **可过滤**：检索时可按 metadata 过滤（如只在某类文档中搜）
- **可扩展**：任意键值对，不限制结构

### 2.5 模块依赖关系

```mermaid
graph LR
    D[Document] --> VS[VectorStore]
    D --> SP[TextSplitter]
    D --> LD[BaseLoader]
    EMB[Embeddings] --> VS
    VS --> RAG[RetrievalQA]
    LLM[BaseLLM] --> RAG
    P[PromptTemplate] --> RAG

    style D fill:#fce4ec
    style RAG fill:#c8e6c9
```

注意 `Document` 是被多个模块共享的核心数据结构，体现了**共享数据类**的设计模式。

---

## 三、关键源码解析

### 3.1 Embeddings —— 文本到向量的转换

#### 抽象基类

```python
class Embeddings:
    """嵌入模型抽象基类。

    子类需实现 embed_documents 和 embed_query。
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入文档文本。"""
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        """嵌入查询文本。"""
        raise NotImplementedError
```

**为什么分 `embed_documents` 和 `embed_query` 两个方法？**

某些嵌入模型对文档和查询使用**不同的嵌入策略**（称为不对称嵌入，Asymmetric Embedding）。例如 BGE 模型对查询加 `"query: "` 前缀，对文档加 `"passage: "` 前缀。分开两个方法让子类可以重写以实现这种策略。

#### FakeEmbeddings 的确定性哈希策略

```python
class FakeEmbeddings(Embeddings):
    """教学用假嵌入，用 SHA256 确定性哈希生成向量。"""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        """用 SHA256 确定性哈希生成归一化向量。"""
        needed = self.dim * 4  # 每个float需要4字节
        result = b""
        counter = 0
        while len(result) < needed:
            result += hashlib.sha256(f"{text}:{counter}".encode()).digest()
            counter += 1

        arr = np.frombuffer(result[:needed], dtype=np.float32).astype(np.float64)
        arr = arr[: self.dim]

        # L2 归一化
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm

        return [float(x) for x in arr.tolist()]
```

**算法解析**：

1. **生成足够字节**：SHA256 每次输出 32 字节，要生成 `dim * 4` 字节（每个 float32 占 4 字节），需要多次哈希。用 `counter` 作为盐保证每次哈希结果不同。
2. **转为 float 数组**：`np.frombuffer` 把字节流解释为 float32 数组。
3. **L2 归一化**：`arr / ||arr||`，让向量长度为 1。

**为什么 L2 归一化？**

归一化后，余弦相似度退化为点积：

```
cos(a, b) = (a · b) / (|a| * |b|)
```

当 `|a| = |b| = 1` 时：

```
cos(a, b) = a · b
```

这让 `similarity_search` 的计算简化为一次矩阵乘法 `vectors @ query_vec`，非常高效。

**FakeEmbeddings 的特性**：

- **确定性**：相同文本永远生成相同向量（可复现实验）
- **L2 归一化**：向量长度为 1，余弦相似度退化为点积
- **语义无关**：不真正理解语义，仅用于教学演示
- **零依赖**：无需 API Key，无需网络

#### OpenAIEmbeddings（可选真实实现）

```python
class OpenAIEmbeddings(Embeddings):
    def __init__(self, model="text-embedding-3-small", api_key=None, base_url=None):
        self.model = model
        self._api_key = api_key
        self._base_url = base_url

    def _get_client(self):
        from openai import OpenAI
        return OpenAI(api_key=..., base_url=...)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        response = client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]
```

**懒加载模式**：`_get_client` 在第一次调用时才 import openai，避免未安装时报错。这是 Python 中处理可选依赖的常用模式。

### 3.2 InMemoryVectorStore —— 向量检索的本质

```python
class InMemoryVectorStore(VectorStore):
    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self._texts: list[str] = []                    # 原文存储
        self._vectors: np.ndarray | None = None        # 向量矩阵 (n × dim)
        self._metadatas: list[dict[str, Any]] = []     # 元数据存储

    def add_texts(self, texts, metadatas=None):
        """嵌入并存储文本。"""
        if not texts:
            return

        new_vectors = np.array(self.embeddings.embed_documents(texts))

        if self._vectors is None:
            self._vectors = new_vectors
        else:
            self._vectors = np.vstack([self._vectors, new_vectors])

        self._texts.extend(texts)
        self._metadatas.extend(metadatas or [{} for _ in texts])

    def similarity_search(self, query, k=4):
        """按余弦相似度搜索最相关的 k 个文档。"""
        if self._vectors is None or len(self._texts) == 0:
            return []

        query_vec = np.array(self.embeddings.embed_query(query))

        # 余弦相似度 = dot(a, b) / (|a| * |b|)
        # 由于 FakeEmbeddings 已 L2 归一化，可简化为 dot product
        scores = self._vectors @ query_vec

        # 取 top-k
        k = min(k, len(self._texts))
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            Document(text=self._texts[i], metadata=self._metadatas[i])
            for i in top_indices
        ]
```

**向量检索的核心只有三步**：

1. **嵌入查询** → `query_vec = embeddings.embed_query(query)`
2. **计算相似度** → `scores = vectors @ query_vec`（矩阵乘法）
3. **取 top-k** → `argsort(scores)[::-1][:k]`（降序排序取前 k 个）

**这就是 FAISS、Chroma、Pinecone 的本质**——只是它们用了更高效的索引结构来加速大规模检索：

| 索引结构 | 原理 | 适合规模 | 检索复杂度 |
|----------|------|----------|-----------|
| 线性扫描（本教学版） | 遍历所有向量算相似度 | < 10万 | O(n) |
| IVF（倒排文件） | 聚类后只搜最近的几个簇 | 10万-1亿 | O(√n) |
| HNSW（分层导航小世界图） | 图结构近似最近邻 | 1亿+ | O(log n) |
| SQ（标量量化） | 压缩向量减少内存 | 大规模 | O(n) 但内存小 |

**`as_retriever` 的妙用**：

```python
def as_retriever(self, k: int = 4) -> Callable[[str], list[Document]]:
    def retriever(query: str) -> list[Document]:
        return self.similarity_search(query, k=k)
    return retriever
```

这把 `VectorStore`（一个类）转为一个**纯函数** `str → list[Document]`。`RetrievalQA` 不关心检索器是向量库还是关键词搜索还是混合检索，只要符合这个函数签名即可。这是**依赖倒置**的体现。

### 3.3 TextSplitter —— 长文档切分

#### CharacterTextSplitter（按固定分隔符切分）

```python
class CharacterTextSplitter(TextSplitter):
    def __init__(self, separator="\n\n", chunk_size=400, chunk_overlap=50):
        self.separator = separator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        # 1. 按分隔符切分
        splits = text.split(self.separator)
        splits = [s.strip() for s in splits if s.strip()]

        # 2. 合并为 chunk_size 大小的块
        chunks = []
        current = ""
        for split in splits:
            candidate = current + self.separator + split if current else split
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = split
        if current:
            chunks.append(current)
        return chunks
```

**问题**：如果分隔符（如 `\n\n`）很少出现，一个 split 可能远超 `chunk_size`，这种简单策略无法处理。

#### RecursiveCharacterTextSplitter（递归切分）

```python
class RecursiveCharacterTextSplitter(TextSplitter):
    def __init__(self, separators=None, chunk_size=400, chunk_overlap=50):
        self.separators = separators or ["\n\n", "\n", "。", "！", "？", " ", ""]
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        for i, sep in enumerate(separators):
            if sep == "":
                # 最后降级：按字符切
                return self._chunk_by_size(text)

            if sep in text:
                splits = text.split(sep)
                result = []
                for split in splits:
                    result.extend(self._split(split, separators[i + 1:]))
                return self._merge(result)

        return [text]
```

**递归策略**：

- 依次尝试多种分隔符：`["\n\n", "\n", "。", "！", "？", " ", ""]`
- 优先用最粗的分隔符（段落 `\n\n`），切不开就降级用更细的
- 如果某个 split 仍然太长，用剩余的分隔符递归切分
- 最后降级到 `""`（按字符切）

**为什么这样设计？**

保证切分块尽量在**语义边界**处断开。优先在段落边界切，其次在换行处，再次在句子边界（中文句号、问号、叹号），最后才按字符硬切。这保留了块的语义完整性，对后续嵌入和检索质量至关重要。

#### chunk_overlap 的作用

`chunk_overlap` 让相邻块有重叠部分，避免在边界处切断重要信息：

```
原文: [AAAA][BBBB][CCCC][DDDD]
无重叠: [AAAA] [BBBB] [CCCC] [DDDD]
有重叠: [AAAABB] [BBBCCC] [CCCDDD]
```

### 3.4 BaseLoader 与 TextLoader —— 文档加载

```python
class BaseLoader:
    """文档加载器抽象基类。"""

    def load(self) -> list[Document]:
        """加载文档，返回 Document 列表。"""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """懒加载文档，逐个 yield。"""
        yield from self.load()


class TextLoader(BaseLoader):
    """纯文本文件加载器。"""

    def __init__(self, file_path, encoding="utf-8", metadata=None):
        self.file_path = Path(file_path)
        self.encoding = encoding
        self._extra_metadata = metadata or {}

    def load(self) -> list[Document]:
        text = self.file_path.read_text(encoding=self.encoding)
        metadata = {"source": str(self.file_path), **self._extra_metadata}
        return [Document(text=text, metadata=metadata)]
```

**`load` vs `lazy_load`**：

- `load`：一次性加载所有文档到内存（适合小文件）
- `lazy_load`：逐个 yield（适合大文件或网络流）

`BaseLoader` 的默认实现让两者互相调用，子类只需实现其中一个。

### 3.5 RetrievalQA —— RAG 三步流程的封装

```python
DEFAULT_RAG_PROMPT_TEMPLATE = (
    "基于以下已知信息回答问题。"
    '如果已知信息中没有答案，请说"我不知道"。\n\n'
    "已知信息:\n{context}\n\n"
    "问题: {question}\n回答:"
)


def format_documents(docs: list[Document], separator: str = "\n\n") -> str:
    """将 Document 列表拼接为纯文本 context。"""
    return separator.join(doc.text for doc in docs)


class RetrievalQA(Runnable[str, str]):
    def __init__(self, retriever, llm, prompt=None):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt or PromptTemplate(DEFAULT_RAG_PROMPT_TEMPLATE)

    @classmethod
    def from_llm_and_retriever(cls, llm, retriever, prompt=None):
        """便捷构造方法（对齐官方 LangChain 命名风格）。"""
        return cls(retriever=retriever, llm=llm, prompt=prompt)

    def invoke(self, input: str, config=None) -> str:
        """执行 RAG 流程：检索 → 组装上下文 → 生成回答。"""
        # 1. 检索相关文档
        docs = self.retriever(input)

        # 2. 拼接为 context
        context = format_documents(docs)

        # 3. 格式化提示词
        prompt_text = self.prompt.invoke({"context": context, "question": input})

        # 4. 调用 LLM 生成回答
        answer = self.llm.invoke(prompt_text, config)

        return answer
```

`invoke` 方法清晰展示了 RAG 的三步：

1. **检索**：`docs = self.retriever(input)` — 调用检索器获取相关文档
2. **组装**：`context = format_documents(docs)` → 填入提示词模板
3. **生成**：`answer = self.llm.invoke(prompt_text)` — LLM 基于上下文回答

**默认提示词模板的设计**：

```
基于以下已知信息回答问题。如果已知信息中没有答案，请说"我不知道"。

已知信息:
{context}

问题: {question}
回答:
```

关键指令 **"如果已知信息中没有答案，请说'我不知道'"** 用于抑制幻觉：让模型在信息不足时明确承认，而非瞎编。

**`from_llm_and_retriever` 类方法**：对齐官方 LangChain 的命名风格（`RetrievalQA.from_llm`、`RetrievalQA.from_chain_type`），让熟悉官方 API 的用户能无缝迁移。

---

## 四、实际应用场景

### 场景一：企业知识库问答

最经典的 RAG 应用——基于公司内部文档回答员工问题。

```python
from mini_langchain.embeddings import FakeEmbeddings
from mini_langchain.vectorstores import InMemoryVectorStore
from mini_langchain.retrieval import (
    TextLoader,
    RecursiveCharacterTextSplitter,
    RetrievalQA,
)
from mini_langchain.llms import FakeLLM

# ============ 离线建库 ============
# 1. 加载公司政策文档
loader = TextLoader("docs/company_policy.txt")
documents = loader.load()

# 2. 切分为小块
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents(documents)

# 3. 嵌入并存储到向量库
store = InMemoryVectorStore(FakeEmbeddings(dim=128))
store.add_texts(
    texts=[c.text for c in chunks],
    metadatas=[c.metadata for c in chunks],  # 保留来源信息
)

# ============ 在线查询 ============
# 4. 构建 RAG 链
rag = RetrievalQA.from_llm_and_retriever(
    llm=FakeLLM(response_func=lambda p: "根据公司政策，" + p.split("问题:")[-1]),
    retriever=store.as_retriever(k=3),
)

# 5. 提问
answer = rag.invoke("年假怎么休？")
print(answer)
```

**关键点**：

- `chunk_size=200`：政策文档通常条目较短，200 字够用
- `chunk_overlap=20`：保留 20 字重叠，避免在条目边界切断
- `k=3`：检索 top-3 相关块，平衡信息量和噪声
- `metadatas`：保留来源信息，便于后续追溯

### 场景二：自定义检索器（混合检索）

`RetrievalQA` 的 `retriever` 参数是任何 `str → list[Document]` 的函数，不限于向量库。

```python
from mini_langchain.retrieval.rag import RetrievalQA, format_documents
from mini_langchain.vectorstores.base import Document

# 向量检索
def vector_retriever(query: str, k=2) -> list[Document]:
    return vector_store.similarity_search(query, k=k)

# 关键词检索（BM25 风格的简单实现）
def keyword_retriever(query: str, k=2) -> list[Document]:
    query_words = set(query.split())
    scored = []
    for doc in all_documents:
        doc_words = set(doc.text.split())
        overlap = len(query_words & doc_words)
        scored.append((overlap, doc))
    scored.sort(key=lambda x: -x[0])
    return [doc for _, doc in scored[:k]]

# 混合检索：向量 + 关键词，去重
def hybrid_retriever(query: str) -> list[Document]:
    vec_results = vector_retriever(query, k=2)
    kw_results = keyword_retriever(query, k=2)

    # 简单去重：按文本内容
    seen = set()
    merged = []
    for doc in vec_results + kw_results:
        if doc.text not in seen:
            seen.add(doc.text)
            merged.append(doc)
    return merged

# 用混合检索器构建 RAG
rag = RetrievalQA(retriever=hybrid_retriever, llm=llm)
```

**为什么混合检索？**

- **向量检索**擅长语义匹配（"猫" 能匹配到 "feline"），但对精确关键词不敏感
- **关键词检索**擅长精确匹配（产品编号、人名），但不懂同义词
- **混合**两者优势互补，是生产 RAG 系统的标配

### 场景三：文档切分 + RAG 完整流程

```python
from mini_langchain.retrieval import TextLoader, TextSplitterLoader

# 方式1：分步操作
loader = TextLoader("docs/handbook.md")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
chunks = splitter.split_documents(docs)
store.add_texts([c.text for c in chunks])

# 方式2：用 TextSplitterLoader 一步到位
loader = TextSplitterLoader(
    file_path="docs/handbook.md",
    splitter=RecursiveCharacterTextSplitter(chunk_size=300),
)
chunks = loader.load()  # 已切分的 Document 列表
store.add_texts([c.text for c in chunks])
```

**不同文档类型的切分策略**：

| 文档类型 | 推荐 chunk_size | 推荐分隔符 | 说明 |
|----------|----------------|-----------|------|
| 政策/制度 | 200-300 | 段落 + 句号 | 条目较短，需精确 |
| 技术文档 | 400-600 | 段落 + 换行 | 代码块需完整 |
| 长篇报告 | 600-1000 | 段落 | 上下文较长 |
| FAQ | 不切分 | - | 每条 Q&A 独立 |
| 代码 | 按函数/类 | AST | 保留语法结构 |

### 场景四：多轮问答 RAG（结合 Memory）

```python
from mini_langchain.memory import ConversationBufferMemory
from mini_langchain.retrieval import RetrievalQA
from mini_langchain.llms import FakeLLM

# 带记忆的 RAG
class ConversationalRAG:
    def __init__(self, rag: RetrievalQA, memory: ConversationBufferMemory):
        self.rag = rag
        self.memory = memory

    def chat(self, question: str) -> str:
        # 把历史拼进问题
        history = self.memory.load()
        full_question = f"历史: {history}\n问题: {question}" if history else question

        # RAG 回答
        answer = self.rag.invoke(full_question)

        # 保存到记忆
        self.memory.save(question, answer)
        return answer

# 使用
rag = RetrievalQA.from_llm_and_retriever(llm=llm, retriever=retriever)
conv_rag = ConversationalRAG(rag, ConversationBufferMemory())

print(conv_rag.chat("公司的年假政策是什么？"))
# → "年假15天..."

print(conv_rag.chat("那病假呢？"))  # "那" 指代上文
# → "病假10天..."（RAG 检索 + 上下文理解）
```

**多轮 RAG 的难点**：用户后续问题可能用代词指代上文（"那病假呢？"中的"那"）。生产系统会用**问题改写**（Query Rewriting）把代词解析掉再检索。

### 场景五：批量建库

```python
import os
from pathlib import Path

# 批量加载目录下所有文本文件
def build_store_from_directory(
    dir_path: str,
    embeddings,
    chunk_size=400,
) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embeddings)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size)

    files = list(Path(dir_path).rglob("*.txt"))
    print(f"发现 {len(files)} 个文件")

    for file_path in files:
        try:
            loader = TextLoader(file_path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)
            store.add_texts(
                texts=[c.text for c in chunks],
                metadatas=[c.metadata for c in chunks],
            )
        except Exception as e:
            print(f"跳过 {file_path}: {e}")

    print(f"共索引 {store.size} 个文档块")
    return store

# 使用
store = build_store_from_directory("docs/", FakeEmbeddings(dim=128))
```

**生产建议**：

- 大规模建库用 `embed_documents` 批量嵌入（API 调用更高效）
- 持久化到磁盘（FAISS 的 `save_local` / `load_local`）
- 增量更新：只嵌入新增/修改的文档

### 场景六：缓存优化

```python
from functools import lru_cache

# 缓存嵌入结果（相同文本不重复嵌入）
class CachedEmbeddings(Embeddings):
    def __init__(self, base: Embeddings):
        self._base = base

    @lru_cache(maxsize=10000)
    def _cached_embed(self, text: str) -> tuple:
        return tuple(self._base.embed_query(text))

    def embed_query(self, text: str) -> list[float]:
        return list(self._cached_embed(text))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

# 使用
cached_emb = CachedEmbeddings(OpenAIEmbeddings())
store = InMemoryVectorStore(cached_emb)
# 重复文本不会重复调用 API，节省成本
```

**缓存层次**（生产系统）：

| 层次 | 缓存内容 | 工具 |
|------|---------|------|
| 嵌入缓存 | text → vector | Redis / lru_cache |
| 检索缓存 | query → docs | LangChain Cache |
| 生成缓存 | prompt → answer | LangSmith / GPTCache |

### 场景七：带元数据过滤的检索

```python
# 建库时记录元数据
store.add_texts(
    texts=["财务报告内容...", "技术文档内容...", "HR政策内容..."],
    metadatas=[
        {"source": "finance.pdf", "department": "finance", "year": 2024},
        {"source": "tech.md", "department": "engineering"},
        {"source": "hr.txt", "department": "hr", "year": 2024},
    ],
)

# 带过滤的检索器
def filtered_retriever(query: str, department: str = None, k: int = 4):
    docs = store.similarity_search(query, k=k * 3)  # 多检索一些
    if department:
        docs = [d for d in docs if d.metadata.get("department") == department]
    return docs[:k]

# 只在财务部门文档中检索
rag = RetrievalQA(
    retriever=lambda q: filtered_retriever(q, department="finance"),
    llm=llm,
)
```

### 场景八：异步 RAG

```python
import asyncio

async def async_rag_query(rag: RetrievalQA, questions: list[str]) -> list[str]:
    """并发处理多个问题。"""
    tasks = [rag.ainvoke(q) for q in questions]
    return await asyncio.gather(*tasks)

# 使用
questions = ["年假政策?", "病假政策?", "出差报销?"]
answers = asyncio.run(async_rag_query(rag, questions))
```

`RetrievalQA.ainvoke` 用 `asyncio.to_thread` 包装同步检索器，避免阻塞事件循环。

---

## 五、优势与局限

### 5.1 对比官方实现

/// comparison | 对比官方实现
| 维度 | 本教学版 | 官方 LangChain |
|------|----------|----------------|
| Embeddings | 1 种 (Fake) | 30+ 种 (OpenAI, HuggingFace, Cohere, Mistral...) |
| VectorStore | 1 种 (内存) | 50+ 种 (FAISS, Chroma, Pinecone, Weaviate, PGVector...) |
| TextSplitter | 2 种 | 20+ 种 (Markdown, Code, HTML, Token, Semantic...) |
| Loader | 1 种 | 80+ 种 (PDF, HTML, Notion, GitHub, S3...) |
| 检索策略 | 纯向量 | 向量+关键词+多路融合+自查询+时间加权 |
| 索引结构 | 线性扫描 | IVF, HNSW, SQ, PQ |
| 流式生成 | 不支持 | 支持 |
| 异步 | 基础支持 | 完整异步 |
| 持久化 | 无 | 磁盘、Redis、数据库 |
| 重排序 | 无 | Cross-Encoder, Cohere Rerank |
| 压缩 | 无 | LLMChainExtractor, EmbeddingsFilter |
| 多查询 | 无 | MultiQueryRetriever, RAGFusion |
///

### 5.2 教学版的设计取舍

**保留的（讲清本质）**：

- ✅ **向量检索三步**：嵌入 + 相似度 + top-k
- ✅ **RAG 三步流程**：检索 + 组装 + 生成
- ✅ **Document 数据类**：text + metadata 的标准结构
- ✅ **as_retriever 模式**：类 → 函数的依赖倒置
- ✅ **递归切分思想**：多分隔符降级策略

**裁剪的（生产特性）**：

- ❌ **不适用于生产**：线性扫描 O(n)，无持久化，无分布式
- ❌ **无真实语义嵌入**：FakeEmbeddings 不理解语义
- ❌ **无重排序**：检索后无 Cross-Encoder 精排
- ❌ **无查询改写**：多轮问答的代词消解需手动处理
- ❌ **无文档压缩**：长 context 不压缩，可能超 LLM 上下文窗口

### 5.3 教学价值

尽管功能简化，教学版清晰展示了 RAG 的**核心抽象**：

1. **Document 是流转单元**：所有组件都围绕 Document 设计
2. **Embeddings 是语义桥梁**：把文本映射到向量空间
3. **VectorStore 是检索引擎**：基于向量相似度排序
4. **retriever 是函数接口**：解耦检索实现和 RAG 链
5. **RetrievalQA 是编排器**：组装三步流程

这些抽象在官方版中完全一致，理解了教学版就理解了官方版的骨架。

---

## 六、延伸思考

### 6.1 RAG vs 微调：何时用哪个？

| 维度 | RAG | 微调 |
|------|-----|------|
| 知识更新 | 重建向量库（分钟级） | 重新训练（小时/天级） |
| 成本 | 检索 + 1 次 LLM 调用 | 大量训练数据 + GPU 训练 |
| 可解释性 | 可展示检索到的文档 | 黑盒 |
| 幻觉风险 | 低（有据可查） | 中（可能记住错误知识） |
| 适合场景 | 事实性问答、文档检索 | 风格学习、能力注入 |
| 数据量 | 可处理海量文档 | 训练数据有限 |
| 延迟 | 检索增加 ~100ms | 无额外延迟 |
| 上下文窗口 | 受限于 LLM 上下文长度 | 不受限 |

**实际选择**：

- **用 RAG**：知识频繁更新、需要引用来源、私有数据问答
- **用微调**：学习特定风格/格式、注入新能力（如代码生成）、领域适配
- **两者结合**：微调让模型更擅长"阅读理解"，RAG 提供"参考资料"

### 6.2 检索质量的关键因素

#### 因素一：切分策略

`chunk_size` 的选择是 RAG 调优的核心：

```
chunk_size 太小:
- ✅ 检索精确（每个块语义聚焦）
- ❌ 上下文碎片化，LLM 难以理解
- ❌ 单块信息量不足，可能检索到无关块

chunk_size 太大:
- ✅ 单块信息完整
- ❌ 检索不精确（一个块包含多个主题）
- ❌ 占用 LLM 上下文窗口
```

**经验值**：

- 通用问答：300-500 字符
- 代码文档：按函数/类切分
- 长文档摘要：800-1200 字符

#### 因素二：嵌入质量

| 嵌入模型 | 维度 | 特点 | 适合场景 |
|----------|------|------|----------|
| FakeEmbeddings | 任意 | 无语义，仅教学 | 教学/测试 |
| text-embedding-3-small | 1536 | 通用，便宜 | 通用英文 |
| text-embedding-3-large | 3072 | 高质量 | 生产 |
| BGE-large-zh | 1024 | 中文优化 | 中文场景 |
| Sentence-BERT | 768 | 开源，可本地 | 私有部署 |

**FakeEmbeddings 的局限**：它用 SHA256 哈希生成向量，**完全不理解语义**。"猫是动物" 和 "狗是动物" 的向量相似度和 "猫是动物" 与 "太阳是恒星" 的相似度没有本质差异。真实场景必须用语义嵌入模型。

#### 因素三：top-k 选择

```
k 太小 (k=1):
- ✅ 噪声少
- ❌ 可能遗漏关键信息

k 太大 (k=10):
- ✅ 信息全
- ❌ 引入噪声，可能超出上下文窗口
```

**经验值**：k=3 到 k=5 是多数场景的甜点。

#### 因素四：重排序（Rerank）

检索阶段用 Bi-Encoder（快但粗），重排阶段用 Cross-Encoder（慢但精）：

```python
# 检索：Bi-Encoder，快
candidates = vector_store.similarity_search(query, k=20)

# 重排：Cross-Encoder，精
reranked = cross_encoder.rerank(query, candidates, top_n=3)
```

Cross-Encoder 把 query 和 doc 拼接后输入模型，能捕捉细粒度交互，精度远高于 Bi-Encoder。但计算量大，只用于重排少量候选。

### 6.3 从 RetrievalQA 到 LCEL

官方 LangChain 已 deprecated `RetrievalQA`，推荐用 LCEL 组合：

```python
# 教学版 RetrievalQA 内部等价于：
from mini_langchain.schema.runnable import RunnableLambda, RunnablePassthrough

chain = (
    RunnableLambda(lambda q: format_documents(retriever(q)))  # 检索 + 格式化
    | RunnablePassthrough.assign(question=lambda _: q)         # 附加原问题
    | prompt                                                   # 填模板
    | llm                                                      # 生成
)
```

LCEL 版本的优势：

- **可组合**：任意拼接 Runnable
- **可流式**：自动支持 stream
- **可异步**：自动支持 ainvoke
- **可批处理**：自动支持 batch

这正是 LCEL 的设计目标：**用组合代替继承**，让专门的 Chain 类变得不必要。

### 6.4 面试题

**Q1: RAG 为什么能减少幻觉？**

A: RAG 把"知识"从模型权重外置到向量库，LLM 只负责"阅读理解"而非"回忆"。当提供明确上下文时，模型倾向于基于上下文回答（有据可查），而非凭记忆瞎编。提示词中的 "如果不知道就说不知道" 进一步抑制幻觉。

**Q2: chunk_size 和 chunk_overlap 怎么选？**

A: chunk_size 取决于文档结构：FAQ 类不切分，政策类 200-300，技术文档 400-600。chunk_overlap 通常取 chunk_size 的 10-20%，保证边界信息不丢失。最终需用评估集调优。

**Q3: 余弦相似度 vs 欧氏距离，RAG 用哪个？**

A: 用余弦相似度。文本嵌入关注方向（语义方向）而非长度，余弦相似度只看夹角。L2 归一化后两者等价，但余弦的物理意义更清晰。

**Q4: 为什么检索后要重排序？**

A: 检索阶段用 Bi-Encoder（query 和 doc 分别嵌入后算相似度），快但粗。重排用 Cross-Encoder（query 和 doc 拼接后输入模型），能捕捉细粒度交互，精度更高。两阶段是精度-速度的权衡。

**Q5: RAG 的检索和生成哪个更影响最终质量？**

A: 多数情况下**检索**更关键。如果检索不到相关文档，再强的 LLM 也无米下锅。工业界常说 "Garbage In Garbage Out"，RAG 的瓶颈往往在检索质量而非生成模型。

### 6.5 高级 RAG 模式

#### 模式一：Multi-Query RAG

用 LLM 把原问题改写为多个变体，分别检索后合并：

```python
def multi_query_retrieve(question: str, llm, retriever) -> list[Document]:
    # 1. 用 LLM 生成问题变体
    rewrite_prompt = f"把以下问题改写为3个不同表述:\n{question}"
    variants_text = llm.invoke(rewrite_prompt)
    variants = [question] + variants_text.split("\n")

    # 2. 分别检索
    all_docs = []
    for variant in variants:
        all_docs.extend(retriever(variant))

    # 3. 去重
    seen = set()
    unique = []
    for doc in all_docs:
        if doc.text not in seen:
            seen.add(doc.text)
            unique.append(doc)
    return unique[:5]
```

#### 模式二：Step-Back RAG

先让 LLM 抽象出更一般的问题，检索背景知识后再回答具体问题：

```python
# 原问题: "2024年Q3苹果财报中iPhone营收增长多少？"
# 抽象问题: "苹果近年iPhone营收趋势是什么？"
# 检索两个问题的文档，一起作为 context
```

#### 模式三：Self-RAG

让 LLM 自我判断是否需要检索、检索结果是否相关、回答是否被支持：

```python
# 1. 判断是否需要检索
need_retrieval = llm.invoke(f"这个问题需要查资料吗？问题: {question}")

# 2. 检索后判断相关性
for doc in docs:
    is_relevant = llm.invoke(f"这段文档和问题相关吗？\n文档: {doc.text}\n问题: {question}")

# 3. 生成后判断是否被支持
is_supported = llm.invoke(f"回答是否被资料支持？\n回答: {answer}\n资料: {context}")
```

### 6.6 练习题

1. **实现一个带元数据过滤的 VectorStore 子类**，支持 `similarity_search(query, k, filter={"department": "hr"})`。

2. **实现一个 MultiQueryRetriever**：用 LLM 把原问题改写为 3 个变体，分别检索后合并去重。

3. **对比 chunk_size=100 / 300 / 500 的检索效果**：构造 20 个 Q&A 对，测量不同 chunk_size 下的检索准确率。

4. **实现一个简单的重排序器**：用 TF-IDF 余弦相似度作为 Cross-Encoder 的近似，对检索结果重排。

5. **思考题**：如果文档库有 1 亿条记录，InMemoryVectorStore 的线性扫描还能用吗？应该换什么索引结构？为什么？

6. **实现一个带引用编号的 RAG**：让回答中包含 `[1]`、`[2]` 等引用编号，对应检索到的文档。

7. **实现 ConversationalRAG**：结合 Memory 实现多轮问答，用问题改写解决代词指代问题。

8. **对比评估**：用相同文档库和测试集，对比纯向量检索 vs 混合检索（向量+关键词）的准确率差异。

9. **实现增量更新**：给 InMemoryVectorStore 添加 `remove_texts(filter)` 和 `update_texts(texts)` 方法。

10. **思考题**：为什么 `RetrievalQA` 的 `retriever` 参数是 `Callable` 而非 `VectorStore`？这种设计有什么好处？

---

## 七、最佳实践

### 7.1 chunk_size 选择

```python
# 经验法则
chunk_size_map = {
    "faq": None,           # 不切分，每条 Q&A 独立
    "policy": 200,         # 政策条目短
    "tech_doc": 400,       # 技术文档需保留代码块
    "report": 600,         # 报告上下文长
    "code": "by_function", # 按函数/类切分
}
```

**调优流程**：

1. 从 `chunk_size=400, chunk_overlap=40` 起步
2. 构造评估集（20-50 个 Q&A 对）
3. 测量检索命中率（top-k 中是否包含答案块）
4. 网格搜索 chunk_size ∈ {200, 300, 400, 500, 600}

### 7.2 嵌入模型选择

| 场景 | 推荐模型 | 理由 |
|------|---------|------|
| 教学/测试 | FakeEmbeddings | 零依赖，可复现 |
| 通用英文 | text-embedding-3-small | 便宜，质量够用 |
| 生产英文 | text-embedding-3-large | 高质量 |
| 中文 | BGE-large-zh | 中文优化 |
| 私有部署 | Sentence-BERT (本地) | 数据不出本地 |
| 多语言 | multilingual-e5 | 多语言支持 |

### 7.3 top-k 调优

```python
# 自适应 top-k：根据问题复杂度调整
def adaptive_k(question: str) -> int:
    word_count = len(question.split())
    if word_count < 5:    # 简单问题
        return 2
    elif word_count < 15: # 中等问题
        return 4
    else:                 # 复杂问题
        return 6

retriever = lambda q: store.similarity_search(q, k=adaptive_k(q))
```

### 7.4 重排序

```python
from typing import List

def simple_rerank(query: str, docs: List[Document], top_n: int = 3) -> List[Document]:
    """简单的基于 TF-IDF 的重排序（教学用）。"""
    from collections import Counter
    import math

    query_words = query.split()
    query_tf = Counter(query_words)

    scored = []
    for doc in docs:
        doc_words = doc.text.split()
        doc_tf = Counter(doc_words)
        # 简单 TF-IDF 余弦相似度
        common = set(query_tf) & set(doc_tf)
        score = sum(query_tf[w] * doc_tf[w] for w in common)
        scored.append((score, doc))

    scored.sort(key=lambda x: -x[0])
    return [doc for _, doc in scored[:top_n]]

# 使用：先检索 top-10，再重排到 top-3
candidates = store.similarity_search(query, k=10)
final_docs = simple_rerank(query, candidates, top_n=3)
```

### 7.5 提示词工程

```python
# 带引用编号的提示词模板
CITED_RAG_PROMPT = """基于以下已知信息回答问题。每条信息有编号 [1], [2]...
回答时引用来源编号，如 "根据 [1]，..."。
如果已知信息中没有答案，请说"我不知道"。

已知信息:
{context}

问题: {question}
回答:"""


def format_documents_with_citation(docs: list[Document]) -> str:
    """带编号的格式化。"""
    return "\n\n".join(f"[{i+1}] {doc.text}" for i, doc in enumerate(docs))


# 使用
rag = RetrievalQA(
    retriever=retriever,
    llm=llm,
    prompt=PromptTemplate(CITED_RAG_PROMPT),
)
# 回答会带引用编号，便于追溯
```

### 7.6 评估指标

```python
def evaluate_rag(rag, test_cases: list[tuple[str, str, list[str]]]) -> dict:
    """评估 RAG 质量。

    test_cases: [(question, expected_answer, expected_keywords), ...]
    """
    hit_count = 0
    keyword_recall = []

    for question, expected, keywords in test_cases:
        answer = rag.invoke(question)
        # 答案命中关键词
        hits = sum(1 for kw in keywords if kw in answer)
        if hits > 0:
            hit_count += 1
        keyword_recall.append(hits / len(keywords))

    return {
        "answer_hit_rate": hit_count / len(test_cases),
        "avg_keyword_recall": sum(keyword_recall) / len(keyword_recall),
    }
```

**关键指标**：

- **检索命中率**：top-k 中是否包含答案所在块
- **答案准确率**：生成的答案是否正确
- **引用完整率**：答案是否正确引用来源
- **延迟**：端到端响应时间

---

## 八、总结

本章完整解析了 Mini-LangChain 的 RAG 实现，覆盖五个核心组件：

| 组件 | 作用 | 核心方法 | 教学实现 |
|------|------|---------|---------|
| `Embeddings` | 文本 → 向量 | `embed_query`, `embed_documents` | `FakeEmbeddings` (SHA256) |
| `VectorStore` | 存储和检索向量 | `add_texts`, `similarity_search` | `InMemoryVectorStore` (numpy) |
| `TextSplitter` | 长文档切分 | `split_text`, `split_documents` | `RecursiveCharacterTextSplitter` |
| `BaseLoader` | 加载文档 | `load`, `lazy_load` | `TextLoader` |
| `RetrievalQA` | RAG 编排 | `invoke`, `from_llm_and_retriever` | 三步流程封装 |

**核心洞察**：

1. **RAG 的本质是开卷考试**：先检索参考资料，再让 LLM 阅读后回答
2. **向量检索的本质是相似度排序**：嵌入 + 余弦相似度 + top-k
3. **Document 是流转单元**：text + metadata 的统一结构
4. **retriever 是函数接口**：解耦检索实现和 RAG 链
5. **递归切分保留语义边界**：多分隔符降级策略

**与官方版的差异**：

- 教学版用 5 个类讲清 RAG 骨架，官方版用 200+ 个类覆盖各种生产场景
- 教学版线性扫描 O(n)，官方版用 IVF/HNSW 加速到 O(log n)
- 教学版无重排序/压缩/多查询，官方版有完整工具链
- **但核心抽象完全一致**：理解教学版就理解了官方版的骨架

**下一步学习**：

- 第六章：工具与代理——让 LLM 学会"使用工具"
- 99 章：对比官方实现——理解教学版和官方版的取舍

**延伸阅读**：

- 原论文：Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020)
- Survey：Gao et al. "Retrieval-Augmented Generation for Large Language Models: A Survey" (2023)
- 官方文档：LangChain Retrieval 模块、LCEL RAG how-to
- 评估框架：RAGAS（RAG 专用评估指标）

---

/// note | 本章源码索引
- `src/mini_langchain/embeddings/base.py` — Embeddings, FakeEmbeddings, OpenAIEmbeddings
- `src/mini_langchain/vectorstores/base.py` — Document, VectorStore
- `src/mini_langchain/vectorstores/in_memory.py` — InMemoryVectorStore
- `src/mini_langchain/retrieval/splitters.py` — TextSplitter, CharacterTextSplitter, RecursiveCharacterTextSplitter
- `src/mini_langchain/retrieval/loaders.py` — BaseLoader, TextLoader, TextSplitterLoader
- `src/mini_langchain/retrieval/rag.py` — RetrievalQA, format_documents
///
