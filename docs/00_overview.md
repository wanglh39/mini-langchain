# 架构总览

> 理解 LangChain 的关键不在于记住多少个类名，而在于理解其背后的**设计哲学**与**架构分层**。

---

## 一、项目简介

### 1.1 项目目标

Mini-LangChain 是一个**从零复现 LangChain 核心功能**的教学项目。它的目标**不是**造一个能替代官方 LangChain 的生产级框架，而是：

1. **复现骨架** — 逐一实现 LangChain 的核心模块（Runnable、Prompt、LLM、Chain、Memory、RAG、Agent），保留其架构设计与接口语义
2. **逐行讲透** — 每个模块从设计动机、架构设计、源码解析、应用场景、优势局限五个维度展开
3. **对比官方** — 每章末尾附"简化版 vs 官方版"的对比分析，理解裁剪了什么、为什么

### 1.2 项目定位

| 维度 | 官方 LangChain | Mini-LangChain |
|------|----------------|----------------|
| 目标用户 | 生产环境开发者 | 学习者、研究者 |
| 代码量 | ~10万行 | ~3000行 |
| 依赖数 | 50+ | 2（pydantic、numpy） |
| API Key | 必须 | 不需要（FakeLLM） |
| 文档 | 英文为主 | 全中文 |
| 重点 | 功能完整 | 原理讲透 |

### 1.3 与官方 LangChain 的关系

Mini-LangChain **不是**官方 LangChain 的子集或简化版，而是一个**独立的教学复现**：

- **架构忠实**：类名、接口签名、LCEL 语义对齐官方，学完能无缝读官方源码
- **功能精简**：裁剪重试、缓存、流式、批量等生产特性，每行代码都能讲清"为什么"
- **零门槛**：FakeLLM 让所有示例开箱即跑，无需 API Key
- **全中文**：文档、注释、讲解全中文，降低阅读门槛

---

## 二、LangChain 的五条设计哲学

理解 LangChain 的关键不在于记住多少个类名，而在于理解其背后的**设计哲学**。以下五条原则贯穿整个框架：

### 2.1 可组合性 (Composability)

> 把复杂的 LLM 应用拆成可拼装的积木。

LangChain 的核心洞察是：一个 LLM 应用可以被分解为若干**独立、可复用、可组合**的单元：

```
用户输入 → [提示词模板] → [LLM 调用] → [输出解析] → 结构化结果
```

每个方括号内的组件都可以独立替换、测试、复用。这与 Unix 管道哲学一脉相承：

```bash
# Unix 管道: 每个命令是一个可复用组件
cat data.txt | grep "error" | sort | uniq -c
```

```python
# LangChain LCEL: 同样的哲学
chain = prompt | llm | parser
result = chain.invoke({"topic": "猫"})
```

**可组合性的好处**：

- **复用**：一个 `llm` 对象可以在多条链中使用
- **替换**：`FakeLLM` → `ChatOpenAI` 无需改下游代码
- **测试**：每个组件独立测试，再组合测试
- **可视化**：链的结构（`prompt | llm | parser`）一目了然

### 2.2 抽象与实现分离

> 定义统一接口契约，多种实现可互换。

LangChain 为每类组件定义抽象基类（`BaseLLM`、`BaseTool`、`BaseMemory`...），所有具体实现遵循同一契约。这意味着：

```python
# 你可以在不改动任何下游代码的情况下切换模型
llm = FakeLLM()          # 教学演示, 零成本
llm = ChatOpenAI()       # 切换为真实 OpenAI
llm = OllamaLLM()        # 切换为本地模型

# 下游代码完全不变
chain = prompt | llm | parser
```

**抽象层的层次**：

```mermaid
graph TB
    A["Runnable[Input, Output]<br/>最顶层抽象"] --> B["BaseLLM<br/>LLM 抽象"]
    A --> C["BaseTool<br/>工具抽象"]
    A --> D["BaseMemory<br/>记忆抽象"]
    A --> E["BaseRetriever<br/>检索抽象"]

    B --> F["FakeLLM"]
    B --> G["ChatOpenAI"]
    B --> H["OllamaLLM"]

    C --> I["Calculator"]
    C --> J["PythonREPL"]

    style A fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 2.3 声明式编排

> 用 `prompt | llm | parser` 表达流程，而非命令式地一步步调用。

这是 LCEL（LangChain Expression Language）的核心价值。对比：

```python
# 命令式 (旧版 LangChain)
chain = LLMChain(llm=llm, prompt=prompt, output_parser=parser)
result = chain.run(topic="猫")

# 声明式 (LCEL, 新版)
chain = prompt | llm | parser
result = chain.invoke({"topic": "猫"})
```

声明式的好处：**流程即数据**。链可以被序列化、可视化、静态分析、并行优化。

```mermaid
graph LR
    A["声明式: prompt | llm | parser"] --> B["可序列化"]
    A --> C["可可视化"]
    A --> D["可静态分析"]
    A --> E["可并行优化"]
    A --> F["可类型检查"]

    style A fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 2.4 上下文延续

> 让无状态模型"记住"对话。

LLM 本身是无状态的——每次调用都是独立的。Memory 机制在调用之间维护上下文：

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as Chain
    participant M as Memory
    participant L as LLM

    U->>C: "我叫小明"
    C->>M: load_memory_variables()
    M-->>C: {} (空)
    C->>L: invoke("我叫小明")
    L-->>C: "你好小明!"
    C->>M: save_context(输入, 输出)
    C-->>U: "你好小明!"

    U->>C: "我叫什么名字？"
    C->>M: load_memory_variables()
    M-->>C: {history: "Human: 我叫小明\nAI: 你好小明!"}
    C->>L: invoke("我叫什么名字？" + history)
    L-->>C: "你叫小明"
    C-->>U: "你叫小明"
```

### 2.5 能力增强

> 让模型能调用工具、检索知识，突破训练数据的局限。

裸 LLM 只能"说"。Agent + Tool 让它能"做"（调 API、查数据库、执行代码）。RAG 让它能"知道"私有知识。

```mermaid
graph TB
    LLM["裸 LLM<br/>只能说"] --> M1["+ Memory<br/>能记住"]
    M1 --> M2["+ RAG<br/>能知道私有知识"]
    M2 --> M3["+ Tool<br/>能做事"]
    M3 --> M4["+ Agent<br/>能自主决策"]

    style LLM fill:#ffebee
    style M4 fill:#e8f5e9
```

### 2.6 设计哲学总结

```mermaid
graph TB
    P1["可组合性"] --> R["LangChain"]
    P2["抽象与实现分离"] --> R
    P3["声明式编排"] --> R
    P4["上下文延续"] --> R
    P5["能力增强"] --> R

    R --> G["统一框架"]

    style R fill:#e1f5fe,stroke:#01579b,stroke-width:3px
    style G fill:#e8f5e9
```

---

## 三、七层架构详解

### 3.1 架构总览图

```mermaid
graph TB
    subgraph L7["Layer 7 · 代理"]
        direction LR
        A1[ReActAgent]
        A2[AgentExecutor]
    end
    subgraph L6["Layer 6 · 工具"]
        direction LR
        T1[BaseTool]
        T2[Calculator]
        T3[PythonREPL]
        T4[FakeSearch]
    end
    subgraph L5["Layer 5 · 检索"]
        direction LR
        R1[Embeddings]
        R2[VectorStore]
        R3[TextSplitter]
        R4[RetrievalQA]
    end
    subgraph L4["Layer 4 · 记忆"]
        direction LR
        M1[BufferMemory]
        M2[WindowMemory]
        M3[SummaryMemory]
    end
    subgraph L3["Layer 3 · 编排"]
        direction LR
        C1[RunnableSequence]
        C2[RunnableParallel]
        C3[RunnableLambda]
        C4[LLMChain]
    end
    subgraph L2["Layer 2 · 模型 I/O"]
        direction LR
        P1[PromptTemplate]
        P2[ChatPromptTemplate]
        L1[BaseLLM]
        L2a[FakeLLM]
        L2b[ChatOpenAI]
    end
    subgraph L1["Layer 1 · 地基"]
        direction LR
        F1[Runnable]
        F2[CallbackManager]
        F3[OutputParser]
    end

    L7 --> L6
    L7 --> L3
    L6 --> L1
    L5 --> L3
    L4 --> L3
    L3 --> L2
    L2 --> L1

    style L1 fill:#e1f5fe,stroke:#01579b
    style L3 fill:#fff3e0,stroke:#e65100
    style L7 fill:#f3e5f5,stroke:#4a148c
```

### 3.2 Layer 1 · 地基（Foundation）

**职责**：定义所有组件的统一接口和基础设施。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `schema/runnable.py` | `Runnable` | 统一接口 `invoke`/`ainvoke` + `\|` 组合 |
| `schema/runnable_sequence.py` | `RunnableSequence` | 顺序组合 `a \| b \| c` |
| `schema/runnable_parallel.py` | `RunnableParallel` | 并行组合 `{k1: a, k2: b}` |
| `schema/runnable_lambda.py` | `RunnableLambda`, `RunnablePassthrough` | 函数适配器 |
| `schema/callbacks.py` | `CallbackManager` | 回调系统，用于日志监控 |
| `schema/output_parser.py` | `StrOutputParser`, `JsonOutputParser` 等 | 输出解析器 |

**为什么这是地基**：所有上层组件都继承 `Runnable`，因此都能用 `|` 组合。这是 LCEL 的基础。

### 3.3 Layer 2 · 模型 I/O

**职责**：封装提示词模板和 LLM 调用。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `prompts/base.py` | `PromptTemplate` | 变量插值 → 提示词字符串 |
| `prompts/chat.py` | `ChatPromptTemplate` | 对话消息模板 |
| `llms/base.py` | `BaseLLM` | LLM 抽象基类（模板方法模式） |
| `llms/fake.py` | `FakeLLM` | 教学用假模型，零依赖 |
| `llms/openai.py` | `ChatOpenAI` | OpenAI API 封装 |

**关键设计**：

- `PromptTemplate` 是 `Runnable[dict, str]`：输入变量字典，输出提示词
- `BaseLLM` 是 `Runnable[str, str]`：输入提示词，输出回复
- `BaseLLM` 用模板方法模式：子类实现 `_generate`，`invoke` 自动处理回调

### 3.4 Layer 3 · 编排

**职责**：将多个组件组合成可执行的链。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `chains/llm_chain.py` | `LLMChain` | Prompt + LLM + Parser 的语法糖 |
| `chains/sequential_chain.py` | `SequentialChain` | 顺序链（旧版风格） |
| `chains/router_chain.py` | `RouterChain` | 路由链 |
| `chains/conversation_chain.py` | `ConversationChain` | 对话链（带记忆） |

**LCEL vs 旧版 Chain**：

```python
# LCEL（推荐）
chain = prompt | llm | parser

# 旧版 Chain（语法糖，内部用 LCEL）
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
```

### 3.5 Layer 4 · 记忆

**职责**：在无状态 LLM 之间维护对话上下文。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `memory/base.py` | `BaseMemory` | 记忆抽象基类 |
| `memory/buffer.py` | `ConversationBufferMemory` | 完整历史 |
| `memory/window.py` | `ConversationWindowMemory` | 滑动窗口 |
| `memory/summary.py` | `ConversationSummaryMemory` | 摘要记忆 |

### 3.6 Layer 5 · 检索

**职责**：让模型接入私有知识（RAG）。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `embeddings/base.py` | `Embeddings` | 嵌入模型抽象 |
| `vectorstores/base.py` | `VectorStore` | 向量存储抽象 |
| `vectorstores/in_memory.py` | `InMemoryVectorStore` | 内存向量库 |
| `retrieval/splitters.py` | `TextSplitter` | 文本分割 |
| `retrieval/rag.py` | `RetrievalQA` | RAG 链 |

### 3.7 Layer 6 · 工具

**职责**：让模型能调用外部工具。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `tools/base.py` | `BaseTool` | 工具抽象基类 |
| `tools/` | `Calculator`, `PythonREPL`, `FakeSearch` | 具体工具 |

### 3.8 Layer 7 · 代理

**职责**：让模型自主决策调用工具。

| 模块 | 核心类 | 职责 |
|------|--------|------|
| `agents/react.py` | `ReActAgent` | ReAct 推理+行动循环 |
| `agents/agent_executor.py` | `AgentExecutor` | Agent 执行器 |

### 3.9 层间依赖关系

| 层 | 依赖 | 被依赖 | 核心抽象 |
|:--:|------|--------|---------|
| **L1 地基** | 无 | L2-L7 | `Runnable` |
| **L2 模型 I/O** | L1 | L3-L7 | `BaseLLM`, `PromptTemplate` |
| **L3 编排** | L1, L2 | L4-L7 | `RunnableSequence` (LCEL) |
| **L4 记忆** | L2, L3 | L7 | `BaseMemory` |
| **L5 检索** | L2, L3 | L7 | `VectorStore`, `Retriever` |
| **L6 工具** | L1 | L7 | `BaseTool` |
| **L7 代理** | L2, L3, L6 | 无 | `AgentExecutor` |

**关键原则**：每层只依赖其下层。理解了下层，上层就是"组合已有积木"。

### 3.10 数据流图

```mermaid
graph LR
    U["用户输入<br/>dict"] --> P["PromptTemplate<br/>dict → str"]
    P --> L["LLM<br/>str → str"]
    L --> O["OutputParser<br/>str → Any"]
    O --> R["结构化结果"]

    style U fill:#e8f5e9
    style R fill:#e1f5fe
```

### 3.11 RAG 数据流

```mermaid
graph LR
    Q["用户问题<br/>str"] --> RP["RunnableParallel"]
    RP --> R["Retriever<br/>str → list[Doc]"]
    RP --> PT["Passthrough<br/>str → str"]
    R --> P["PromptTemplate<br/>dict → str"]
    PT --> P
    P --> L["LLM<br/>str → str"]
    L --> O["OutputParser<br/>str → str"]
    O --> A["答案"]

    style Q fill:#e8f5e9
    style A fill:#e1f5fe
```

### 3.12 Agent 数据流

```mermaid
graph TB
    Q["用户问题"] --> P1["Prompt<br/>(含工具描述)"]
    P1 --> L1["LLM"]
    L1 --> P2["解析输出<br/>(Thought/Action/Input)"]
    P2 --> D{"是最终答案?"}
    D -->|否| T["执行 Tool"]
    T --> O1["观察结果"]
    O1 --> P1
    D -->|是| A["返回答案"]

    style Q fill:#e8f5e9
    style A fill:#e1f5fe
```

---

## 四、核心设计原则

### 4.1 统一接口

所有组件都是 `Runnable[Input, Output]`，都有 `invoke` 和 `ainvoke` 方法。这是 LCEL 的基础。

```python
# 所有组件都是 Runnable
prompt: Runnable[dict, str]
llm: Runnable[str, str]
parser: Runnable[str, Any]
retriever: Runnable[str, list[Document]]
tool: Runnable[str, str]
memory: Runnable[str, dict]

# 因此都能用 | 组合
chain = prompt | llm | parser
rag = retriever | prompt | llm
```

### 4.2 组合优于继承

用 `|` 运算符组合组件，而不是用 Chain 子类继承。

```python
# ✅ 组合（LCEL）
chain = prompt | llm | parser
qa = retriever | prompt | llm
conv = {"context": retriever, "question": passthrough} | prompt | llm

# ❌ 继承（旧版）
class MyChain(LLMChain):
    ...
class MyQA(RetrievalQA):
    ...
```

### 4.3 类型安全

用泛型 `Generic[Input, Output]` 让类型检查器能验证管道。

```python
prompt: Runnable[dict, str]   # 输入 dict，输出 str
llm: Runnable[str, str]       # 输入 str，输出 str
parser: Runnable[str, int]    # 输入 str，输出 int

chain = prompt | llm | parser  # 推断为 Runnable[dict, int]
result: int = chain.invoke({"x": 1})  # ✓ 类型正确
```

### 4.4 教学优先

为了教学清晰，刻意裁剪了：

- `batch`/`stream`/`transform`（增加复杂度但不增加设计洞察）
- `with_retry`/`with_fallbacks`（生产特性）
- 完整的 `RunnableConfig`（tags/metadata/run_name 等）
- Serializable 持久化

每行代码都能讲清"为什么"，这是教学版的核心原则。

### 4.5 设计原则总结

```mermaid
graph TB
    P1["统一接口"] --> R["Mini-LangChain"]
    P2["组合优于继承"] --> R
    P3["类型安全"] --> R
    P4["教学优先"] --> R
    P5["零门槛"] --> R

    R --> B["可读、可学、可改的代码"]

    style R fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

---

## 五、模块导览

### 5.1 schema 模块（Layer 1）

**职责**：定义所有组件的统一接口和基础设施。

**核心类**：

- `Runnable[Input, Output]` — 统一接口
- `RunnableSequence` — 顺序组合
- `RunnableParallel` — 并行组合
- `RunnableLambda` — 函数适配器
- `RunnablePassthrough` — 透传
- `CallbackManager` — 回调系统
- `BaseOutputParser` / `StrOutputParser` / `JsonOutputParser` — 输出解析器

**典型用法**：

```python
from mini_langchain.schema import RunnableLambda, StrOutputParser

chain = RunnableLambda(str.upper) | StrOutputParser()
result = chain.invoke("hello")  # "HELLO"
```

### 5.2 prompts 模块（Layer 2）

**职责**：提示词模板，变量插值。

**核心类**：

- `PromptTemplate` — 普通模板 `Runnable[dict, str]`
- `ChatPromptTemplate` — 对话模板

**典型用法**：

```python
from mini_langchain.prompts import PromptTemplate

prompt = PromptTemplate("讲一个关于{topic}的{style}")
result = prompt.invoke({"topic": "猫", "style": "笑话"})
# "讲一个关于猫的笑话"
```

### 5.3 llms 模块（Layer 2）

**职责**：LLM 模型封装。

**核心类**：

- `BaseLLM` — 抽象基类（模板方法模式）
- `FakeLLM` — 教学用假模型
- `ChatOpenAI` — OpenAI 封装

**典型用法**：

```python
from mini_langchain.llms import FakeLLM

llm = FakeLLM(response_func=lambda p: f"回复: {p}")
result = llm.invoke("你好")  # "回复: 你好"
```

### 5.4 chains 模块（Layer 3）

**职责**：链式编排。

**核心类**：

- `LLMChain` — Prompt + LLM + Parser 语法糖
- `SequentialChain` — 顺序链
- `RouterChain` — 路由链
- `ConversationChain` — 对话链

**典型用法**：

```python
from mini_langchain.chains import LLMChain

chain = LLMChain(prompt=prompt, llm=llm)
result = chain.invoke({"topic": "猫"})
```

### 5.5 memory 模块（Layer 4）

**职责**：对话记忆。

**核心类**：

- `BaseMemory` — 抽象基类
- `ConversationBufferMemory` — 完整历史
- `ConversationWindowMemory` — 滑动窗口
- `ConversationSummaryMemory` — 摘要记忆

**典型用法**：

```python
from mini_langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
memory.save_context("我叫小明", "你好小明")
history = memory.load_memory_variables({})  # {"history": "Human: 我叫小明\nAI: 你好小明"}
```

### 5.6 embeddings 模块（Layer 5）

**职责**：文本嵌入模型。

**核心类**：

- `Embeddings` — 抽象基类
- `FakeEmbeddings` — 教学用假嵌入

### 5.7 vectorstores 模块（Layer 5）

**职责**：向量存储与相似度检索。

**核心类**：

- `VectorStore` — 抽象基类
- `InMemoryVectorStore` — 内存向量库

### 5.8 retrieval 模块（Layer 5）

**职责**：检索与 RAG。

**核心类**：

- `TextSplitter` — 文本分割
- `RetrievalQA` — RAG 链

### 5.9 tools 模块（Layer 6）

**职责**：工具定义。

**核心类**：

- `BaseTool` — 抽象基类
- `Calculator` — 计算器工具
- `PythonREPL` — Python 执行工具
- `FakeSearch` — 模拟搜索工具

### 5.10 agents 模块（Layer 7）

**职责**：代理（自主决策调用工具）。

**核心类**：

- `ReActAgent` — ReAct 推理+行动
- `AgentExecutor` — Agent 执行器

---

## 六、快速上手

### 6.1 安装

```bash
# 使用 uv（推荐，速度极快）
uv sync

# 或使用 pip
pip install -e .
```

### 6.2 第一个示例

```python
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

# 创建组件
prompt = PromptTemplate("用中文回答: {question}")
llm = FakeLLM(response_func=lambda p: f"答案是: {p.split(': ')[-1]}")
parser = StrOutputParser()

# 用 LCEL 组合
chain = prompt | llm | parser

# 执行
result = chain.invoke({"question": "1+1等于几?"})
print(result)
```

### 6.3 运行示例

```bash
# 运行快速开始示例（使用 FakeLLM，无需 API Key）
uv run python examples/01_quickstart.py

# 运行 RAG 示例
uv run python examples/02_rag.py

# 运行 Agent 示例
uv run python examples/03_agents.py
```

### 6.4 切换为真实 OpenAI

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY
uv run python examples/01_quickstart.py --real
```

### 6.5 本地预览文档

```bash
uv run mkdocs serve
# 访问 http://127.0.0.1:8000
```

---

## 七、技术栈选型

### 7.1 Python 版本

**选择**：Python 3.10+

**原因**：

- `match/case` 语句（3.10+）
- `TypeVar` 泛型语法成熟
- `asyncio.to_thread`（3.9+，实际用 3.10）
- 类型标注语法 `X | None`（3.10+）

### 7.2 依赖选择

| 依赖 | 版本 | 用途 | 是否必需 |
|------|------|------|:--------:|
| `pydantic` | >=2.0 | 数据验证（PydanticOutputParser） | ✅ |
| `numpy` | >=1.24 | 向量运算（余弦相似度） | ✅ |
| `openai` | >=1.0 | OpenAI API 调用 | 可选 |
| `faiss-cpu` | >=1.7 | 向量检索加速 | 可选 |

**极简依赖**：核心功能只需 `pydantic` + `numpy`，共 2 个直接依赖。

### 7.3 构建工具

**选择**：`hatchling`（通过 `uv` 管理）

**原因**：

- `uv` 速度极快（比 pip 快 10-100x）
- `hatchling` 是现代 Python 构建后端
- 支持 PEP 621 元数据

### 7.4 测试框架

**选择**：`pytest` + `pytest-cov`

**配置**：

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
addopts = ["-v", "--tb=short", "--strict-markers"]
```

**测试结构**：镜像 `src` 结构

```
tests/
  schema/
    test_runnable.py
    test_runnable_sequence.py
    ...
  prompts/
    test_base.py
    ...
```

### 7.5 代码质量工具

| 工具 | 用途 | 配置 |
|------|------|------|
| `ruff` | 代码检查 + 格式化 | 行宽 100，目标 py310 |
| `mypy` | 类型检查 | strict 模式 |
| `pytest-cov` | 覆盖率 | 目标 90%+ |

### 7.6 文档工具

**选择**：`MkDocs Material`

**配置特点**：

- 中文支持（`language: zh`，`Noto Sans SC` 字体）
- mermaid 图支持（`mkdocs-mermaid2-plugin`）
- API 参考自动生成（`mkdocstrings`）
- 深色模式切换
- 代码复制按钮

### 7.7 技术栈总结

```mermaid
graph TB
    subgraph 核心依赖
        P["Python 3.10+"]
        PD["pydantic 2.0+"]
        NP["numpy 1.24+"]
    end
    subgraph 开发工具
        UV["uv"]
        HT["hatchling"]
        RF["ruff"]
        MP["mypy"]
        PT["pytest"]
    end
    subgraph 文档
        MK["MkDocs Material"]
        MD["mermaid"]
        DS["mkdocstrings"]
    end
    subgraph 可选依赖
        OA["openai"]
        FS["faiss-cpu"]
    end

    style P fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

---

## 八、项目结构

### 8.1 目录树

```
mini-langchain/
├── src/mini_langchain/          # 源码包
│   ├── __init__.py              # 顶层导出
│   ├── schema/                  # Layer 1: Runnable + LCEL + Callbacks
│   │   ├── __init__.py
│   │   ├── runnable.py          # Runnable 基类
│   │   ├── runnable_sequence.py # RunnableSequence
│   │   ├── runnable_parallel.py # RunnableParallel
│   │   ├── runnable_lambda.py   # RunnableLambda + Passthrough
│   │   ├── callbacks.py         # 回调系统
│   │   └── output_parser.py     # 输出解析器
│   ├── prompts/                 # Layer 2: 提示词模板
│   │   ├── __init__.py
│   │   ├── base.py              # PromptTemplate
│   │   └── chat.py              # ChatPromptTemplate
│   ├── llms/                    # Layer 2: LLM 封装
│   │   ├── __init__.py
│   │   ├── base.py              # BaseLLM
│   │   ├── fake.py              # FakeLLM
│   │   └── openai.py            # ChatOpenAI
│   ├── chains/                  # Layer 3: 链式编排
│   │   ├── __init__.py
│   │   ├── llm_chain.py         # LLMChain
│   │   ├── sequential_chain.py  # SequentialChain
│   │   ├── router_chain.py      # RouterChain
│   │   └── conversation_chain.py
│   ├── memory/                  # Layer 4: 对话记忆
│   │   ├── __init__.py
│   │   ├── base.py              # BaseMemory
│   │   ├── buffer.py            # BufferMemory
│   │   ├── window.py            # WindowMemory
│   │   └── summary.py           # SummaryMemory
│   ├── embeddings/              # Layer 5: 嵌入模型
│   │   ├── __init__.py
│   │   └── base.py
│   ├── vectorstores/            # Layer 5: 向量存储
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── in_memory.py
│   ├── retrieval/               # Layer 5: 检索与 RAG
│   │   ├── __init__.py
│   │   ├── splitters.py
│   │   ├── loaders.py
│   │   └── rag.py
│   ├── tools/                   # Layer 6: 工具
│   │   ├── __init__.py
│   │   └── base.py
│   └── agents/                  # Layer 7: 代理
│       ├── __init__.py
│       ├── react.py
│       └── agent_executor.py
├── examples/                    # 可运行示例
│   ├── 01_quickstart.py
│   ├── 02_rag.py
│   └── 03_agents.py
├── tests/                       # 测试（镜像 src 结构）
├── docs/                        # MkDocs 教学文档
├── pyproject.toml               # 项目配置
├── mkdocs.yml                   # 文档配置
└── README.md
```

### 8.2 文件说明

| 路径 | 行数 | 说明 |
|------|:----:|------|
| `schema/runnable.py` | 149 | Runnable 基类，LCEL 核心 |
| `schema/runnable_sequence.py` | 92 | 顺序组合 |
| `schema/runnable_parallel.py` | 104 | 并行组合 |
| `schema/runnable_lambda.py` | 105 | 函数适配器 |
| `schema/callbacks.py` | ~100 | 回调系统 |
| `schema/output_parser.py` | ~150 | 输出解析器 |
| `prompts/base.py` | 130 | 提示词模板 |
| `llms/base.py` | 94 | LLM 抽象基类 |
| `llms/fake.py` | 82 | 教学用假模型 |
| `chains/llm_chain.py` | 98 | LLMChain 语法糖 |

---

## 九、学习路线

### 9.1 推荐阅读顺序

```mermaid
graph LR
    A["架构总览<br/>(本章)"] --> B["Runnable + LCEL"]
    B --> C["回调系统"]
    C --> D["输出解析器"]
    D --> E["提示词模板"]
    E --> F["LLM 封装"]
    F --> G["LCEL 详解"]
    G --> H["LLMChain"]
    H --> I["记忆"]
    I --> J["检索与 RAG"]
    J --> K["工具与代理"]
    K --> L["对比官方"]

    style A fill:#e1f5fe
    style B fill:#e1f5fe
    style L fill:#f3e5f5
```

### 9.2 每章学习目标

| 顺序 | 章节 | 核心问题 | 预计时长 | 学习目标 |
|:----:|------|---------|:--------:|---------|
| 1 | 架构总览 | LangChain 的设计哲学是什么？ | 15 min | 理解五条设计哲学和七层架构 |
| 2 | Runnable 与 LCEL | 为什么 `a \| b` 能跑通？ | 30 min | 理解 Runnable 接口和 `|` 运算符 |
| 3 | 回调系统 | 如何观察执行过程？ | 20 min | 理解回调模式和事件触发 |
| 4 | 输出解析器 | 如何结构化 LLM 输出？ | 20 min | 理解 Str/Json/Pydantic 解析器 |
| 5 | 提示词模板 | 模板如何变成 Runnable？ | 20 min | 理解变量插值和 partial |
| 6 | LLM 封装 | 如何抽象不同的模型？ | 25 min | 理解模板方法模式和 FakeLLM |
| 7 | LCEL 详解 | 声明式编排的底层魔法 | 35 min | 理解管道、并行、展平优化 |
| 8 | LLMChain | 旧版 API 与 LCEL 的关系 | 15 min | 理解语法糖和迁移路径 |
| 9 | 记忆 | 让无状态模型"记住"对话 | 30 min | 理解 Buffer/Window/Summary |
| 10 | 检索与 RAG | 让模型接入私有知识 | 40 min | 理解嵌入、向量库、检索链 |
| 11 | 工具与代理 | 让模型自主调用工具 | 45 min | 理解 ReAct 循环和工具调用 |
| 12 | 对比官方实现 | 简化版裁剪了什么？ | 20 min | 理解教学版与官方版的差异 |

### 9.3 学习路线图

```mermaid
graph TB
    subgraph 基础阶段
        A1["架构总览"] --> A2["Runnable + LCEL"]
        A2 --> A3["回调 + 解析器"]
    end
    subgraph 核心阶段
        A3 --> B1["Prompt + LLM"]
        B1 --> B2["LCEL 详解"]
        B2 --> B3["LLMChain"]
    end
    subgraph 进阶阶段
        B3 --> C1["记忆"]
        C1 --> C2["RAG"]
        C2 --> C3["工具 + Agent"]
    end
    subgraph 总结阶段
        C3 --> D1["对比官方"]
    end

    style A1 fill:#e1f5fe
    style D1 fill:#f3e5f5
```

### 9.4 不同读者的推荐路径

**初学者**：按顺序阅读 1-12 章，每章运行示例代码。

**有 LangChain 经验者**：跳过 1-2 章，直接读 3-12 章，重点关注"对比官方"部分。

**框架设计者**：重点读 2（Runnable）、7（LCEL）、12（对比），理解设计决策。

**面试准备者**：重点读 2（Runnable）、7（LCEL）、11（Agent），每章的"延伸思考"部分。

---

## 十、与官方 LangChain 的定位差异

### 10.1 裁剪边界

| 维度 | 官方 LangChain | 本教学版 | 裁剪原因 |
|------|---------------|---------|---------|
| Runnable 方法 | invoke/ainvoke/batch/abatch/stream/astream/transform... | invoke/ainvoke | 聚焦核心语义 |
| 配置系统 | RunnableConfig (回调/标签/超时/重试...) | 仅 callbacks | 降低认知负担 |
| 模型集成 | 70+ 种 LLM 集成 | FakeLLM + ChatOpenAI | 保留抽象, 精简实现 |
| 向量库 | 50+ 种 VectorStore | InMemory + FAISS(可选) | 讲清检索本质 |
| Agent 类型 | ReAct/OpenAI Functions/Plan-Exec/Tree of Thought... | ReAct | 理解一种即可举一反三 |
| 序列化 | 完整 Serializable 体系 | 无 | 非教学重点 |
| 异步 | 完整 async/await 双栈 | 同步为主, 异步留接口 | 教学主线讲同步 |
| 文档加载器 | 50+ 种 Loader | 简单 TextLoader | 非核心 |
| 输出解析器 | 20+ 种 Parser | Str/Json/CommaSeparated/Pydantic | 覆盖主要模式 |

### 10.2 保留的核心

| 特性 | 保留原因 |
|------|---------|
| `Runnable` 统一接口 | LCEL 的灵魂 |
| `\|` 运算符组合 | LCEL 的核心语法 |
| `invoke`/`ainvoke` | 核心执行接口 |
| `RunnableSequence` 展平 | 工程优化 |
| `RunnableParallel` | RAG 必需 |
| `RunnableLambda` 自动包装 | 易用性 |
| `FakeLLM` | 零门槛教学 |
| 回调系统 | 可观测性基础 |
| 七层架构 | 理解整体设计 |

### 10.3 代码量对比

| 模块 | 教学版 | 官方版 | 比例 |
|------|:------:|:------:|:----:|
| schema | ~600 行 | ~5000 行 | 12% |
| prompts | ~200 行 | ~2000 行 | 10% |
| llms | ~250 行 | ~10000 行 | 2.5% |
| chains | ~300 行 | ~3000 行 | 10% |
| memory | ~250 行 | ~1500 行 | 17% |
| retrieval | ~400 行 | ~5000 行 | 8% |
| tools | ~150 行 | ~2000 行 | 7.5% |
| agents | ~300 行 | ~4000 行 | 7.5% |
| **总计** | **~2450 行** | **~32500 行** | **7.5%** |

教学版用 7.5% 的代码量覆盖了 80% 的核心设计。

---

## 十一、FAQ

### Q1: 为什么不用官方 LangChain 学习？

官方 LangChain 代码量大（3万+行）、依赖多（50+）、API 变化快，对初学者不友好。Mini-LangChain 用 7.5% 的代码量讲透 80% 的核心设计，且零依赖可运行。

### Q2: 学完 Mini-LangChain 能直接用官方 LangChain 吗？

可以。Mini-LangChain 的类名、接口签名、LCEL 语义对齐官方，学完能无缝读官方源码。主要差异是官方版有更多方法（batch/stream/transform）和集成（70+ LLM）。

### Q3: FakeLLM 能模拟真实 LLM 的行为吗？

FakeLLM 有三种模式：

1. **echo 模式**：原样回显（最简单）
2. **list 模式**：按预设列表返回（模拟多轮对话）
3. **func 模式**：用自定义函数生成（模拟任意行为）

教学中 90% 的需求都能覆盖。需要真实 LLM 行为时切换为 `ChatOpenAI`。

### Q4: 为什么用 `|` 而不是 `+` 组合？

`|` 在 Unix shell 中表示管道，语义是"前一步输出作为后一步输入"，与 LCEL 一致。`+` 暗示可交换的拼接，但管道不可交换（`prompt | llm` ≠ `llm | prompt`）。

### Q5: 教学版适合生产环境用吗？

不适合。教学版裁剪了重试、降级、流式、批量等生产特性，且未做性能优化。生产环境请用官方 LangChain。

### Q6: 为什么不支持 Python 3.9？

因为用了 3.10+ 的语法：

- `match/case` 语句
- 类型标注 `X | None`（3.10+）
- `asyncio.to_thread`（3.9+ 但建议 3.10+）

### Q7: 如何贡献代码？

1. Fork 仓库
2. 创建特性分支
3. 提交 PR（请确保通过 `ruff check`、`mypy`、`pytest`）

### Q8: 文档中的 mermaid 图不显示？

确保安装了 `mkdocs-mermaid2-plugin`：

```bash
uv sync --extra docs
uv run mkdocs serve
```

### Q9: 为什么有些方法标注 `Any` 类型？

教学版为了简洁，组合运算符返回 `Runnable[Any, Any]`，丢失了精确类型。官方版用 `@overload` 提供精确类型。这是教学版刻意简化的部分。

### Q10: 如何在面试中讲解 LCEL？

重点讲三点：

1. **设计动机**：解决类爆炸，统一所有组件为 `input → output`
2. **核心实现**：`Runnable` + `__or__` + `RunnableSequence`（展平优化）
3. **工程技巧**：延迟导入解循环依赖、`ainvoke` 默认包装、自动函数包装

---

## 十二、核心抽象：Runnable

整个框架的地基是 `Runnable`——一个定义了 `invoke` / `ainvoke` / `__or__` 的抽象基类：

```python
class Runnable:
    """所有组件的统一接口。"""

    def invoke(self, input, config=None) -> output:
        """同步执行。"""
        raise NotImplementedError

    async def ainvoke(self, input, config=None) -> output:
        """异步执行 (默认走同步包装)。"""
        return await asyncio.to_thread(self.invoke, input, config)

    def __or__(self, other):
        """管道运算符: self | other → RunnableSequence。"""
        return RunnableSequence(self, other)

    def pipe(self, *others):
        """链式方法: self.pipe(a, b, c) 等价于 self | a | b | c。"""
        ...
```

**为什么这很重要？** 因为一旦所有组件都是 `Runnable`，它们就能用 `|` 自由组合：

```python
# PromptTemplate 是 Runnable (输入: dict → 输出: str)
# BaseLLM 是 Runnable (输入: str → 输出: str)
# OutputParser 是 Runnable (输入: str → 输出: 任意类型)

chain = prompt | llm | parser   # 全是 Runnable, 所以能 |
result = chain.invoke({"topic": "猫"})
```

详细解析见 [1.1 Runnable 与 LCEL](01_runnable.md)。

---

## 十三、推荐学习路径

```mermaid
graph LR
    A[架构总览] --> B[Runnable + LCEL]
    B --> C[Prompt + LLM]
    C --> D[链式编排]
    D --> E[记忆]
    E --> F[RAG]
    F --> G[工具 + Agent]
    G --> H[对比官方]

    style A fill:#e1f5fe
    style B fill:#e1f5fe
    style H fill:#f3e5f5
```

**关键原则**：每层只依赖其下层。理解了下层，上层就是"组合已有积木"。

---

## 十四、项目阶段路线图

/// abstract | 项目阶段路线图
- **P0** 项目初始化 ✅
- **P1** Foundation: Runnable + LCEL + Callback + OutputParser ✅
- **P2** Model I/O: Prompt + LLM + FakeLLM + LLMChain ✅
- **P3** Chains: LCEL 完整 + Sequential + Router ✅
- **P4** Memory: Buffer / Window / Summary ✅
- **P5** RAG: Embeddings + VectorStore + RetrievalQA ✅
- **P6** Tools + Agents: BaseTool + ReAct + AgentExecutor ✅
- **P7** 工程化: 测试补全 + CI + GitHub Pages 上线 ✅
///

---

## 十五、总结

### 15.1 核心要点

```mermaid
graph TB
    A["Mini-LangChain"] --> B["五条设计哲学"]
    A --> C["七层架构"]
    A --> D["LCEL 核心抽象"]
    A --> E["教学优先原则"]

    B --> B1["可组合性"]
    B --> B2["抽象与实现分离"]
    B --> B3["声明式编排"]
    B --> B4["上下文延续"]
    B --> B5["能力增强"]

    C --> C1["L1 地基: Runnable"]
    C --> C2["L2 模型 I/O"]
    C --> C3["L3 编排"]
    C --> C4["L4 记忆"]
    C --> C5["L5 检索"]
    C --> C6["L6 工具"]
    C --> C7["L7 代理"]

    style A fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 15.2 学习建议

1. **先读架构总览**（本章），建立整体认知
2. **再读 Runnable + LCEL**，理解核心抽象
3. **按层次顺序学习**，每层理解后再上一层
4. **每章运行示例**，动手实践
5. **对比官方实现**，理解取舍之道

### 15.3 下一步

/// note | 下一步
前往 [1.1 Runnable 与 LCEL](01_runnable.md) 开始编码之旅，理解 LCEL 的核心抽象。
///

### 15.4 术语表

| 术语 | 解释 |
|------|------|
| LCEL | LangChain Expression Language，用 `\|` 组合 Runnable 的声明式语法 |
| Runnable | LCEL 的核心抽象，统一所有组件的接口 |
| LLM | Large Language Model，大语言模型 |
| RAG | Retrieval-Augmented Generation，检索增强生成 |
| Agent | 能自主决策调用工具的 LLM |
| ReAct | Reasoning + Acting，推理行动循环 |
| FakeLLM | 教学用假模型，无需 API Key |
| LCEL 管道 | `a \| b \| c` 组合方式 |
| 展平优化 | RunnableSequence 自动展平避免嵌套 |
| 模板方法模式 | 基类定义骨架，子类实现可变部分 |

### 15.5 参考资源

- [LangChain 官方文档](https://python.langchain.com/)
- [LCEL 设计文档](https://python.langchain.com/docs/expression_language/)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)
- [PEP 484 — Type Hints](https://peps.python.org/pep-0484/)
- [MkDocs Material](https://squidfunk.github.io/mkdocs-material/)

### 15.6 设计模式索引

| 模式 | 在 Mini-LangChain 中的体现 |
|------|---------------------------|
| 模板方法模式 | `BaseLLM.invoke` 调用 `_generate` |
| 装饰器模式 | `with_retry`、`with_fallbacks`（官方版） |
| 适配器模式 | `RunnableLambda` 适配普通函数 |
| 组合模式 | `RunnableSequence`、`RunnableParallel` |
| 泛型编程 | `Generic[Input, Output]` |
| 观察者模式 | 回调系统 |
| 策略模式 | `RouterChain` 路由选择 |
| 迭代器模式 | Agent 的 ReAct 循环 |

### 15.7 完整知识图谱

```mermaid
graph TB
    ML["Mini-LangChain"]

    ML --> P["设计哲学"]
    ML --> A["七层架构"]
    ML --> T["技术栈"]
    ML --> L["学习路线"]

    P --> P1["可组合性"]
    P --> P2["抽象分离"]
    P --> P3["声明式"]
    P --> P4["上下文延续"]
    P --> P5["能力增强"]

    A --> A1["L1: Runnable"]
    A --> A2["L2: Prompt + LLM"]
    A --> A3["L3: Chains"]
    A --> A4["L4: Memory"]
    A --> A5["L5: RAG"]
    A --> A6["L6: Tools"]
    A --> A7["L7: Agents"]

    T --> T1["Python 3.10+"]
    T --> T2["pydantic + numpy"]
    T --> T3["uv + hatchling"]
    T --> T4["pytest + ruff + mypy"]
    T --> T5["MkDocs Material"]

    L --> L1["基础: Runnable"]
    L --> L2["核心: Prompt + LLM"]
    L --> L3["进阶: Memory + RAG"]
    L --> L4["高级: Agent"]
    L --> L5["总结: 对比官方"]

    style ML fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 15.8 常见误区

**误区 1：Mini-LangChain 是官方版的简化**

不是。它是一个独立的教学复现，架构忠实但实现独立。

**误区 2：学完就能用官方 LangChain**

学完能**读懂**官方源码，但官方版有更多方法（batch/stream）和集成（70+ LLM），需要额外学习。

**误区 3：FakeLLM 没用**

FakeLLM 让所有示例开箱即跑，零门槛教学。且其三种模式（echo/list/func）能覆盖教学中 90% 的需求。

**误区 4：LCEL 只是语法糖**

LCEL 不只是语法糖，它还提供了：

- 统一接口（所有组件都是 Runnable）
- 自动异步（ainvoke 默认包装）
- 类型安全（泛型）
- 展平优化（避免嵌套）

**误区 5：七层架构是固定的**

七层架构是教学上的概念分层，实际模块间依赖更灵活。例如 L6 工具只依赖 L1，不依赖 L2-L5。

### 15.9 总结的总结

Mini-LangChain 用 7.5% 的代码量讲透了 LangChain 80% 的核心设计。理解了：

- **五条设计哲学**：可组合性、抽象分离、声明式、上下文延续、能力增强
- **七层架构**：从地基 Runnable 到顶层 Agent
- **LCEL 核心**：`Runnable` + `|` 运算符 + `invoke`/`ainvoke`

就理解了现代 LangChain 的设计哲学。接下来，让我们深入每一层，逐行讲透每个模块。

---

/// abstract | 本章小结
本章从项目简介、设计哲学、七层架构、核心原则、模块导览、快速上手、技术栈、项目结构、学习路线、定位差异、FAQ 十一个维度全面介绍了 Mini-LangChain。核心要点：

1. **设计哲学**：可组合性、抽象分离、声明式、上下文延续、能力增强
2. **七层架构**：L1 地基 → L2 模型 I/O → L3 编排 → L4 记忆 → L5 检索 → L6 工具 → L7 代理
3. **核心抽象**：Runnable + LCEL（`|` 运算符）
4. **技术栈**：Python 3.10+ + pydantic + numpy + uv + MkDocs
5. **学习路线**：按层次顺序，每层理解后再上一层
6. **定位差异**：教学版用 7.5% 代码讲透 80% 设计
///

---

## 十六、补充：架构决策记录

### 16.1 ADR-001：选择 Runnable 而非 Chain 子类

**决策**：用 `Runnable` + `|` 运算符代替 50+ Chain 子类。

**原因**：类爆炸问题严重，每种组合一个类难以维护。

**后果**：LCEL 统一了组合方式，但需要学习运算符重载。

### 16.2 ADR-002：默认用线程池包装 ainvoke

**决策**：`ainvoke` 默认用 `asyncio.to_thread` 包装 `invoke`。

**原因**：子类只需实现同步 `invoke` 即可获得异步能力。

**后果**：性能不如原生异步，但教学简洁性优先。

### 16.3 ADR-003：FakeLLM 作为默认模型

**决策**：所有示例默认使用 `FakeLLM`，无需 API Key。

**原因**：降低学习门槛，开箱即跑。

**后果**：需要切换为真实模型时需手动配置。

### 16.4 ADR-004：裁剪 batch/stream/transform

**决策**：不实现 `batch`/`stream`/`transform` 方法。

**原因**：增加复杂度但不增加设计洞察。

**后果**：不适合高并发生产场景，但教学目标达成。

### 16.5 ADR-005：用 mermaid 图代替文字描述

**决策**：文档中大量使用 mermaid 图。

**原因**：一图胜千言，架构图、流程图、时序图更直观。

**后果**：需要 mermaid 插件支持，但 MkDocs Material 默认支持。
