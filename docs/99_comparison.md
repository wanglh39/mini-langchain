# 对比官方实现

> 逐模块对比 Mini-LangChain 与官方 LangChain 的差异、取舍与教学价值。

---

## 一、总体对比

Mini-LangChain 是为**理解原理**而生的教学项目，官方 LangChain 是为**生产使用**而生的工程项目。两者目标不同，导致代码量、依赖、测试规模差异巨大。

### 1.1 总体数据

| 维度 | Mini-LangChain | 官方 LangChain | 比例 |
|------|----------------|----------------|------|
| 代码量 | ~1000 行 | ~50000+ 行 | 1:50 |
| 模块数 | 7 层 | 10+ 层 | 1:1.5 |
| 依赖 | numpy + pydantic | 50+ 依赖 | 1:25 |
| 测试 | 232 个 | 3000+ 个 | 1:13 |
| 文档 | 7 章 + 对比 | 数百页 | 1:50 |
| 目标 | 理解原理 | 生产使用 | - |
| 学习曲线 | 1-2 天 | 1-2 周 | 1:7 |

### 1.2 设计哲学对比

| 维度 | Mini-LangChain | 官方 LangChain |
|------|----------------|----------------|
| 核心目标 | 讲清每个设计决策 | 覆盖所有生产场景 |
| 代码风格 | 极简，每行有教学意义 | 工程化，含完整错误处理 |
| 依赖策略 | 零依赖（除 numpy/pydantic） | 丰富集成（按需安装） |
| API 稳定性 | 不保证向后兼容 | SemVer + deprecation policy |
| 测试覆盖 | 核心路径 100% | 整体 90%+ |
| 文档风格 | 源码即文档 | 独立文档站 + 示例库 |

### 1.3 适合人群

| 人群 | 推荐版本 | 理由 |
|------|---------|------|
| 初学者 | Mini | 理解原理，不被细节淹没 |
| 源码阅读者 | Mini | 1000 行可通读，50000 行难 |
| 教学场景 | Mini | 课堂演示，学生可改源码 |
| 原型开发 | 官方 | 快速搭建，功能齐全 |
| 生产部署 | 官方 | 稳定、性能、生态 |
| 二次开发 | 两者结合 | 先学 Mini 理原理，再用官方做生产 |

### 1.4 代码量分布对比

```mermaid
pie title 教学版代码量分布
    "Schema/Runnable" : 150
    "Prompts/LLMs" : 200
    "Chains" : 150
    "Memory" : 100
    "RAG" : 300
    "Tools/Agents" : 250
```

```mermaid
pie title 官方版代码量分布（估算）
    "Schema/Runnable" : 2000
    "Prompts/LLMs" : 3800
    "Chains" : 2000
    "Memory" : 1500
    "RAG" : 10000
    "Tools/Agents" : 5000
    "集成/工具" : 25000
    "测试/文档" : 5000
```

**洞察**：教学版代码均匀分布在 6 个模块，官方版大量代码集中在"集成/工具"（各种第三方服务适配）和"RAG"（各种向量库/嵌入模型适配）。这正是教学版"讲核心不讲集成"的体现。

---

## 二、逐模块对比

### 2.1 Layer 1: Schema (Runnable + LCEL)

这是整个 LangChain 的基石——所有组件的统一接口。

#### 详细对比表

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `invoke` / `ainvoke` | ✅ | ✅ |
| `batch` / `stream` | ❌ | ✅ |
| `|` 管道运算符 | ✅ | ✅ |
| `RunnableSequence` | ✅ | ✅ |
| 展平优化 | ✅ | ✅ |
| `RunnablePassthrough` | ✅ | ✅ |
| `RunnablePassthrough.assign` | ❌ | ✅ |
| `RunnableLambda` | ✅ | ✅ |
| `with_fallbacks` / `with_retry` | ❌ | ✅ |
| `with_config` / `bind` | ❌ | ✅ |
| 类型安全 (Generic) | ✅ | ✅ |
| `RunnableConfig` | ✅ 基础 | ✅ 完整（回调、标签、元数据） |

#### 教学版 Runnable 核心结构

```python
class Runnable(Generic[Input, Output]):
    """所有组件的统一接口。"""
    def invoke(self, input: Input, config=None) -> Output:
        raise NotImplementedError

    async def ainvoke(self, input: Input, config=None) -> Output:
        return await asyncio.to_thread(self.invoke, input, config)

    def __or__(self, other):
        return RunnableSequence(self, other)
```

#### 官方版 Runnable 多出的能力

```python
# 1. batch：批量并行调用
results = chain.batch([input1, input2, input3])  # 并行处理

# 2. stream：流式输出
for chunk in chain.stream(input):
    print(chunk, end="")  # token by token

# 3. with_fallbacks：备选 Runnable
robust_chain = chain.with_fallbacks([backup_chain])

# 4. with_retry：自动重试
reliable_chain = chain.with_retry(stop_after_attempt=3)

# 5. assign：在 Passthrough 上附加字段
enriched = RunnablePassthrough.assign(extra=lambda x: compute(x))
```

**教学价值**：`|` 运算符 + RunnableSequence 展平 = LCEL 的全部核心。理解了这两点就理解了 LCEL。

**官方多出的**：

- `batch`：批量并行调用
- `stream`：流式输出（token by token）
- `with_fallbacks`：备选 Runnable，主失败时自动切换
- `with_retry`：自动重试
- `assign`：在 Passthrough 上附加字段

这些是**生产特性**，不影响对核心抽象的理解。

#### 为什么教学版不实现 batch/stream？

1. **增加复杂度**：batch 需并发控制，stream 需生成器协议
2. **偏离教学目标**：教学目标是讲清"统一接口 + 组合"，而非"并发/流式"
3. **可由官方版补充**：理解了 invoke，看官方 batch/stream 实现就懂了

### 2.2 Layer 2: Prompts + LLMs

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `PromptTemplate` | `str.format` | jinja2 可选 |
| `ChatPromptTemplate` | ✅ | ✅ |
| `MessagesPlaceholder` | ❌ | ✅ |
| `FakeLLM` | echo/list/func | ✅ |
| `BaseLLM` 模板方法 | ✅ `_generate` | ✅ `_generate` + `_agenerate` |
| `ChatOpenAI` | 基础 | 完整 + 流式 + 工具调用 + 视觉 |
| `ChatAnthropic` | ❌ | ✅ |
| `ChatOllama` (本地) | ❌ | ✅ |
| 流式生成 | ❌ | ✅ |
| 工具调用 | ❌ | ✅ |
| 批量请求 | ❌ | ✅ |
| Token 计数 | ❌ | ✅ |
| 速率限制 | ❌ | ✅ |

**教学价值**：`BaseLLM.invoke` → `_generate` 的模板方法模式是核心。`FakeLLM` 的三种模式（echo/list/func）足以测试所有场景。

**官方多出的**：

- 多模型集成（Anthropic、Google、Mistral、Ollama...）
- 流式生成（token by token）
- 原生工具调用（Function Calling）
- 视觉模型（图片输入）

### 2.3 Layer 3: Chains

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `LLMChain` | LCEL 语法糖 | deprecated |
| `SequentialChain` | ✅ | deprecated |
| `RouterChain` | ✅ | deprecated |
| `TransformChain` | ❌ | deprecated |
| LCEL 管道 | ✅ 推荐 | ✅ 推荐 |
| `RunnableWithMessageHistory` | ❌ | ✅ |

**关键洞察**：官方已将所有专门 Chain 子类 deprecated，推荐 LCEL。教学版保留了旧类以展示演进历史——理解"为什么 deprecated"比"怎么用"更有价值。

**演进逻辑**：

```
v0.1: LLMChain (专门类)
  ↓ 发现组合需求
v0.2: SequentialChain, RouterChain (更多专门类)
  ↓ 类爆炸，难以维护
v0.3: LCEL (统一抽象，组合代替继承)
  ↓ 所有专门类 deprecated
v0.4: LangGraph (图结构，更通用)
```

### 2.4 Layer 4: Memory

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `ConversationBufferMemory` | ✅ | ✅ |
| `ConversationBufferWindowMemory` | ✅ | ✅ |
| `ConversationSummaryMemory` | ✅ | ✅ + LLM 摘要 + token 限制 |
| `ConversationSummaryBufferMemory` | ❌ | ✅ |
| `VectorStoreRetrieverMemory` | ❌ | ✅ |
| 持久化 | ❌ | Redis, SQL, Postgres, MongoDB... |
| 自动 token 截断 | ❌ | ✅ |
| 与 Runnable 集成 | ❌ | ✅ `RunnableWithMessageHistory` |

**教学价值**：三种 Memory 策略对比（Buffer / Window / Summary）讲清了"无限/有限/压缩"三种思路。

**官方多出的**：

- 混合策略（Summary + Buffer）
- 向量检索 Memory（长期记忆）
- 持久化后端
- 与 Runnable 自动集成

### 2.5 Layer 5: RAG

#### 详细对比表

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `Embeddings` | Fake (SHA256) | 30+ 种 |
| `VectorStore` | InMemory (numpy) | 50+ 种 |
| `TextSplitter` | 2 种 | 20+ 种 |
| `Loader` | TextLoader | 80+ 种 |
| `RetrievalQA` | ✅ | deprecated → LCEL |
| `as_retriever` | ✅ | ✅ |
| 重排序 | ❌ | Cross-Encoder, Cohere Rerank |
| 多查询 | ❌ | MultiQueryRetriever, RAGFusion |
| 自查询 | ❌ | SelfQueryRetriever |
| 时间加权 | ❌ | TimeWeightedVectorStoreRetriever |
| 文档压缩 | ❌ | LLMChainExtractor, EmbeddingsFilter |
| Parent-Document | ❌ | ParentDocumentRetriever |
| 异步 | 基础 | 完整 |

#### 教学版 RAG 组件清单

```python
# 嵌入
class FakeEmbeddings(Embeddings):  # SHA256 哈希
class OpenAIEmbeddings(Embeddings):  # 可选真实

# 向量库
class InMemoryVectorStore(VectorStore):  # numpy 线性扫描

# 切分器
class CharacterTextSplitter(TextSplitter):
class RecursiveCharacterTextSplitter(TextSplitter):

# 加载器
class TextLoader(BaseLoader):
class TextSplitterLoader(BaseLoader):

# RAG 链
class RetrievalQA(Runnable[str, str]):
```

#### 官方版 RAG 组件清单（部分）

```python
# 嵌入（30+ 种）
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_cohere import CohereEmbeddings
from langchain_mistralai import MistralAIEmbeddings

# 向量库（50+ 种）
from langchain_community.vectorstores import FAISS, Chroma, Pinecone, Weaviate
from langchain_postgres import PGVector

# 切分器（20+ 种）
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    PythonCodeTextSplitter,
    HTMLHeaderTextSplitter,
    TokenTextSplitter,
    SemanticChunker,  # 语义切分
)

# 加载器（80+ 种）
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, HTMLLoader,
    NotionDirectoryLoader, GitHubIssuesLoader,
    S3FileLoader, ConfluenceLoader,
)

# 高级检索器
from langchain.retrievers import (
    MultiQueryRetriever,       # 多查询
    SelfQueryRetriever,        # 自查询（结构化过滤）
    ContextualCompressionRetriever,  # 压缩
    TimeWeightedVectorStoreRetriever,  # 时间加权
    ParentDocumentRetriever,   # 父文档检索
)
from langchain_cohere import CohereRerank  # 重排序
```

**教学价值**：5 个类（Embeddings / VectorStore / TextSplitter / Loader / RetrievalQA）讲清 RAG 骨架。

**官方多出的**：

- 真实嵌入模型（OpenAI, HuggingFace, Cohere...）
- 真实向量库（FAISS, Chroma, Pinecone, Weaviate...）
- 高级检索策略（多查询、自查询、时间加权、Parent-Document）
- 重排序和压缩

### 2.6 Layer 6: Tools

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `BaseTool` | `str → str` | Pydantic schema |
| `Tool` (从函数) | ✅ | ✅ |
| `Calculator` | ✅ | ✅ (langchain-experimental) |
| `FakeSearch` | ✅ | ✅ (mock) |
| 内置工具集 | 2 个 | 50+ 个 (Shell, Python, SQL, Requests, Gmail...) |
| 异步工具 | 基础 | ✅ |
| 工具错误处理 | 基础 | 完整 (handle_tool_error) |
| 人工审批 | ❌ | ✅ |
| 流式工具 | ❌ | ✅ |

**教学价值**：`str → str` 的统一接口讲清"工具 = LLM 与外部世界的接口"。

**官方多出的**：

- 结构化参数（Pydantic schema）
- 丰富的内置工具（Shell, Python REPL, SQL, Requests...）
- 完整错误处理和人工审批

### 2.7 Layer 7: Agents

#### 详细对比表

| 特性 | 教学版 | 官方版 |
|------|--------|--------|
| `ReActAgent` | ✅ | deprecated → LangGraph |
| `AgentExecutor` | ✅ | deprecated → LangGraph |
| `AgentAction` | ✅ | ✅ |
| 输出解析 | 正则 | Pydantic, JSON, XML... |
| Agent 类型 | ReAct | ReAct, Structured, OpenAI Functions, Plan-and-Execute... |
| `create_openai_tools_agent` | ❌ | ✅ |
| `create_structured_chat_agent` | ❌ | ✅ |
| LangGraph | ❌ | ✅ (未来方向) |
| 多 Agent | ❌ | ✅ (LangGraph) |
| 流式 Thought | ❌ | ✅ |

#### 教学版 Agent 实现

```python
# 决策者
class ReActAgent:
    def build_prompt(self, question, scratchpad) -> str: ...
    def parse_output(self, text) -> AgentAction: ...  # 正则解析

# 执行者
class AgentExecutor(Runnable[str, str]):
    def invoke(self, input, config=None) -> str:
        for _ in range(self.max_iterations):
            prompt = self.agent.build_prompt(...)
            output = self.agent.llm.invoke(prompt)
            action = self.agent.parse_output(output)
            if action.final_answer: return action.final_answer
            # 执行工具，拼接 Observation，继续
```

#### 官方版 Agent 演进

```python
# v0.1: ReAct + AgentExecutor（已 deprecated）
from langchain.agents import AgentExecutor, create_react_agent
agent_executor = AgentExecutor(agent=create_react_agent(llm, tools))

# v0.2: OpenAI Tools Agent（已 deprecated）
from langchain.agents import create_openai_tools_agent

# v0.3: LangGraph（推荐，未来方向）
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(llm, tools)
result = agent.invoke({"messages": [("user", "问题")]})

# v0.4: 自定义 LangGraph（最灵活）
from langgraph.graph import StateGraph, END
graph = StateGraph(AgentState)
graph.add_node("agent", call_model)
graph.add_node("tools", call_tools)
graph.add_edge("agent", "tools")
graph.add_conditional_edges("tools", should_continue)
```

**教学价值**：ReAct 的 Thought-Action-Observation 循环 + Agent/Executor 分离 = Agent 的核心抽象。

**官方多出的**：

- 多种 Agent 类型
- LangGraph 图结构
- 多 Agent 协作
- 流式 Thought 输出

---

## 三、设计取舍总结

### 3.1 保留的（讲清本质）

- ✅ **Runnable 抽象 + LCEL 管道**：所有组件的统一接口
- ✅ **模板方法模式**（`BaseLLM.invoke` → `_generate`）：子类简化 + 扩展点
- ✅ **Agent/Executor 分离**：决策与执行解耦
- ✅ **三种 Memory 策略对比**：无限/有限/压缩
- ✅ **RAG 三步流程**：检索 + 组装 + 生成
- ✅ **ReAct 推理-行动循环**：Thought + Action + Observation
- ✅ **Document 数据类**：text + metadata 统一结构
- ✅ **as_retriever 模式**：类 → 函数的依赖倒置
- ✅ **递归切分思想**：多分隔符降级策略
- ✅ **FakeLLM/FakeEmbeddings**：零依赖可复现

### 3.2 裁剪的（生产特性）

- ❌ **batch / stream / transform**：批量、流式、转换
- ❌ **重试 / fallback / 超时**：容错机制
- ❌ **异步原生**：仅 `to_thread` 包装
- ❌ **持久化 / 分布式**：无存储后端
- ❌ **LangSmith 集成**：无监控
- ❌ **流式生成**：无 token by token 输出
- ❌ **结构化工具参数**：仅 `str → str`
- ❌ **Function Calling**：仅 ReAct
- ❌ **多模型集成**：仅 Fake + 基础 OpenAI
- ❌ **真实向量库**：仅 InMemory
- ❌ **重排序 / 压缩**：无高级 RAG 优化
- ❌ **LangGraph**：无图结构
- ❌ **回调系统**：无完整回调链

### 3.3 取舍原则

教学版的取舍遵循三个原则：

1. **讲清抽象，不讲实现细节**：保留接口和核心算法，裁剪工程优化
2. **零依赖可运行**：所有示例用 FakeLLM + FakeEmbeddings，无需 API Key
3. **架构对齐官方**：类层次和接口与官方一致，便于迁移

### 3.4 取舍的量化分析

| 类别 | 教学版代码量 | 官方版对应代码量 | 保留比例 |
|------|------------|----------------|---------|
| Runnable + LCEL | ~150 行 | ~2000 行 | 7.5% |
| Prompts | ~80 行 | ~800 行 | 10% |
| LLMs | ~120 行 | ~3000 行 | 4% |
| Chains | ~150 行 | ~2000 行 | 7.5% |
| Memory | ~100 行 | ~1500 行 | 6.7% |
| RAG | ~300 行 | ~10000 行 | 3% |
| Tools + Agents | ~250 行 | ~5000 行 | 5% |
| **总计** | **~1150 行** | **~24000 行** | **~4.8%** |

**洞察**：教学版用不到 5% 的代码量，覆盖了 100% 的核心抽象。这正是"讲清本质"的体现——核心抽象是精炼的，工程实现是膨胀的。

### 3.5 每个模块的取舍逻辑

#### Runnable 的取舍

- **保留**：`invoke` / `ainvoke` / `__or__` / `RunnableSequence`
- **裁剪**：`batch` / `stream` / `with_fallbacks` / `with_retry`
- **逻辑**：`invoke` + `|` 是 LCEL 的全部核心，其余是生产特性

#### LLMs 的取舍

- **保留**：`BaseLLM` 模板方法、`FakeLLM` 三种模式、基础 `ChatOpenAI`
- **裁剪**：多模型集成、流式、工具调用、视觉
- **逻辑**：模板方法讲清"如何扩展 LLM"，FakeLLM 讲清"如何测试"

#### Memory 的取舍

- **保留**：Buffer / Window / Summary 三种策略
- **裁剪**：混合策略、向量检索 Memory、持久化
- **逻辑**：三种策略对比讲清"无限/有限/压缩"取舍

#### RAG 的取舍

- **保留**：5 个核心类 + 三步流程
- **裁剪**：真实嵌入/向量库、重排序、多查询、压缩
- **逻辑**：5 个类讲清 RAG 骨架，真实集成是工程问题

#### Agents 的取舍

- **保留**：ReAct 循环 + Agent/Executor 分离
- **裁剪**：多 Agent 类型、LangGraph、结构化工具
- **逻辑**：ReAct 是最经典的 Agent 范式，分离是核心架构

---

## 四、学习路线建议

### 4.1 推荐学习路径

```mermaid
graph LR
    A[01 Runnable] --> B[02 Prompts]
    B --> C[02 LLMs]
    C --> D[03 LCEL]
    D --> E[03 LLMChain]
    E --> F[04 Memory]
    F --> G[05 RAG]
    G --> H[06 Agents]
    H --> I[99 对比]

    style A fill:#e1f5fe
    style I fill:#c8e6c9
    style G fill:#fff3e0
    style H fill:#fff3e0
```

### 4.2 详细学习步骤

#### 第一阶段：理解基石（1-2 小时）

1. **先理解 Runnable**：所有组件的统一接口
   - 读 `01_runnable.md`
   - 理解 `invoke` / `ainvoke` 的统一抽象
   - 理解 Generic 类型参数的意义

2. **再理解 LCEL**：`|` 管道是核心编排方式
   - 读 `03_lcel.md`
   - 理解 `RunnableSequence` 的展平优化
   - 理解"组合代替继承"的设计思想

#### 第二阶段：理解组件（2-3 小时）

3. **Prompt + LLM**：输入和输出
   - 读 `02_prompts.md` 和 `02_llms.md`
   - 理解 `PromptTemplate` 的模板替换
   - 理解 `BaseLLM` 的模板方法模式

4. **Chain**：组件编排
   - 读 `03_llm_chain.md`
   - 理解 `LLMChain` 是 LCEL 的语法糖
   - 理解 `SequentialChain` / `RouterChain` 的演进历史

#### 第三阶段：理解状态（1-2 小时）

5. **Memory**：对话状态管理
   - 读 `04_memory.md`
   - 对比三种策略：Buffer / Window / Summary
   - 理解"无限/有限/压缩"的取舍

#### 第四阶段：理解高级模式（3-4 小时）

6. **RAG**：检索增强生成
   - 读 `05_rag.md`
   - 理解"离线建库 + 在线查询"的两阶段
   - 理解向量检索 = 嵌入 + 相似度 + top-k

7. **Agent**：工具使用代理
   - 读 `06_agents.md`
   - 理解 ReAct 的 Thought-Action-Observation 循环
   - 理解 Agent/Executor 分离

#### 第五阶段：对比与迁移（1 小时）

8. **对比官方**：理解取舍
   - 读 `99_comparison.md`（本文）
   - 理解教学版保留什么、裁剪什么
   - 准备迁移到官方版

### 4.3 学习建议

| 阶段 | 重点 | 方法 | 预计时间 |
|------|------|------|---------|
| 初学 | 理解抽象 | 读文档 + 读源码 + 跑示例 | 2-3 小时 |
| 进阶 | 理解设计决策 | 思考"为什么这样设计" | 1-2 小时 |
| 实战 | 迁移到官方 | 用官方版重写示例 | 3-5 小时 |
| 深入 | 读官方源码 | 对照教学版理解细节 | 持续 |

### 4.4 不同背景的学习者

#### 背景：学生（无工程经验）

1. 先读 Python 基础（dataclass、type hint、property）
2. 读教学版文档，每章跑示例
3. 改教学版源码做小实验
4. 暂时不迁移官方版，先理解原理

#### 背景：工程师（有 Python 经验）

1. 快速通读教学版文档和源码
2. 重点看设计决策（为什么这样设计）
3. 迁移到官方版，搭建真实项目
4. 对照本文理解差异

#### 背景：研究者（关注算法）

1. 重点读 RAG 和 Agent 章节
2. 看源码中的算法实现（余弦相似度、递归切分、ReAct 解析）
3. 思考算法改进方向
4. 在教学版上做算法实验

#### 背景：面试准备

1. 通读所有章节
2. 重点记核心概念（Runnable、LCEL、RAG 三步、ReAct 循环）
3. 看每章的面试题
4. 用教学版源码作为"代码题"练习

### 4.5 学习误区

#### 误区一：只读文档不读源码

文档讲"是什么"，源码讲"怎么实现"。只读文档理解浅，读源码才能理解深。

#### 误区二：跳过教学版直接学官方版

官方版 50000 行代码，初学者容易迷失。先学教学版建立心智模型，再看官方版能快速定位核心。

#### 误区三：不动手改

只读不改，理解停留在表面。改一行代码看效果变化，是最深的理解方式。

#### 误区四：追求"会用"而非"理解"

"会用"看官方文档即可，"理解"需要看教学版。面试考的是"理解"而非"会用"。

---

## 五、从教学版到生产

### 5.1 迁移指南

#### 迁移步骤

1. **理解教学版**：通读 7 章文档 + 源码
2. **安装官方版**：`pip install langchain langchain-openai`
3. **替换 import**：`mini_langchain` → `langchain`
4. **替换 Fake**：`FakeLLM` → `ChatOpenAI`，`FakeEmbeddings` → `OpenAIEmbeddings`
5. **添加生产特性**：流式、重试、异步、监控
6. **迁移 deprecated API**：`RetrievalQA` → LCEL，`AgentExecutor` → LangGraph

#### 迁移难度

| 组件 | 迁移难度 | 说明 |
|------|---------|------|
| Runnable / LCEL | ⭐ | API 几乎一致 |
| Prompt / LLM | ⭐ | 替换 Fake 为真实模型 |
| Chain | ⭐⭐ | 旧类 deprecated，改用 LCEL |
| Memory | ⭐⭐ | 加持久化后端 |
| RAG | ⭐⭐⭐ | 替换 InMemory 为 FAISS/Chroma |
| Agent | ⭐⭐⭐ | ReAct deprecated，改用 LangGraph |

### 5.2 代码对比

#### 示例一：简单 Chain

```python
# 教学版
from mini_langchain.chains import LLMChain
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM

chain = LLMChain(
    prompt=PromptTemplate("回答: {question}"),
    llm=FakeLLM(response_func=lambda p: p),
)
result = chain.invoke({"question": "你好"})
```

```python
# 官方版（等价，API 几乎一致）
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

chain = LLMChain(
    prompt=PromptTemplate.from_template("回答: {question}"),
    llm=ChatOpenAI(),
)
result = chain.invoke({"question": "你好"})
```

```python
# 官方推荐（LCEL，未来方向）
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

chain = PromptTemplate.from_template("回答: {question}") | ChatOpenAI() | StrOutputParser()
result = chain.invoke({"question": "你好"})
```

#### 示例二：RAG

```python
# 教学版
from mini_langchain.embeddings import FakeEmbeddings
from mini_langchain.vectorstores import InMemoryVectorStore
from mini_langchain.retrieval import RetrievalQA

store = InMemoryVectorStore(FakeEmbeddings(dim=128))
store.add_texts(["文档1", "文档2"])
rag = RetrievalQA.from_llm_and_retriever(
    llm=FakeLLM(),
    retriever=store.as_retriever(k=3),
)
```

```python
# 官方版（LCEL，推荐）
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

store = FAISS.from_texts(["文档1", "文档2"], OpenAIEmbeddings())
retriever = store.as_retriever(k=3)

prompt = ChatPromptTemplate.from_template("基于: {context}\n回答: {question}")
chain = (
    {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)),
     "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI()
    | StrOutputParser()
)
```

#### 示例三：Agent

```python
# 教学版
from mini_langchain.agents import ReActAgent, AgentExecutor
from mini_langchain.tools import Calculator

agent = ReActAgent(llm=FakeLLM(responses=[...]), tools=[Calculator()])
executor = AgentExecutor(agent, max_iterations=5)
result = executor.invoke("2+3=?")
```

```python
# 官方版（LangGraph，未来方向）
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def calculator(expression: str) -> str:
    """数学计算器"""
    return str(eval(expression))

agent = create_react_agent(ChatOpenAI(), tools=[calculator])
result = agent.invoke({"messages": [("user", "2+3=?")]})
```

#### 示例四：带 Memory 的对话

```python
# 教学版
from mini_langchain.memory import ConversationBufferMemory
from mini_langchain.chains import LLMChain

memory = ConversationBufferMemory()
chain = LLMChain(prompt=prompt, llm=FakeLLM(), memory=memory)
result = chain.invoke({"question": "你好"})
```

```python
# 官方版（RunnableWithMessageHistory）
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

chain = prompt | ChatOpenAI()
chain_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: ChatMessageHistory(),
    input_messages_key="question",
    history_messages_key="history",
)
result = chain_with_history.invoke(
    {"question": "你好"},
    config={"configurable": {"session_id": "user1"}},
)
```

#### 示例五：流式输出

```python
# 教学版：不支持流式
result = chain.invoke("问题")  # 只能一次性返回

# 官方版：支持流式
for chunk in chain.stream("问题"):
    print(chunk, end="", flush=True)  # token by token 输出
```

这是教学版和官方版最明显的体验差异——流式输出对聊天界面至关重要。

---

## 六、API 对照表

### 6.1 Schema 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `Runnable` | `Runnable` | 完全一致 |
| `RunnableSequence` | `RunnableSequence` | 完全一致 |
| `RunnableLambda` | `RunnableLambda` | 完全一致 |
| `RunnablePassthrough` | `RunnablePassthrough` | 完全一致 |
| `RunnableConfig` | `RunnableConfig` | 官方更丰富 |

### 6.2 Prompts 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `PromptTemplate` | `PromptTemplate` | 官方支持 jinja2 |
| `ChatPromptTemplate` | `ChatPromptTemplate` | 官方有 MessagesPlaceholder |
| `HumanMessage` | `HumanMessage` | 完全一致 |
| `AIMessage` | `AIMessage` | 完全一致 |
| `SystemMessage` | `SystemMessage` | 完全一致 |

### 6.3 LLMs 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `BaseLLM` | `BaseLLM` | 模板方法一致 |
| `FakeLLM` | `FakeLLM` | 官方在 langchain-core |
| `ChatOpenAI` | `ChatOpenAI` | 官方在 langchain-openai |
| - | `ChatAnthropic` | 教学版无 |
| - | `ChatOllama` | 教学版无 |

### 6.4 Chains 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `LLMChain` | `LLMChain` (deprecated) | 都推荐 LCEL |
| `SequentialChain` | `SequentialChain` (deprecated) | 都推荐 LCEL |
| `RouterChain` | `RouterChain` (deprecated) | 都推荐 LCEL |

### 6.5 Memory 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `ConversationBufferMemory` | `ConversationBufferMemory` | 完全一致 |
| `ConversationBufferWindowMemory` | `ConversationBufferWindowMemory` | 完全一致 |
| `ConversationSummaryMemory` | `ConversationSummaryMemory` | 官方更完整 |
| - | `VectorStoreRetrieverMemory` | 教学版无 |

### 6.6 RAG 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `Embeddings` | `Embeddings` | 完全一致 |
| `FakeEmbeddings` | `FakeEmbeddings` | 官方在 langchain-core |
| `OpenAIEmbeddings` | `OpenAIEmbeddings` | 官方在 langchain-openai |
| `VectorStore` | `VectorStore` | 完全一致 |
| `InMemoryVectorStore` | `InMemoryVectorStore` | 官方在 langchain-core |
| - | `FAISS` | 教学版无 |
| - | `Chroma` | 教学版无 |
| `Document` | `Document` | 完全一致 |
| `TextSplitter` | `TextSplitter` | 完全一致 |
| `RecursiveCharacterTextSplitter` | `RecursiveCharacterTextSplitter` | 完全一致 |
| `TextLoader` | `TextLoader` | 官方在 langchain-community |
| `RetrievalQA` | `RetrievalQA` (deprecated) | 都推荐 LCEL |
| `format_documents` | `(lambda docs: "\n".join(d.page_content for d in docs))` | 教学版有便捷函数 |

### 6.7 Tools 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `BaseTool` | `BaseTool` | 官方用 Pydantic schema |
| `Tool` | `Tool` | 完全一致 |
| `Calculator` | - (langchain-experimental) | 教学版有 |
| `FakeSearch` | - (用 mock) | 教学版有 |

### 6.8 Agents 层

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `ReActAgent` | (deprecated) | 官方推荐 LangGraph |
| `AgentExecutor` | `AgentExecutor` (deprecated) | 官方推荐 LangGraph |
| `AgentAction` | `AgentAction` | 完全一致 |
| - | `create_openai_tools_agent` | 教学版无 |
| - | `create_react_agent` (LangGraph) | 教学版无 |

### 6.9 命名差异速查

迁移时最容易踩的命名坑：

| 教学版 | 官方版 | 说明 |
|--------|--------|------|
| `Document.text` | `Document.page_content` | 属性名不同 |
| `Document(text=...)` | `Document(page_content=...)` | 构造参数不同 |
| `format_documents(docs)` | `"\n\n".join(d.page_content for d in docs)` | 无同名函数 |
| `FakeLLM(responses=[...])` | `FakeLLM(successive_results=[...])` | 参数名不同 |
| `RetrievalQA.from_llm_and_retriever` | LCEL 组合 | API 范式不同 |
| `store.as_retriever(k=3)` | `store.as_retriever(search_kwargs={"k": 3})` | 参数传递不同 |

**迁移建议**：全局搜索替换上述命名差异，然后跑测试验证。

---

## 七、常见迁移问题

### 7.1 为什么我的 LCEL 链没有 `batch` / `stream`？

**问题**：教学版 Runnable 只实现了 `invoke` / `ainvoke`，没有 `batch` / `stream`。

**解决**：迁移到官方版后自动获得。LCEL 的设计目标是"实现 `invoke` 自动获得 `batch` / `stream`"，但教学版为简化未实现这个自动推导。

### 7.2 为什么 `RetrievalQA` 在官方版被 deprecated？

**问题**：教学版有 `RetrievalQA` 类，官方版标记为 deprecated。

**原因**：官方推荐用 LCEL 组合替代专门类：

```python
# 旧: RetrievalQA（已 deprecated）
rag = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# 新: LCEL（推荐）
rag = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm
```

LCEL 更灵活、可组合、自动支持流式/异步/批量。

### 7.3 为什么 `AgentExecutor` 在官方版被 deprecated？

**问题**：教学版有 `AgentExecutor`，官方版标记为 deprecated。

**原因**：官方推荐用 **LangGraph** 替代。LangGraph 用图结构更通用，支持多 Agent、并行、人工干预。

### 7.4 教学版的 `FakeLLM` 和官方版的一样吗？

**基本一致**，但官方版 `FakeLLM` 在 `langchain_core.language_models.fake_llm`，支持更多功能（流式、异步、工具调用模拟）。

### 7.5 教学版的 `InMemoryVectorStore` 和官方版的一样吗？

**基本一致**，官方版在 `langchain_core.vectorstores.in_memory`，但官方版额外支持：

- 异步方法（`aadd_texts`, `asimilarity_search`）
- 相似度搜索带分数（`similarity_search_with_score`）
- MMR 搜索（`max_marginal_relevance_search`）
- 持久化（`dump`, `load`）

### 7.6 如何处理 `str → str` 到 Pydantic schema 的迁移？

**问题**：教学版工具是 `str → str`，官方版用 Pydantic schema。

**迁移**：

```python
# 教学版
class Calculator(BaseTool):
    def _run(self, input: str) -> str:
        return str(eval(input))

# 官方版
from pydantic import BaseModel, Field

class CalculatorInput(BaseModel):
    expression: str = Field(description="数学表达式")

class Calculator(BaseTool):
    name: str = "calculator"
    description: str = "数学计算器"
    args_schema: type[BaseModel] = CalculatorInput

    def _run(self, expression: str) -> str:
        return str(eval(expression))
```

### 7.7 教学版没有 LangSmith 集成，怎么监控？

**教学版无内置监控**。迁移到官方版后：

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "ls__..."

# 之后所有调用自动上报到 LangSmith
```

### 7.8 教学版的 `format_documents` 在官方版叫什么？

教学版有便捷函数 `format_documents(docs)`，官方版没有同名函数，通常用 lambda：

```python
# 教学版
from mini_langchain.retrieval.rag import format_documents
context = format_documents(docs)

# 官方版
context = "\n\n".join(d.page_content for d in docs)
# 或
from langchain_core.documents import Document
def format_documents(docs):
    return "\n\n".join(d.page_content for d in docs)
```

注意官方版 `Document` 的文本属性是 `page_content`，教学版是 `text`。

### 7.9 教学版 `Document.text` vs 官方版 `Document.page_content`

这是迁移时最容易踩的坑：

```python
# 教学版
doc = Document(text="内容", metadata={...})
print(doc.text)  # "内容"

# 官方版
doc = Document(page_content="内容", metadata={...})
print(doc.page_content)  # "内容"
```

**迁移方法**：全局替换 `.text` → `.page_content`，构造时 `text=` → `page_content=`。

### 7.10 教学版的 Memory 怎么迁移到官方版？

教学版 Memory 是独立类，官方版推荐用 `RunnableWithMessageHistory` 包装：

```python
# 教学版
from mini_langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory()
memory.save("你好", "你好！")
history = memory.load()

# 官方版（推荐）
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

chain_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: ChatMessageHistory(),
    input_messages_key="question",
    history_messages_key="history",
)
```

### 7.11 如何处理 `FakeLLM` 的 `responses` 列表模式？

教学版 `FakeLLM` 支持 `responses=[...]` 按顺序返回，用于测试 Agent 多步推理。官方版 `FakeLLM` 也有类似功能：

```python
# 教学版
from mini_langchain.llms import FakeLLM
llm = FakeLLM(responses=["回复1", "回复2", "回复3"])

# 官方版
from langchain_core.language_models.fake_llm import FakeLLM
from langchain_core.outputs import Generation
llm = FakeLLM(successive_results=[Generation(text="回复1"), Generation(text="回复2")])
```

### 7.12 教学版没有 `StrOutputParser`，怎么处理？

官方版 LCEL 链通常以 `StrOutputParser` 结尾提取字符串：

```python
# 官方版
chain = prompt | ChatOpenAI() | StrOutputParser()
# StrOutputParser 把 AIMessage 的 content 提取为 str

# 教学版
# 教学版的 LLM 直接返回 str，无需 StrOutputParser
chain = prompt | FakeLLM()
# chain.invoke(...) 直接返回 str
```

迁移时：教学版链不加 `StrOutputParser`，官方版链需加。

---

## 八、延伸思考

### 8.1 教学版的价值

#### 价值一：暴露设计决策

官方 50000 行代码中，设计决策被实现细节淹没。教学版 1000 行代码中，每个设计决策都清晰可见：

- 为什么 `Runnable` 是 Generic？（类型安全 + 组合直觉）
- 为什么 `|` 返回 `RunnableSequence`？（展平优化）
- 为什么 `BaseLLM` 用模板方法？（回调集成 + 子类简化）
- 为什么 Agent/Executor 分离？（决策与执行解耦）
- 为什么 `as_retriever` 返回函数？（依赖倒置）
- 为什么 `RecursiveCharacterTextSplitter` 用递归？（语义边界优先）

#### 价值二：可通读

1000 行代码可以一次性通读，建立全局心智模型。50000 行代码只能局部阅读，容易迷失。

#### 价值三：可修改

学生可以修改教学版源码做实验：

- 改 `FakeEmbeddings` 的哈希算法看检索效果
- 改 `ReActAgent` 的提示词看 Agent 行为
- 加新工具、新 Memory 策略、新 Chain 类型

这种"动手改"是理解的最深层次。

#### 价值四：面试准备

教学版覆盖了 LangChain 的所有核心概念，足以应对面试：

- LCEL 是什么？为什么用 `|`？
- RAG 的三步流程？
- ReAct 的 Thought-Action-Observation？
- Agent/Executor 为什么分离？
- 三种 Memory 策略的取舍？

### 8.2 官方版的演进方向

#### 趋势一：LCEL 统一编排

所有专门 Chain 类 deprecated，LCEL 成为唯一编排方式。未来可能进一步统一到 LangGraph。

#### 趋势二：LangGraph 替代 Agent

`AgentExecutor` deprecated，LangGraph 成为 Agent 的未来。图结构比循环更通用。

#### 趋势三：结构化工具调用

`str → str` 工具逐渐被 Pydantic schema 工具替代。Function Calling 比 ReAct 更可靠。

#### 趋势四：流式优先

越来越多场景需要流式输出（聊天界面、实时展示）。官方版强化了 stream 支持。

#### 趋势五：可观测性

LangSmith 深度集成，监控、调试、评估一体化。

#### 趋势六：多模态

视觉、音频、视频输入支持。教学版仅文本。

### 8.3 教学版如何跟进？

教学版不需要跟进所有趋势，但应保持核心抽象稳定：

- ✅ 保留 Runnable + LCEL（核心抽象不变）
- ✅ 保留 RAG 三步流程（核心思想不变）
- ✅ 保留 ReAct 循环（教学价值高）
- ⚠️ 可考虑加 LangGraph 简化版（图结构教学）
- ❌ 不加流式/批量（生产特性，不增加教学价值）
- ❌ 不加多模态（偏离文本 LLM 主题）

### 8.4 面试题

**Q1: LangChain 的核心抽象是什么？**

A: `Runnable` 接口 + LCEL 管道。所有组件（Prompt、LLM、Chain、Memory、Retriever、Tool、Agent）都实现 `Runnable`，通过 `|` 组合。这是"统一接口 + 组合代替继承"的设计。

**Q2: 为什么官方 deprecated `RetrievalQA` 和 `AgentExecutor`？**

A: 两者都是"专门类"，功能固定不可组合。官方推荐用 LCEL（`retriever | prompt | llm`）和 LangGraph（图结构）替代，更灵活、更通用、自动支持流式/异步/批量。

**Q3: 教学版和官方版的核心差异在哪？**

A: 核心抽象完全一致（Runnable/LCEL/RAG/ReAct），差异在**生产特性**：流式、批量、重试、异步、持久化、监控、多模型集成、真实向量库。教学版讲清"是什么和为什么"，官方版解决"怎么用得好"。

**Q4: 从教学版迁移到官方版难吗？**

A: 不难。API 几乎一致，主要工作是：(1) 替换 Fake 为真实模型、(2) 替换 InMemory 为真实向量库、(3) deprecated API 改用 LCEL/LangGraph。核心概念无需重新学习。

**Q5: 为什么要学教学版，不直接学官方版？**

A: 官方版 50000 行代码，初学者容易迷失在细节中。教学版 1000 行代码讲清核心抽象，建立心智模型后再看官方版，能快速定位"哪些是核心、哪些是工程优化"。先学教学版再学官方版，比直接学官方版更快。

**Q6: LangChain 的 LCEL 相比传统 Chain 类有什么优势？**

A: 三大优势：(1) **组合性**——任意 Runnable 都可用 `|` 拼接，无需专门类；(2) **自动获得能力**——实现 `invoke` 自动支持 `batch`/`stream`/`ainvoke`；(3) **类型安全**——Generic 类型参数让组合时的类型流动可见。

**Q7: RAG 为什么比微调更适合知识更新？**

A: RAG 把知识外置到向量库，更新只需重建索引（分钟级）；微调把知识融进权重，更新需重新训练（小时/天级）。且 RAG 可解释（可展示来源）、低幻觉（有据可查）、易审计。

**Q8: ReAct 和 Function Calling 该用哪个？**

A: 生产用 Function Calling（更可靠），教学/开源模型用 ReAct（更通用）。ReAct 的 Thought 提供可解释性，Function Calling 更结构化但黑盒。

### 8.5 练习题

1. **对比教学版和官方版的 `Runnable` 源码**：列出官方版多出的方法。

2. **用官方版重写教学版的某个示例**：体会 API 差异。

3. **找出教学版中 3 个"对齐官方"的设计**：如 `as_retriever`、`from_llm_and_retriever`。

4. **找出教学版中 3 个"简化官方"的设计**：如 `str → str` 工具、线性扫描向量库。

5. **思考题**：如果让你设计教学版，会加什么、减什么？为什么？

6. **迁移练习**：把教学版的某个完整示例（如 RAG 问答）迁移到官方版，记录所有改动点。

7. **性能对比**：用相同任务，对比教学版 InMemoryVectorStore 和官方版 FAISS 的检索速度。

8. **API 对照练习**：不看本文的 API 对照表，凭记忆列出教学版和官方版的对应关系。

### 8.6 深度思考：教学版的边界在哪？

教学版应该**讲到什么程度**停止？这是一个设计权衡：

#### 应该讲的（核心抽象）

- ✅ Runnable 统一接口
- ✅ LCEL 管道组合
- ✅ 模板方法模式
- ✅ RAG 三步流程
- ✅ ReAct 循环
- ✅ Agent/Executor 分离

#### 可以讲的（重要但非核心）

- ⚠️ 三种 Memory 策略对比
- ⚠️ 递归切分策略
- ⚠️ as_retriever 依赖倒置
- ⚠️ FakeLLM 三种模式

#### 不应该讲的（生产特性）

- ❌ batch / stream 实现
- ❌ 重试 / fallback 机制
- ❌ 异步原生实现
- ❌ 持久化后端
- ❌ LangSmith 集成
- ❌ 多模型集成

#### 边界情况（可讲可不讲）

- 🤔 LangGraph 简化版（图结构教学）
- 🤔 Function Calling（结构化工具调用）
- 🤔 流式输出的概念（不实现，但讲思想）

**原则**：教学版的目标是"理解 LangChain 的设计哲学"，而非"会用 LangChain"。会用看官方文档即可，理解需要看教学版。

### 8.7 教学版与官方版的协同

理想的学习路径是**两者协同**：

```mermaid
graph LR
    A[读教学版文档] --> B[读教学版源码]
    B --> C[跑教学版示例]
    C --> D[改教学版源码做实验]
    D --> E[读官方版文档]
    E --> F[用官方版重写示例]
    F --> G[生产部署官方版]
    G --> H[遇到问题回查教学版原理]

    style A fill:#e1f5fe
    style D fill:#fff3e0
    style G fill:#c8e6c9
    style H fill:#fce4ec
```

**关键环节**：

1. **改教学版源码**：这是最关键的一步。只有动手改过，才真正理解。
2. **用官方版重写**：体会 API 差异，理解生产特性。
3. **回查原理**：生产中遇到问题，回教学版找原理，比翻官方文档更快。

---

## 九、总结

本文逐模块对比了 Mini-LangChain 和官方 LangChain，揭示了教学版的设计取舍。

### 9.1 核心结论

1. **核心抽象完全一致**：Runnable/LCEL/RAG/ReAct/Agent-Executor 分离
2. **差异在生产特性**：流式/批量/重试/异步/持久化/监控
3. **教学版讲清"是什么和为什么"**，官方版解决"怎么用得好"
4. **迁移成本低**：API 几乎一致，主要替换 Fake 和 deprecated API

### 9.2 何时用哪个

| 场景 | 推荐 |
|------|------|
| 学习原理 | 教学版 |
| 课堂演示 | 教学版 |
| 快速原型 | 官方版 |
| 生产部署 | 官方版 |
| 面试准备 | 教学版（概念）+ 官方版（API） |
| 二次开发 | 先教学版理原理，再官方版做生产 |

### 9.3 学习建议

1. **先通读教学版**：7 章文档 + 1000 行源码，建立心智模型
2. **再对照官方版**：用本文的 API 对照表迁移
3. **最后实战**：用官方版搭建真实项目，遇到问题回查教学版原理

### 9.4 完整学习闭环

```mermaid
graph TB
    A[第一步: 读教学版文档] --> B[第二步: 读教学版源码]
    B --> C[第三步: 跑教学版示例]
    C --> D[第四步: 改教学版源码]
    D --> E[第五步: 读本文对比]
    E --> F[第六步: 用官方版重写]
    F --> G[第七步: 生产部署]
    G --> H[第八步: 遇问题回查原理]

    style A fill:#e1f5fe
    style D fill:#fff3e0
    style G fill:#c8e6c9
    style H fill:#fce4ec
```

### 9.5 检查清单

学完教学版后，你应该能回答以下问题：

- [ ] Runnable 是什么？为什么用 Generic？
- [ ] LCEL 的 `|` 运算符如何工作？为什么返回 RunnableSequence？
- [ ] BaseLLM 为什么用模板方法模式？
- [ ] 三种 Memory 策略各自的取舍？
- [ ] RAG 的三步流程是什么？为什么能减少幻觉？
- [ ] 向量检索的本质是什么？（嵌入 + 相似度 + top-k）
- [ ] ReAct 的 Thought-Action-Observation 循环？
- [ ] Agent/Executor 为什么分离？
- [ ] as_retriever 为什么返回函数而非类？
- [ ] 官方版 deprecated 了哪些 API？为什么？
- [ ] 教学版和官方版的核心差异在哪？

如果都能回答，说明你已经理解了 LangChain 的设计哲学。

**Mini-LangChain 的终极价值**：在 1000 行代码中，讲清 LangChain 50000 行代码的骨架。理解了这 1000 行，就理解了 LangChain 的设计哲学。

---

/// note | 相关文档
- [01 Runnable](01_runnable.md) — 统一接口
- [02 Prompts](02_prompts.md) / [02 LLMs](02_llms.md) — 输入输出
- [03 LCEL](03_lcel.md) / [03 LLMChain](03_llm_chain.md) — 组件编排
- [04 Memory](04_memory.md) — 状态管理
- [05 RAG](05_rag.md) — 检索增强生成
- [06 Agents](06_agents.md) — 工具与代理
///

/// tip | 官方资源
- 官方文档：https://python.langchain.com
- LangGraph：https://langchain-ai.github.io/langgraph
- LangSmith：https://docs.smith.langchain.com
- 官方源码：https://github.com/langchain-ai/langchain
- LangChain 模板：https://github.com/langchain-ai/langchain/tree/master/templates
- LangSmith Hub：https://smith.langchain.com/hub
///

/// warning | 版本说明
本文基于 LangChain v0.3+ 撰写。官方 LangChain 迭代快速，deprecated API 可能进一步变化。建议以官方最新文档为准。
///
