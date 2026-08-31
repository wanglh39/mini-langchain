# Mini-LangChain 教学文档

> 从零复现 LangChain 核心功能，深入理解其设计哲学与底层原理。

---

## 一、这是什么？

本项目的目标**不是**造一个能替代官方 LangChain 的生产级框架，而是：

1. **复现骨架** — 逐一实现 LangChain 的核心模块（Runnable、Prompt、LLM、Chain、Memory、RAG、Agent），保留其架构设计与接口语义
2. **逐行讲透** — 每个模块从设计动机、架构设计、源码解析、应用场景、优势局限五个维度展开
3. **对比官方** — 每章末尾附"简化版 vs 官方版"的对比分析，理解裁剪了什么、为什么

/// tip | 适合谁读
- 想理解 LangChain 设计哲学的开发者
- 准备面试 LLM 应用岗位的工程师
- 框架设计爱好者
- 不满足于"调 API"想深入原理的学习者
///

---

## 二、核心特性列表

- :material-check-circle: **架构忠实** — 类名、接口签名、LCEL 语义对齐官方，学完能无缝读官方源码
- :material-check-circle: **功能精简** — 裁剪重试、缓存、流式、批量等生产特性，每行代码都能讲清"为什么"
- :material-check-circle: **零门槛** — FakeLLM 让所有示例开箱即跑，无需 API Key
- :material-check-circle: **全中文** — 文档、注释、讲解全中文，降低阅读门槛
- :material-check-circle: **对比分析** — 每章末尾对比官方实现，理解取舍之道
- :material-check-circle: **七层架构** — 从地基 Runnable 到顶层 Agent，层次清晰
- :material-check-circle: **LCEL 完整** — `|` 运算符、RunnableSequence、RunnableParallel、RunnableLambda 全部实现
- :material-check-circle: **类型安全** — 用 `Generic[Input, Output]` 泛型标注，支持 mypy 类型检查
- :material-check-circle: **异步支持** — `ainvoke` 默认包装 `invoke`，子类可重写为原生异步
- :material-check-circle: **回调系统** — `CallbackManager` 提供执行可观测性
- :material-check-circle: **完整测试** — pytest 测试覆盖核心模块
- :material-check-circle: **代码质量** — ruff + mypy 严格检查
- :material-check-circle: **MkDocs 文档** — Material 主题，mermaid 图，深色模式

---

## 三、30 秒快速开始

### 3.1 安装

/// tip | 零依赖运行
所有示例默认使用 `FakeLLM`（模拟模型），**无需任何 API Key** 即可跑通。
///

```bash
# 安装 (使用 uv, 速度极快)
uv sync

# 运行第一个示例
uv run python examples/01_quickstart.py
```

### 3.2 第一个示例

```python
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

# 创建组件
prompt = PromptTemplate("用中文回答: {question}")
llm = FakeLLM(response_func=lambda p: f"答案是: {p.split(': ')[-1]}")
parser = StrOutputParser()

# 用 LCEL 组合（核心！）
chain = prompt | llm | parser

# 执行
result = chain.invoke({"question": "1+1等于几?"})
print(result)
```

### 3.3 切换为真实 OpenAI 模型

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY
uv run python examples/01_quickstart.py --real
```

### 3.4 运行其他示例

```bash
# RAG 示例
uv run python examples/02_rag.py

# Agent 示例
uv run python examples/03_agents.py
```

### 3.5 本地预览文档

```bash
uv run mkdocs serve
# 访问 http://127.0.0.1:8000
```

---

## 四、七层架构概览图

```mermaid
graph TB
    subgraph "Layer 7 · 代理"
        A[Agent: ReAct / Plan-Exec]
    end
    subgraph "Layer 6 · 工具"
        T[Tool: Calculator / Search / REPL]
    end
    subgraph "Layer 5 · 检索"
        R[RAG: Embeddings + VectorStore]
    end
    subgraph "Layer 4 · 记忆"
        M[Memory: Buffer / Window / Summary]
    end
    subgraph "Layer 3 · 编排"
        C[Chains: LCEL / LLMChain]
    end
    subgraph "Layer 2 · 模型 I/O"
        P[Prompt Template]
        L[LLM Wrapper]
    end
    subgraph "Layer 1 · 地基"
        RN[Runnable + LCEL]
        CB[Callbacks]
    end

    A --> T
    A --> C
    T --> RN
    R --> C
    M --> C
    C --> P
    C --> L
    P --> RN
    L --> RN
    R --> L
    M --> L
    CB --> RN

    style RN fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    style C fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style A fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
```

### 4.1 各层职责

| 层 | 名称 | 核心组件 | 职责 |
|:--:|------|---------|------|
| L1 | 地基 | Runnable, Callbacks, OutputParser | 统一接口和基础设施 |
| L2 | 模型 I/O | PromptTemplate, BaseLLM, FakeLLM | 提示词和模型封装 |
| L3 | 编排 | RunnableSequence, LLMChain | 组件组合 |
| L4 | 记忆 | BufferMemory, WindowMemory | 对话上下文 |
| L5 | 检索 | Embeddings, VectorStore, RAG | 知识接入 |
| L6 | 工具 | BaseTool, Calculator | 能力扩展 |
| L7 | 代理 | ReActAgent, AgentExecutor | 自主决策 |

### 4.2 数据流图

```mermaid
graph LR
    U["用户输入"] --> L2["L2: Prompt + LLM"]
    L2 --> L3["L3: Chains 编排"]
    L3 --> L4["L4: Memory 记忆"]
    L3 --> L5["L5: RAG 检索"]
    L3 --> L6["L6: Tools 工具"]
    L4 --> L7["L7: Agent 决策"]
    L5 --> L7
    L6 --> L7
    L7 --> O["最终输出"]

    style U fill:#e8f5e9
    style O fill:#e1f5fe
```

---

## 五、代码示例展示

### 5.1 示例一：Prompt + LLM

最基础的组合——提示词模板 + LLM：

```python
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

# 1. 创建提示词模板
prompt = PromptTemplate("讲一个关于{topic}的{style}")

# 2. 创建 LLM（用 FakeLLM 模拟）
llm = FakeLLM(response_func=lambda p: f"这是一个笑话: {p}")

# 3. 创建输出解析器
parser = StrOutputParser()

# 4. 用 LCEL 组合
chain = prompt | llm | parser

# 5. 执行
result = chain.invoke({"topic": "猫", "style": "笑话"})
print(result)
# "这是一个笑话: 讲一个关于猫的笑话"
```

**执行流程**：

```mermaid
graph LR
    A["{'topic': '猫', 'style': '笑话'}"] -->|PromptTemplate| B["'讲一个关于猫的笑话'"]
    B -->|FakeLLM| C["'这是一个笑话: ...'"]
    C -->|StrOutputParser| D["'这是一个笑话: ...'"]

    style A fill:#e8f5e9
    style D fill:#e1f5fe
```

### 5.2 示例二：LCEL 管道

展示 LCEL 的各种组合方式：

```python
from mini_langchain.schema import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    StrOutputParser,
)

# 1. 基本管道
chain1 = RunnableLambda(str.strip) | RunnableLambda(str.upper)
print(chain1.invoke("  hello  "))  # "HELLO"

# 2. 自动包装普通函数
chain2 = RunnableLambda(lambda x: f"  {x}  ") | str.strip | str.upper
print(chain2.invoke("hello"))  # "HELLO"

# 3. 并行分支
parallel = RunnableParallel(
    original=RunnablePassthrough(),
    length=RunnableLambda(len),
    upper=RunnableLambda(str.upper),
)
print(parallel.invoke("hello"))
# {"original": "hello", "length": 5, "upper": "HELLO"}

# 4. pipe 方法（等价于 |）
chain3 = RunnableLambda(str.strip).pipe(str.upper)
print(chain3.invoke("  hello  "))  # "HELLO"
```

### 5.3 示例三：Memory

让无状态模型"记住"对话：

```python
from mini_langchain.memory import ConversationBufferMemory
from mini_langchain import PromptTemplate, FakeLLM

# 创建记忆
memory = ConversationBufferMemory()

# 创建带记忆的链
prompt = PromptTemplate("历史: {history}\n用户: {input}")
llm = FakeLLM(response_func=lambda p: f"回复: {p.split('用户: ')[-1]}")

# 模拟对话
def chat(user_input: str) -> str:
    # 加载历史
    history = memory.load_memory_variables({})["history"]
    # 调用 LLM
    response = llm.invoke(prompt.invoke({"history": history, "input": user_input}))
    # 保存上下文
    memory.save_context(user_input, response)
    return response

print(chat("我叫小明"))      # "回复: 我叫小明"
print(chat("我叫什么？"))    # "回复: 我叫什么？"（带历史）
```

### 5.4 示例四：RAG

让模型接入私有知识：

```python
from mini_langchain.schema import RunnableParallel, RunnablePassthrough, StrOutputParser
from mini_langchain import PromptTemplate, FakeLLM

# 模拟知识库
knowledge_base = {
    "猫": "猫是哺乳动物，喜欢睡觉和抓老鼠。",
    "狗": "狗是哺乳动物，是人类的好朋友。",
}

# 模拟 retriever
def retrieve(query: str) -> str:
    for key, doc in knowledge_base.items():
        if key in query:
            return doc
    return "未找到相关信息。"

# RAG 链
prompt = PromptTemplate("根据以下上下文回答:\n上下文: {context}\n问题: {question}")
llm = FakeLLM(response_func=lambda p: f"根据知识回答: {p}")

rag_chain = (
    RunnableParallel(
        context=RunnableLambda(retrieve),
        question=RunnablePassthrough(),
    )
    | prompt
    | llm
    | StrOutputParser()
)

print(rag_chain.invoke("猫是什么？"))
# "根据知识回答: ...上下文: 猫是哺乳动物..."
```

**RAG 流程**：

```mermaid
graph LR
    Q["'猫是什么？'"] --> RP["RunnableParallel"]
    RP --> R["retrieve → '猫是哺乳动物...'"]
    RP --> PT["passthrough → '猫是什么？'"]
    R --> P["PromptTemplate"]
    PT --> P
    P --> L["FakeLLM"]
    L --> O["StrOutputParser"]
    O --> A["答案"]

    style Q fill:#e8f5e9
    style A fill:#e1f5fe
```

### 5.5 示例五：Agent

让模型自主调用工具：

```python
from mini_langchain.tools import Calculator
from mini_langchain.agents import ReActAgent, AgentExecutor
from mini_langchain import FakeLLM

# 创建工具
calculator = Calculator()

# 创建 Agent
llm = FakeLLM(response_func=lambda p: f"Thought: 我需要计算\nAction: calculator\nAction Input: 1+1")
agent = ReActAgent(llm=llm, tools=[calculator])

# 创建执行器
executor = AgentExecutor(agent=agent)

# 执行
result = executor.invoke("1+1等于几？")
print(result)
```

**Agent ReAct 循环**：

```mermaid
graph TB
    Q["用户问题"] --> P["Prompt (含工具描述)"]
    P --> L["LLM 生成 Thought + Action"]
    L --> D{"是最终答案?"}
    D -->|否| T["执行 Tool"]
    T --> O["观察结果"]
    O --> P
    D -->|是| A["返回答案"]

    style Q fill:#e8f5e9
    style A fill:#e1f5fe
```

---

## 六、学习路线图

### 6.1 推荐阅读顺序

```mermaid
graph LR
    A[架构总览] --> B[Runnable + LCEL]
    B --> C[回调系统]
    C --> D[输出解析器]
    D --> E[提示词模板]
    E --> F[LLM 封装]
    F --> G[LCEL 详解]
    G --> H[LLMChain]
    H --> I[记忆]
    I --> J[检索与 RAG]
    J --> K[工具与代理]
    K --> L[对比官方]

    style A fill:#e1f5fe
    style B fill:#e1f5fe
    style L fill:#f3e5f5
```

### 6.2 学习路径表

| 顺序 | 章节 | 核心问题 | 预计时长 |
|:----:|------|---------|:--------:|
| 1 | [架构总览](00_overview.md) | LangChain 的设计哲学是什么？ | 15 min |
| 2 | [Runnable 与 LCEL](01_runnable.md) | 为什么 `a \| b` 能跑通？ | 30 min |
| 3 | [提示词模板](02_prompts.md) | 模板如何变成 Runnable？ | 20 min |
| 4 | [LLM 封装](02_llms.md) | 如何抽象不同的模型？ | 25 min |
| 5 | [LCEL 详解](03_lcel.md) | 声明式编排的底层魔法 | 35 min |
| 6 | [记忆](04_memory.md) | 让无状态模型"记住"对话 | 30 min |
| 7 | [检索与 RAG](05_rag.md) | 让模型接入私有知识 | 40 min |
| 8 | [工具与代理](06_agents.md) | 让模型自主调用工具 | 45 min |
| 9 | [对比官方实现](99_comparison.md) | 简化版裁剪了什么？ | 20 min |

### 6.3 不同读者的推荐路径

```mermaid
graph TB
    subgraph 初学者
        A1["按顺序阅读 1-9"] --> A2["每章运行示例"]
    end
    subgraph 有经验者
        B1["跳过 1-2"] --> B2["重点读 3-9"]
        B2 --> B3["关注对比部分"]
    end
    subgraph 面试准备
        C1["重点读 2,5,8"] --> C2["看延伸思考题"]
    end
    subgraph 框架设计
        D1["重点读 2,5,9"] --> D2["理解设计决策"]
    end

    style A1 fill:#e8f5e9
    style B1 fill:#fff3e0
    style C1 fill:#f3e5f5
    style D1 fill:#e1f5fe
```

### 6.4 学习阶段

```mermaid
graph TB
    subgraph 基础阶段
        A1["架构总览"] --> A2["Runnable + LCEL"]
    end
    subgraph 核心阶段
        A2 --> B1["Prompt + LLM"]
        B1 --> B2["LCEL 详解"]
    end
    subgraph 进阶阶段
        B2 --> C1["记忆"]
        C1 --> C2["RAG"]
        C2 --> C3["Agent"]
    end
    subgraph 总结阶段
        C3 --> D1["对比官方"]
    end

    style A1 fill:#e1f5fe
    style D1 fill:#f3e5f5
```

---

## 七、与官方 LangChain 对比

### 7.1 定位差异

| 维度 | 官方 LangChain | Mini-LangChain |
|------|----------------|----------------|
| 目标用户 | 生产环境开发者 | 学习者、研究者 |
| 代码量 | ~10万行 | ~3000行 |
| 依赖数 | 50+ | 2（pydantic、numpy） |
| API Key | 必须 | 不需要（FakeLLM） |
| 文档 | 英文为主 | 全中文 |
| 重点 | 功能完整 | 原理讲透 |

### 7.2 功能对比

| 特性 | 官方 | 教学版 | 说明 |
|------|:----:|:------:|------|
| `invoke` / `ainvoke` | ✅ | ✅ | 核心执行接口 |
| `\|` 运算符 (LCEL) | ✅ | ✅ | 管道组合 |
| `RunnableSequence` | ✅ | ✅ | 顺序组合 |
| `RunnableParallel` | ✅ | ✅ | 并行组合 |
| `RunnableLambda` | ✅ | ✅ | 函数适配 |
| `batch` / `abatch` | ✅ | ❌ | 批量执行 |
| `stream` / `astream` | ✅ | ❌ | 流式输出 |
| `with_retry` | ✅ | ❌ | 重试机制 |
| `with_fallbacks` | ✅ | ❌ | 降级策略 |
| Serializable | ✅ | ❌ | 序列化 |
| 70+ LLM 集成 | ✅ | ❌ | 仅 FakeLLM + ChatOpenAI |
| 50+ VectorStore | ✅ | ❌ | 仅 InMemory |
| 多种 Agent | ✅ | ❌ | 仅 ReAct |

### 7.3 代码量对比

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

### 7.4 什么时候用哪个

```mermaid
graph TB
    Q["你的需求?"] --> Q1{"学习理解?"}
    Q1 -->|是| ML["用 Mini-LangChain"]
    Q1 -->|否| Q2{"生产环境?"}
    Q2 -->|是| OF["用官方 LangChain"]
    Q2 -->|否| Q3{"快速原型?"}
    Q3 -->|是| OF
    Q3 -->|否| ML

    style ML fill:#e8f5e9
    style OF fill:#fff3e0
```

---

## 八、项目结构概览

### 8.1 目录树

```
mini-langchain/
├── src/mini_langchain/          # 源码包
│   ├── schema/                  # Layer 1: Runnable + LCEL + Callbacks
│   ├── prompts/                 # Layer 2: 提示词模板
│   ├── llms/                    # Layer 2: LLM 封装
│   ├── chains/                  # Layer 3: 链式编排
│   ├── memory/                  # Layer 4: 对话记忆
│   ├── embeddings/              # Layer 5: 嵌入模型
│   ├── vectorstores/            # Layer 5: 向量存储
│   ├── retrieval/               # Layer 5: 检索与 RAG
│   ├── tools/                   # Layer 6: 工具
│   └── agents/                  # Layer 7: 代理
├── examples/                    # 可运行示例
├── tests/                       # 测试 (镜像 src 结构)
├── docs/                        # MkDocs 教学文档
├── pyproject.toml               # 项目配置
├── mkdocs.yml                   # 文档配置
└── README.md
```

### 8.2 七层架构对应

```mermaid
graph TB
    subgraph "src/mini_langchain/"
        L1["schema/<br/>Runnable + LCEL"]
        L2a["prompts/<br/>PromptTemplate"]
        L2b["llms/<br/>FakeLLM + ChatOpenAI"]
        L3["chains/<br/>LLMChain"]
        L4["memory/<br/>Buffer/Window/Summary"]
        L5a["embeddings/"]
        L5b["vectorstores/"]
        L5c["retrieval/"]
        L6["tools/"]
        L7["agents/"]
    end

    L1 --> L2a
    L1 --> L2b
    L2a --> L3
    L2b --> L3
    L3 --> L4
    L3 --> L5c
    L5a --> L5b
    L5b --> L5c
    L1 --> L6
    L3 --> L7
    L6 --> L7

    style L1 fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    style L7 fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
```

### 8.3 核心文件说明

| 文件 | 行数 | 说明 |
|------|:----:|------|
| `schema/runnable.py` | 149 | Runnable 基类，LCEL 核心 |
| `schema/runnable_sequence.py` | 92 | 顺序组合 |
| `schema/runnable_parallel.py` | 104 | 并行组合 |
| `schema/runnable_lambda.py` | 105 | 函数适配器 |
| `prompts/base.py` | 130 | 提示词模板 |
| `llms/base.py` | 94 | LLM 抽象基类 |
| `llms/fake.py` | 82 | 教学用假模型 |
| `chains/llm_chain.py` | 98 | LLMChain 语法糖 |

---

## 九、贡献指南

### 9.1 如何贡献

1. **Fork** 仓库
2. **创建特性分支**：`git checkout -b feature/your-feature`
3. **提交更改**：确保通过所有检查
4. **提交 PR**：描述清楚改动内容

### 9.2 开发命令

```bash
# 安装依赖
uv sync

# 运行测试
uv run pytest

# 代码检查
uv run ruff check .

# 代码格式化
uv run ruff format .

# 类型检查
uv run mypy src/

# 本地预览文档
uv run mkdocs serve

# 构建静态站点
uv run mkdocs build
```

### 9.3 代码规范

- **行宽**：100 字符
- **Python 版本**：3.10+
- **类型标注**：所有公共方法必须标注
- **文档字符串**：Google 风格
- **测试**：新功能必须附带测试
- **文档**：新功能必须附带文档

### 9.4 PR 检查清单

- [ ] 通过 `uv run pytest`
- [ ] 通过 `uv run ruff check .`
- [ ] 通过 `uv run mypy src/`
- [ ] 添加了测试用例
- [ ] 更新了文档
- [ ] 描述清楚改动内容

### 9.5 文档贡献

文档位于 `docs/` 目录，使用 MkDocs Material 格式：

- **mermaid 图**：用 ` ```mermaid ` 代码块
- **admonition**：`/// note | 标题` ... `///`
- **tabbed**：`=== "Tab 1"` ... `=== "Tab 2"`
- **details**：`??? "点击展开"` 或 `???+ "默认展开"`

---

## 十、License 和致谢

### 10.1 License

MIT License — 详见 [LICENSE](https://github.com/your-username/langchain-from-scratch/blob/main/LICENSE)

### 10.2 致谢

- [LangChain](https://github.com/langchain-ai/langchain) — 原始框架，本项目的教学复现对象
- [MkDocs Material](https://squidfunk.github.io/mkdocs-material/) — 文档主题
- [uv](https://github.com/astral-sh/uv) — 极快的 Python 包管理器
- [pydantic](https://github.com/pydantic/pydantic) — 数据验证库
- [ruff](https://github.com/astral-sh/ruff) — 代码检查工具

### 10.3 引用

如果本项目对你的学习有帮助，欢迎引用：

```bibtex
@misc{mini-langchain,
  title={Mini-LangChain: 从零复现 LangChain 核心功能的教学项目},
  author={langchain-from-scratch},
  year={2024},
  url={https://github.com/your-username/langchain-from-scratch}
}
```

---

## 十一、项目特点详解

### 11.1 架构忠实

类名、接口签名、LCEL 语义对齐官方：

| 教学版 | 官方版 | 一致性 |
|--------|--------|:------:|
| `Runnable` | `Runnable` | ✅ |
| `RunnableSequence` | `RunnableSequence` | ✅ |
| `RunnableParallel` | `RunnableParallel` | ✅ |
| `RunnableLambda` | `RunnableLambda` | ✅ |
| `RunnablePassthrough` | `RunnablePassthrough` | ✅ |
| `PromptTemplate` | `PromptTemplate` | ✅ |
| `BaseLLM` | `BaseLLM` | ✅ |
| `FakeLLM` | `FakeLLM` | ✅ |
| `LLMChain` | `LLMChain` | ✅ |
| `invoke` / `ainvoke` | `invoke` / `ainvoke` | ✅ |
| `\|` 运算符 | `\|` 运算符 | ✅ |

### 11.2 功能精简

裁剪了什么，为什么：

| 裁剪的特性 | 原因 |
|-----------|------|
| `batch` / `abatch` | 增加复杂度，不增加设计洞察 |
| `stream` / `astream` | 需要生成器协程，偏离核心 |
| `transform` | 最复杂的接口，教学非必需 |
| `with_retry` | 生产特性，非教学重点 |
| `with_fallbacks` | 生产特性 |
| Serializable | 序列化非核心 |
| 70+ LLM 集成 | 保留抽象即可 |
| 50+ VectorStore | 讲清检索本质即可 |

### 11.3 零门槛

FakeLLM 的三种模式覆盖教学中 90% 的需求：

```python
# 1. echo 模式（默认）
llm = FakeLLM()
llm.invoke("你好")  # "FakeLLM 收到: 你好"

# 2. list 模式（模拟多轮对话）
llm = FakeLLM(responses=["回复1", "回复2"])
llm.invoke("x")  # "回复1"
llm.invoke("x")  # "回复2"

# 3. func 模式（自定义逻辑）
llm = FakeLLM(response_func=lambda p: p.upper())
llm.invoke("hello")  # "HELLO"
```

### 11.4 全中文

文档、注释、讲解全中文，降低阅读门槛：

- 文档：全中文
- 代码注释：全中文
- 错误消息：全中文
- docstring：全中文

### 11.5 对比分析

每章末尾对比官方实现，理解取舍之道：

```mermaid
graph LR
    A["学习教学版"] --> B["理解核心设计"]
    B --> C["对比官方版"]
    C --> D["理解取舍原因"]
    D --> E["能读官方源码"]

    style A fill:#e8f5e9
    style E fill:#e1f5fe
```

---

## 十二、核心概念速查

### 12.1 LCEL 核心概念

| 概念 | 解释 | 示例 |
|------|------|------|
| Runnable | 统一接口 | `Runnable[Input, Output]` |
| invoke | 同步执行 | `chain.invoke(input)` |
| ainvoke | 异步执行 | `await chain.ainvoke(input)` |
| `\|` | 管道组合 | `prompt \| llm \| parser` |
| pipe | 链式方法 | `chain.pipe(a, b)` |
| RunnableSequence | 顺序组合 | `a \| b \| c` |
| RunnableParallel | 并行组合 | `{k1: a, k2: b}` |
| RunnableLambda | 函数适配 | `RunnableLambda(str.upper)` |
| RunnablePassthrough | 透传 | `RunnablePassthrough()` |

### 12.2 七层架构速查

| 层 | 核心类 | 一句话 |
|:--:|--------|--------|
| L1 | Runnable | 所有组件的统一接口 |
| L2 | PromptTemplate, BaseLLM | 提示词和模型封装 |
| L3 | RunnableSequence, LLMChain | 组件组合 |
| L4 | ConversationBufferMemory | 对话上下文 |
| L5 | VectorStore, RetrievalQA | 知识接入 |
| L6 | BaseTool, Calculator | 能力扩展 |
| L7 | ReActAgent, AgentExecutor | 自主决策 |

### 12.3 设计模式速查

| 模式 | 体现 |
|------|------|
| 模板方法 | `BaseLLM.invoke` 调用 `_generate` |
| 装饰器 | `with_retry`（官方版） |
| 适配器 | `RunnableLambda` |
| 组合 | `RunnableSequence`、`RunnableParallel` |
| 泛型 | `Generic[Input, Output]` |
| 观察者 | 回调系统 |

---

## 十三、常见问题

### Q1: 需要安装 OpenAI 才能用吗？

不需要。默认使用 `FakeLLM`，零依赖运行。需要真实 OpenAI 时才安装 `openai` 包。

### Q2: 适合生产环境用吗？

不适合。教学版裁剪了重试、降级、流式、批量等生产特性。生产环境请用官方 LangChain。

### Q3: 学完能直接用官方 LangChain 吗？

可以。类名、接口、语义对齐官方，学完能无缝读官方源码。

### Q4: 为什么用 `|` 而不是 `+`？

`|` 在 Unix 中表示管道，语义与 LCEL 一致。`+` 暗示可交换，但管道不可交换。

### Q5: 支持 Python 3.9 吗？

不支持。需要 Python 3.10+（用了 `match/case`、`X | None` 语法）。

### Q6: 如何切换为真实模型？

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY
```

代码中把 `FakeLLM()` 换成 `ChatOpenAI()` 即可。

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

## 十五、技术栈

### 15.1 核心依赖

| 依赖 | 版本 | 用途 |
|------|------|------|
| Python | 3.10+ | 运行时 |
| pydantic | >=2.0 | 数据验证 |
| numpy | >=1.24 | 向量运算 |

### 15.2 可选依赖

| 依赖 | 用途 |
|------|------|
| openai | OpenAI API 调用 |
| faiss-cpu | 向量检索加速 |

### 15.3 开发工具

| 工具 | 用途 |
|------|------|
| uv | 包管理 |
| hatchling | 构建后端 |
| pytest | 测试框架 |
| ruff | 代码检查 |
| mypy | 类型检查 |
| MkDocs Material | 文档 |

---

## 十六、社区与支持

### 16.1 反馈渠道

- **Issue**：[GitHub Issues](https://github.com/your-username/langchain-from-scratch/issues)
- **PR**：欢迎提交 Pull Request
- **讨论**：GitHub Discussions

### 16.2 更新计划

- 持续优化文档
- 补充更多示例
- 对齐官方新版本特性（选择性）

---

## 十七、总结

### 17.1 一句话介绍

Mini-LangChain 用 7.5% 的代码量讲透 LangChain 80% 的核心设计，全中文、零门槛、架构忠实。

### 17.2 核心价值

```mermaid
graph TB
    A["Mini-LangChain"] --> B["理解 LangChain 设计哲学"]
    A --> C["掌握 LCEL 核心抽象"]
    A --> D["能读官方源码"]
    A --> E["面试加分"]

    style A fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 17.3 下一步

/// note | 下一步
前往 [架构总览](00_overview.md) 了解整体设计哲学，或直接跳到 [Runnable 与 LCEL](01_runnable.md) 开始编码之旅。
///

---

## 十八、快速链接

### 18.1 文档链接

- [架构总览](00_overview.md)
- [1.1 Runnable 与 LCEL](01_runnable.md)
- [1.2 回调系统](01_callbacks.md)
- [1.3 输出解析器](01_output_parser.md)
- [2.1 提示词模板](02_prompts.md)
- [2.2 LLM 封装](02_llms.md)
- [3.1 LCEL 详解](03_lcel.md)
- [3.2 LLMChain](03_llm_chain.md)
- [4.1 记忆](04_memory.md)
- [5.1 检索与 RAG](05_rag.md)
- [6.1 工具与代理](06_agents.md)
- [7.1 对比官方实现](99_comparison.md)

### 18.2 外部链接

- [LangChain 官方文档](https://python.langchain.com/)
- [LCEL 文档](https://python.langchain.com/docs/expression_language/)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)
- [MkDocs Material](https://squidfunk.github.io/mkdocs-material/)

---

## 十九、项目统计

### 19.1 代码统计

| 指标 | 数值 |
|------|------|
| 源码行数 | ~2450 行 |
| 测试行数 | ~1500 行 |
| 文档行数 | ~5000 行 |
| 依赖数 | 2（核心） |
| Python 版本 | 3.10+ |
| License | MIT |

### 19.2 学习时长

| 阶段 | 时长 |
|------|:----:|
| 基础（L1-L2） | ~1 小时 |
| 核心（L3） | ~1 小时 |
| 进阶（L4-L5） | ~1.5 小时 |
| 高级（L6-L7） | ~1 小时 |
| 总结 | ~0.5 小时 |
| **总计** | **~5 小时** |

---

## 二十、致谢

感谢以下开源项目，没有它们就没有 Mini-LangChain：

- **[LangChain](https://github.com/langchain-ai/langchain)** — 教学复现的对象，设计哲学的来源
- **[MkDocs Material](https://squidfunk.github.io/mkdocs-material/)** — 优秀的文档主题
- **[uv](https://github.com/astral-sh/uv)** — 极快的 Python 包管理器
- **[pydantic](https://github.com/pydantic/pydantic)** — 强大的数据验证库
- **[ruff](https://github.com/astral-sh/ruff)** — 极快的代码检查工具
- **[pytest](https://github.com/pytest-dev/pytest)** — 成熟的测试框架

感谢所有为 LLM 应用生态做出贡献的开发者。

---

## 二十一、设计哲学详解

### 21.1 可组合性

```mermaid
graph LR
    A["PromptTemplate"] -->|"\|"| B["LLM"]
    B -->|"\|"| C["OutputParser"]
    C --> D["结果"]

    E["Retriever"] -->|"\|"| F["PromptTemplate"]
    F -->|"\|"| G["LLM"]

    style A fill:#e1f5fe
    style E fill:#e1f5fe
    style D fill:#e8f5e9
    style G fill:#fff3e0
```

可组合性让组件像积木一样拼装，每个组件独立开发、测试、复用。

### 21.2 抽象与实现分离

```python
# 抽象层定义接口
class BaseLLM(Runnable[str, str]):
    def _generate(self, prompt: str) -> str:
        raise NotImplementedError

# 实现层提供具体逻辑
class FakeLLM(BaseLLM):
    def _generate(self, prompt: str) -> str:
        return f"收到: {prompt}"

class ChatOpenAI(BaseLLM):
    def _generate(self, prompt: str) -> str:
        # 调用 OpenAI API
        ...
```

### 21.3 声明式编排

```python
# 声明式：描述"做什么"，不描述"怎么做"
chain = prompt | llm | parser

# 命令式：描述每一步怎么做
result = parser.invoke(llm.invoke(prompt.invoke(input)))
```

### 21.4 上下文延续

```mermaid
sequenceDiagram
    participant U as 用户
    participant M as Memory
    participant L as LLM

    U->>M: "我叫小明"
    M->>L: invoke("我叫小明")
    L-->>M: "你好小明"
    M->>M: save("我叫小明", "你好小明")

    U->>M: "我叫什么？"
    M->>M: load() → "Human: 我叫小明\nAI: 你好小明"
    M->>L: invoke("我叫什么？\n历史: ...")
    L-->>M: "你叫小明"
```

### 21.5 能力增强

```mermaid
graph TB
    A["裸 LLM"] --> B["+ Memory"]
    B --> C["+ RAG"]
    C --> D["+ Tool"]
    D --> E["+ Agent"]

    A --> A1["只能说"]
    B --> B1["能记住"]
    C --> C1["能知道私有知识"]
    D --> D1["能做事"]
    E --> E1["能自主决策"]

    style A fill:#ffebee
    style E fill:#e8f5e9
```

---

## 二十二、完整示例：端到端 RAG

### 22.1 场景描述

构建一个完整的 RAG 应用：用户提问 → 检索相关文档 → 生成答案。

### 22.2 代码实现

```python
from mini_langchain.schema import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
    StrOutputParser,
)
from mini_langchain import PromptTemplate, FakeLLM

# 1. 准备知识库
knowledge_base = [
    {"content": "猫是哺乳动物，喜欢睡觉。", "metadata": {"topic": "猫"}},
    {"content": "狗是哺乳动物，是人类朋友。", "metadata": {"topic": "狗"}},
    {"content": "鸟是卵生动物，会飞。", "metadata": {"topic": "鸟"}},
]

# 2. 简单检索器
def retrieve(query: str) -> str:
    for doc in knowledge_base:
        if doc["metadata"]["topic"] in query:
            return doc["content"]
    return "未找到相关信息。"

# 3. 构建提示词
prompt = PromptTemplate(
    "根据以下上下文回答问题。如果上下文中没有答案，请说'我不知道'。\n\n"
    "上下文: {context}\n"
    "问题: {question}\n"
    "答案:"
)

# 4. 创建 LLM
llm = FakeLLM(response_func=lambda p: f"根据上下文: {p.split('上下文: ')[-1].split(chr(10))[0]}")

# 5. 构建 RAG 链
rag_chain = (
    RunnableParallel(
        context=RunnableLambda(retrieve),
        question=RunnablePassthrough(),
    )
    | prompt
    | llm
    | StrOutputParser()
)

# 6. 执行
print(rag_chain.invoke("猫是什么动物？"))
print(rag_chain.invoke("鸟有什么特点？"))
```

### 22.3 执行流程

```mermaid
graph TB
    Q["'猫是什么动物？'"] --> RP["RunnableParallel"]
    RP --> R["retrieve('猫是什么？')<br/>→ '猫是哺乳动物...'"]
    RP --> PT["passthrough<br/>→ '猫是什么动物？'"]
    R --> M["合并为 dict"]
    PT --> M
    M --> P["PromptTemplate<br/>→ 完整提示词"]
    P --> L["FakeLLM<br/>→ 生成回复"]
    L --> O["StrOutputParser<br/>→ 字符串"]
    O --> A["最终答案"]

    style Q fill:#e8f5e9
    style A fill:#e1f5fe
```

---

## 二十三、完整示例：带记忆的对话

### 23.1 代码实现

```python
from mini_langchain.memory import ConversationBufferMemory
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

# 创建记忆
memory = ConversationBufferMemory()

# 创建组件
prompt = PromptTemplate("历史: {history}\n用户: {input}\nAI:")
llm = FakeLLM(response_func=lambda p: f"你好，我收到了: {p.split('用户: ')[-1]}")
parser = StrOutputParser()

# 对话函数
def chat(user_input: str) -> str:
    # 1. 加载历史
    history = memory.load_memory_variables({}).get("history", "")
    # 2. 调用链
    chain = prompt | llm | parser
    response = chain.invoke({"history": history, "input": user_input})
    # 3. 保存上下文
    memory.save_context(user_input, response)
    return response

# 模拟多轮对话
print(chat("你好"))           # 第一轮
print(chat("我叫小明"))       # 第二轮（带历史）
print(chat("我叫什么？"))     # 第三轮（带完整历史）
```

### 23.2 对话流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as chat 函数
    participant M as Memory
    participant L as LLM

    U->>C: "你好"
    C->>M: load_memory_variables()
    M-->>C: {} (空历史)
    C->>L: invoke("历史: \n用户: 你好\nAI:")
    L-->>C: "你好，我收到: 你好"
    C->>M: save_context("你好", "你好，我收到: 你好")
    C-->>U: "你好，我收到: 你好"

    U->>C: "我叫小明"
    C->>M: load_memory_variables()
    M-->>C: {history: "Human: 你好\nAI: 你好，我收到: 你好"}
    C->>L: invoke("历史: ...\n用户: 我叫小明\nAI:")
    L-->>C: "你好，我收到: 我叫小明"
    C->>M: save_context(...)
    C-->>U: "你好，我收到: 我叫小明"
```

---

## 二十四、完整示例：Agent 调用工具

### 24.1 代码实现

```python
from mini_langchain.tools import Calculator
from mini_langchain.agents import ReActAgent, AgentExecutor
from mini_langchain import FakeLLM

# 1. 创建工具
calculator = Calculator()

# 2. 创建 LLM（模拟 ReAct 输出）
llm = FakeLLM(responses=[
    "Thought: 我需要计算 1+1\nAction: calculator\nAction Input: 1+1",
    "Thought: 我已经得到答案\nFinal Answer: 1+1 等于 2",
])

# 3. 创建 Agent
agent = ReActAgent(llm=llm, tools=[calculator])

# 4. 创建执行器
executor = AgentExecutor(agent=agent)

# 5. 执行
result = executor.invoke("1+1等于几？")
print(result)
```

### 24.2 ReAct 循环

```mermaid
graph TB
    Q["'1+1等于几？'"] --> P["构造 Prompt<br/>(含工具描述)"]
    P --> L1["LLM 第1次调用"]
    L1 --> O1["Thought: 需要计算<br/>Action: calculator<br/>Action Input: 1+1"]
    O1 --> P1["解析: Action=calculator<br/>Input=1+1"]
    P1 --> T["执行 Calculator(1+1)"]
    T --> O2["Observation: 2"]
    O2 --> P2["构造 Prompt<br/>(含 Observation)"]
    P2 --> L2["LLM 第2次调用"]
    L2 --> O3["Thought: 得到答案<br/>Final Answer: 1+1 等于 2"]
    O3 --> A["返回: '1+1 等于 2'"]

    style Q fill:#e8f5e9
    style A fill:#e1f5fe
```

---

## 二十五、LCEL 语法速查

### 25.1 基本语法

```python
# 管道组合
chain = a | b | c

# 等价的 pipe 方法
chain = a.pipe(b, c)

# 并行分支
parallel = RunnableParallel({
    "key1": runnable1,
    "key2": runnable2,
})

# dict 语法糖
chain = {"key1": runnable1, "key2": runnable2} | prompt | llm

# 透传
passthrough = RunnablePassthrough()

# 函数包装
lambda_r = RunnableLambda(func)
# 或自动包装
chain = llm | str.upper  # str.upper 自动包装
```

### 25.2 执行方式

```python
# 同步
result = chain.invoke(input)

# 异步
result = await chain.ainvoke(input)

# 带配置
result = chain.invoke(input, config={"callbacks": manager})
```

### 25.3 类型标注

```python
# Runnable 类型
prompt: Runnable[dict, str]       # 输入 dict，输出 str
llm: Runnable[str, str]           # 输入 str，输出 str
parser: Runnable[str, Any]        # 输入 str，输出任意

# 组合后的类型
chain = prompt | llm | parser     # Runnable[dict, Any]
```

---

## 二十六、调试技巧

### 26.1 查看链结构

```python
chain = prompt | llm | parser
print(chain)
# PromptTemplate(template='...') | FakeLLM(mode=func) | StrOutputParser()
```

### 26.2 分步执行

```python
# 分步调试
step1 = prompt.invoke({"topic": "猫"})
print(f"prompt 输出: {step1}")

step2 = llm.invoke(step1)
print(f"llm 输出: {step2}")

step3 = parser.invoke(step2)
print(f"parser 输出: {step3}")
```

### 26.3 使用回调

```python
from mini_langchain.schema import LoggingCallbackHandler, CallbackManager

handler = LoggingCallbackHandler()
manager = CallbackManager(handlers=[handler])

chain.invoke({"topic": "猫"}, config={"callbacks": manager})
# 会打印 on_llm_start / on_llm_end 等日志
```

### 26.4 异步调试

```python
import asyncio

async def debug_async():
    result = await chain.ainvoke({"topic": "猫"})
    print(result)

asyncio.run(debug_async())
```

---

## 二十七、性能建议

### 27.1 复用链

```python
# ✅ 复用
chain = prompt | llm | parser
for q in questions:
    result = chain.invoke({"question": q})

# ❌ 重复创建
for q in questions:
    chain = prompt | llm | parser  # 重复创建
    result = chain.invoke({"question": q})
```

### 27.2 异步并发

```python
import asyncio

async def concurrent():
    chain = prompt | llm | parser
    # 并发执行多个请求
    tasks = [chain.ainvoke({"question": q}) for q in questions]
    results = await asyncio.gather(*tasks)
    return results
```

### 27.3 用 RunnableLambda 包装纯函数

```python
# ✅ 轻量
chain = llm | RunnableLambda(str.strip) | RunnableLambda(str.upper)

# ❌ 过重（自定义 Runnable）
class StripRunnable(Runnable[str, str]):
    def invoke(self, input, config=None):
        return input.strip()
```

---

## 二十八、迁移到官方 LangChain

### 28.1 基本迁移

```python
# Mini-LangChain
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser
chain = PromptTemplate("回答: {q}") | FakeLLM() | StrOutputParser()

# 官方 LangChain
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import FakeListLLM
chain = PromptTemplate.from_template("回答: {q}") | FakeListLLM(responses=["ok"]) | StrOutputParser()
```

### 28.2 主要差异

| Mini-LangChain | 官方 LangChain | 差异 |
|----------------|----------------|------|
| `PromptTemplate("...")` | `PromptTemplate.from_template("...")` | 官方推荐用类方法 |
| `FakeLLM()` | `FakeListLLM(responses=[...])` | 类名不同 |
| `chain.invoke(input)` | `chain.invoke(input)` | ✅ 一致 |
| `chain \|` | `chain \|` | ✅ 一致 |
| 无 `batch` | `chain.batch([...])` | 官方有 |
| 无 `stream` | `chain.stream(input)` | 官方有 |

### 28.3 迁移建议

1. **类名替换**：大部分类名一致，少数需替换
2. **方法一致**：`invoke`/`ainvoke`/`|` 完全一致
3. **额外功能**：官方版有 `batch`/`stream`/`with_retry` 等
4. **集成更多**：官方版有 70+ LLM 集成

---

## 二十九、面试要点

### 29.1 常见面试题

**Q: 解释 LCEL 的设计动机？**

A: 解决旧版 LangChain 的类爆炸问题。每种组合方式都需要一个专门的 Chain 子类（LLMChain、RetrievalQA、SequentialChain...），导致 50+ 个类。LCEL 的洞察是所有组件都是 `input → output`，用 `Runnable` 统一接口，用 `|` 运算符统一组合。

**Q: `|` 运算符如何实现？**

A: 重载 `Runnable.__or__` 方法。当执行 `a | b` 时，Python 调用 `a.__or__(b)`，返回 `RunnableSequence(a, b)`。如果 `b` 不是 Runnable，自动用 `RunnableLambda` 包装。

**Q: RunnableSequence 的展平优化是什么？**

A: `a | b | c` 展平为 `RunnableSequence(a, b, c)`，而非嵌套的 `RunnableSequence(RunnableSequence(a, b), c)`。通过重写 `__or__` 实现，避免递归调用，更高效更易调试。

**Q: ainvoke 的默认实现有什么局限？**

A: 默认用 `asyncio.to_thread` 在线程池中运行同步 `invoke`。局限：GIL 限制 CPU 并行、线程开销、无法取消。需要高性能的组件应重写 `ainvoke` 用原生异步。

**Q: 延迟导入解决什么问题？**

A: 解决循环依赖。`runnable.py` 的 `__or__` 需要 `RunnableSequence`，而 `runnable_sequence.py` 继承 `Runnable`。延迟导入在方法调用时才执行，此时所有模块已加载完毕。

### 29.2 面试加分点

- 能画出 Runnable 的类层次图
- 能解释泛型 `Generic[Input, Output]` 的作用
- 能对比 LCEL 与 Unix 管道、Java Stream、RxJS
- 能说出教学版与官方版的取舍原因

---

## 三十、总结

### 30.1 一句话总结

Mini-LangChain 用 7.5% 的代码量讲透 LangChain 80% 的核心设计，全中文、零门槛、架构忠实。

### 30.2 核心收获

```mermaid
graph TB
    A["学完 Mini-LangChain"] --> B["理解 LCEL 设计哲学"]
    A --> C["掌握 Runnable 核心抽象"]
    A --> D["能读官方源码"]
    A --> E["面试加分"]
    A --> F["能构建 LLM 应用"]

    style A fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 30.3 下一步

/// note | 开始学习
准备好开始了吗？前往 [架构总览](00_overview.md) 或 [Runnable 与 LCEL](01_runnable.md) 开始你的学习之旅！
///
