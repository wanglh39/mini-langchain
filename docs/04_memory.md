# 第四章 · 对话记忆

> 让无状态模型"记住"上下文——三种记忆策略的取舍与实现。

大语言模型有一个根本性特征：**无状态**。每次调用都是独立的，模型不会自动"记住"之前的对话。但几乎所有真实的对话应用都需要上下文延续——用户说了"我叫小明"，下一轮问"我叫什么"，期望模型回答"小明"。

记忆机制（Memory）正是为了弥补这一缺陷而存在。它在调用之间维护上下文，让无状态模型表现得"有记忆"。Mini-LangChain 实现了三种最核心的记忆策略：

- **ConversationBufferMemory**：全量保存所有对话历史；
- **ConversationBufferWindowMemory**：只保留最近 k 轮；
- **ConversationSummaryMemory**：用 LLM 压缩为摘要。

这三种策略代表了"信息完整性 vs Token 消耗"的取舍三角。本章将深入剖析它们的设计动机、实现细节、适用场景，以及通过 `ConversationChain` 与 LLM 集成的方式。

---

## 一、设计动机

### 1.1 问题：LLM 是无状态的

每次调用 LLM 都是独立的——它不会"记住"之前的对话：

```python
llm.invoke("我叫小明")    # → "你好小明!"
llm.invoke("我叫什么？")  # → "我不知道你叫什么"  ← 忘了!
```

这是因为 LLM 的底层架构（Transformer）是**无状态函数**：输入一段文本，输出一段文本，没有跨调用的状态保持。模型的"记忆"完全来自当前输入——如果当前输入里没有之前的对话，模型就"不知道"之前说过什么。

### 1.2 朴素的解决方案：手动拼接历史

最直观的解决方法是手动把历史拼进提示词：

```python
history = ""

# 第一轮
prompt1 = f"历史: {history}\n用户: 我叫小明\nAI:"
reply1 = llm.invoke(prompt1)  # "你好小明!"
history += f"用户: 我叫小明\nAI: {reply1}\n"

# 第二轮
prompt2 = f"历史: {history}\n用户: 我叫什么？\nAI:"
reply2 = llm.invoke(prompt2)  # "你叫小明"
history += f"用户: 我叫什么？\nAI: {reply2}\n"
```

这能工作，但有三个问题：

1. **代码重复**：每轮都要手动拼接历史、调用模型、更新历史，逻辑散落；
2. **历史管理混乱**：`history` 是普通字符串，无法控制长度、无法格式化、无法持久化；
3. **策略不可切换**：如果想从"全量保存"换成"只保留最近 5 轮"，要改所有拼接逻辑。

### 1.3 第二个问题：历史越来越长

全量保存历史的致命问题是**Token 消耗线性增长**：

```
第 1 轮: 100 token
第 2 轮: 200 token
第 3 轮: 300 token
...
第 100 轮: 10000 token
```

而模型的上下文窗口有限（GPT-4o 是 128K，GPT-3.5 是 16K）。当历史超出窗口，要么调用失败，要么被模型截断（丢失早期信息）。

我们需要**可控的记忆策略**——在信息保留和 Token 消耗之间取舍。

### 1.4 第三个问题：不同场景需要不同策略

- **短对话**（< 10 轮）：全量保存即可，简单且不丢信息；
- **中等对话**（10-50 轮）：全量太长，只保留最近几轮；
- **长对话**（> 50 轮）：连最近几轮都太多，需要把历史压缩为摘要；
- **客服系统**：需要记住用户姓名、偏好等长期信息，摘要更合适。

没有"最优策略"，只有"适合场景的策略"。我们需要一个**可插拔的记忆接口**，让上层代码切换策略时无需修改。

### 1.5 解决方案：Memory 抽象 + 三种实现

```python
class BaseMemory:
    def load_memory_variables(self, inputs) -> dict: ...  # 加载记忆
    def save_context(self, inputs, outputs) -> None: ...  # 保存交互
    def clear(self) -> None: ...                          # 清空
```

`BaseMemory` 定义了三个方法的接口。三种实现对应三种策略：

```python
# 短对话：全量保存
memory = ConversationBufferMemory()

# 中等对话：只保留最近 5 轮
memory = ConversationBufferWindowMemory(k=5)

# 长对话：压缩为摘要
memory = ConversationSummaryMemory(llm=llm)
```

切换策略只需改一行，上层代码（`ConversationChain`）完全不变。

### 1.6 Memory 的工作流程

Memory 在 `ConversationChain` 中的工作流程：

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as ConversationChain
    participant M as Memory
    participant L as LLM

    U->>C: "我叫小明"
    C->>M: load_memory_variables()
    M-->>C: {history: ""}
    C->>L: invoke("history=\nHuman: 我叫小明")
    L-->>C: "你好小明!"
    C->>M: save_context(输入, 输出)
    C-->>U: "你好小明!"

    U->>C: "我叫什么？"
    C->>M: load_memory_variables()
    M-->>C: {history: "Human: 我叫小明\nAI: 你好小明!"}
    C->>L: invoke("history=...\nHuman: 我叫什么？")
    L-->>C: "你叫小明"
    C-->>U: "你叫小明"
```

每轮对话分五步：

1. **加载记忆**：`load_memory_variables` 获取历史；
2. **合并输入**：历史 + 当前输入 → 完整提示词；
3. **调用 LLM**：生成回复；
4. **保存上下文**：`save_context` 把本轮对话存入记忆；
5. **返回结果**。

这个流程对所有记忆策略都一样，差异只在 `load_memory_variables` 和 `save_context` 的具体实现。

---

## 二、架构设计

### 2.1 类层次总览

```mermaid
graph TB
    B["BaseMemory<br/>── 抽象基类 ──<br/>memory_variables<br/>load_memory_variables<br/>save_context<br/>clear"]

    BF["ConversationBufferMemory<br/>── 全量缓冲 ──<br/>buffer: list[ChatMessage]"]
    W["ConversationBufferWindowMemory<br/>── 滑动窗口 ──<br/>k: int<br/>buffer: list[ChatMessage]"]
    S["ConversationSummaryMemory<br/>── 摘要 ──<br/>llm: BaseLLM<br/>summary: str"]

    B --> BF
    B --> W
    B --> S

    style B fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style BF fill:#e1f5fe,stroke:#01579b
    style W fill:#c8e6c9,stroke:#388e3c
    style S fill:#f3e5f5,stroke:#4a148c
```

三个具体类都继承自 `BaseMemory`，但**互不继承**——它们是平行的三种策略。`ConversationBufferWindowMemory` 内部复用了 `ConversationBufferMemory` 的 `_extract_text` 静态方法，但不继承其状态。

### 2.2 三种记忆策略对比

| 策略 | 原理 | Token 消耗 | 信息保留 | 额外开销 | 适用场景 |
|------|------|:----------:|:--------:|:--------:|----------|
| **Buffer** | 全量保存 | 线性增长 | 100% | 无 | 短对话、测试 |
| **Window** | 只保留最近 k 轮 | 有上限 | 部分 | 无 | 中等对话 |
| **Summary** | LLM 压缩为摘要 | 固定 | 摘要级 | 每轮 1 次 LLM 调用 | 长对话 |

### 2.3 三种策略的可视化对比

```mermaid
graph TB
    subgraph "Buffer (全量保存)"
        B1["Human: 第1轮"] --> B2["AI: 回复1"]
        B2 --> B3["Human: 第2轮"]
        B3 --> B4["AI: 回复2"]
        B4 --> B5["Human: 第3轮"]
        B5 --> B6["AI: 回复3"]
        B6 --> B7["Human: 第4轮"]
        B7 --> B8["AI: 回复4"]
    end

    subgraph "Window k=2 (最近2轮)"
        W1["Human: 第3轮"]
        W1 --> W2["AI: 回复3"]
        W2 --> W3["Human: 第4轮"]
        W3 --> W4["AI: 回复4"]
    end

    subgraph "Summary (摘要)"
        S1["摘要: 用户进行了4轮对话，<br/>讨论了..."]
    end

    style B1 fill:#e1f5fe
    style W1 fill:#fff3e0
    style S1 fill:#c8e6c9
```

- **Buffer**：保留所有 4 轮，Token 最长，信息最全；
- **Window k=2**：只保留最近 2 轮，Token 有上限，丢失了第 1、2 轮；
- **Summary**：压缩为一段摘要，Token 固定，信息有损但保留了关键点。

### 2.4 ConversationChain 集成架构

```mermaid
graph LR
    subgraph "ConversationChain.invoke({'input': '...'})"
        L["1. load_memory_variables"]
        M["2. 合并历史 + 输入"]
        P["3. prompt.invoke(合并后)"]
        I["4. llm.invoke(提示词)"]
        S["5. save_context(输入, 输出)"]
        R["6. return 输出"]
    end

    L --> M --> P --> I --> S --> R

    style L fill:#e1f5fe
    style S fill:#e1f5fe
    style I fill:#fff3e0
```

`ConversationChain` 是 `Runnable[dict, str]`，它编排了 Memory 和 LLM 的协作。注意它是 `dict → str`（输入 `{"input": "..."}`，输出回复字符串），因此也能接入更大的 LCEL 管道。

### 2.5 BaseMemory 接口设计

```mermaid
classDiagram
    class BaseMemory {
        +list~str~ memory_variables
        +load_memory_variables(inputs) dict
        +save_context(inputs, outputs) void
        +clear() void
    }
    class ConversationBufferMemory {
        +str memory_key
        +list~ChatMessage~ buffer
        +int message_count
    }
    class ConversationBufferWindowMemory {
        +int k
        +str memory_key
        +list~ChatMessage~ buffer
    }
    class ConversationSummaryMemory {
        +BaseLLM llm
        +str memory_key
        +str summary
    }

    BaseMemory <|-- ConversationBufferMemory
    BaseMemory <|-- ConversationBufferWindowMemory
    BaseMemory <|-- ConversationSummaryMemory
```

三个方法的职责：

- **`memory_variables`**：返回记忆提供的变量名列表（默认 `["history"]`），用于注入提示词；
- **`load_memory_variables(inputs)`**：加载记忆，返回 `{"history": "..."}` 字典。`inputs` 参数允许某些实现参考当前输入决定加载什么；
- **`save_context(inputs, outputs)`**：保存一轮交互。`inputs` 是用户输入字典，`outputs` 是模型输出字典；
- **`clear()`**：清空所有记忆。

### 2.6 数据流：从对话到记忆到提示词

```mermaid
graph LR
    U["用户输入<br/>{input: '我叫小明'}"]
    H["历史记忆<br/>{history: 'Human: ...'}"]
    M["合并<br/>{history: ..., input: '我叫小明'}"]
    P["提示词模板<br/>'历史: {history}\nHuman: {input}\nAI:'"]
    T["完整提示词文本"]
    L["LLM"]
    O["回复<br/>'你好小明!'"]
    S["save_context<br/>保存 (input, output)"]

    U --> M
    H --> M
    M --> P
    P --> T
    T --> L
    L --> O
    O --> S
    S --> H

    style H fill:#e1f5fe
    style S fill:#e1f5fe
```

记忆是**循环更新**的：每轮加载历史 → 生成回复 → 保存新对话 → 下一轮加载更新后的历史。这个循环是所有对话系统的核心模式。

---

## 三、关键源码解析

### 3.1 BaseMemory 抽象基类

???+ abstract "src/mini_langchain/memory/base.py"
    ```python
    class BaseMemory:
        """记忆系统抽象基类。"""

        @property
        def memory_variables(self) -> list[str]:
            """记忆提供的变量名列表，默认为 ["history"]。"""
            return ["history"]

        def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
            """加载记忆变量，返回将注入提示词的字典。"""
            raise NotImplementedError

        def save_context(
            self,
            inputs: dict[str, Any],
            outputs: dict[str, Any],
        ) -> None:
            """保存一轮交互的输入和输出到记忆。"""
            raise NotImplementedError

        def clear(self) -> None:
            """清空所有记忆。"""
            raise NotImplementedError
    ```

### 3.2 BaseMemory 接口解析

#### 3.2.1 memory_variables 属性

```python
@property
def memory_variables(self) -> list[str]:
    return ["history"]
```

这个属性告诉 `ConversationChain`："我提供一个叫 `history` 的变量"。`ConversationChain` 据此知道提示词模板里需要 `{history}` 占位符。

如果记忆提供多个变量（如 `["history", "user_name"]`），提示词模板也要有对应的占位符。教学版三种记忆都只提供 `["history"]`。

#### 3.2.2 load_memory_variables 的 inputs 参数

```python
def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
```

`inputs` 是当前用户输入。大多数记忆实现不需要它（直接返回历史），但某些高级记忆可能参考当前输入决定加载什么——比如只加载与当前话题相关的历史。

教学版三种实现都忽略 `inputs`，直接返回全部记忆。

#### 3.2.3 save_context 的输入输出格式

```python
def save_context(self, inputs: dict, outputs: dict) -> None:
```

`inputs` 和 `outputs` 都是字典，而非裸字符串。这是因为 `ConversationChain` 的输入是 `{"input": "..."}`，输出是 `{"output": "..."}`。记忆实现需要从字典中提取文本——`_extract_text` 方法负责这个。

### 3.3 ConversationBufferMemory 实现

???+ abstract "src/mini_langchain/memory/buffer.py"
    ```python
    class ConversationBufferMemory(BaseMemory):
        """全量缓冲记忆：保存所有对话历史。"""

        def __init__(self, memory_key: str = "history") -> None:
            self.memory_key = memory_key
            self.buffer: list[ChatMessage] = []

        @property
        def memory_variables(self) -> list[str]:
            return [self.memory_key]

        def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
            """返回格式化的历史对话字符串。"""
            history = "\n".join(str(msg) for msg in self.buffer)
            return {self.memory_key: history}

        def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
            """保存一轮对话（human + ai 消息）。"""
            human_text = self._extract_text(inputs)
            ai_text = self._extract_text(outputs)
            self.buffer.append(ChatMessage(role="human", content=human_text))
            self.buffer.append(ChatMessage(role="ai", content=ai_text))

        @staticmethod
        def _extract_text(d: dict[str, Any]) -> str:
            """从字典中提取文本，尝试常见键名。"""
            for key in ("input", "question", "query", "human", "output", "answer", "result", "ai"):
                if key in d and isinstance(d[key], str):
                    return d[key]
            for value in d.values():
                if isinstance(value, str):
                    return value
            return str(d)

        def clear(self) -> None:
            self.buffer = []

        @property
        def message_count(self) -> int:
            return len(self.buffer)
    ```

### 3.4 ConversationBufferMemory 关键设计点

#### 3.4.1 buffer 用 list[ChatMessage] 而非字符串

```python
self.buffer: list[ChatMessage] = []
```

用消息对象列表而非拼接的字符串，好处是：

1. **结构化**：每条消息有明确的角色和内容，便于后续处理；
2. **可扩展**：可以给消息加元数据（时间戳、token 数等）而不破坏格式；
3. **窗口记忆复用**：`ConversationBufferWindowMemory` 可以直接对列表切片。

如果用字符串拼接，要做"最近 k 轮"就得解析字符串还原消息，复杂且脆弱。

#### 3.4.2 _extract_text 的键名优先级

```python
@staticmethod
def _extract_text(d: dict[str, Any]) -> str:
    for key in ("input", "question", "query", "human", "output", "answer", "result", "ai"):
        if key in d and isinstance(d[key], str):
            return d[key]
    for value in d.values():
        if isinstance(value, str):
            return value
    return str(d)
```

这个方法从字典中提取文本，按常见键名优先级尝试：

1. **输入侧键名**：`input`、`question`、`query`、`human`；
2. **输出侧键名**：`output`、`answer`、`result`、`ai`；
3. **兜底**：取第一个字符串值；
4. **最终兜底**：`str(d)`。

这种"尝试多种键名"的设计让记忆能适配不同的上游接口——`ConversationChain` 用 `{"input": ...}`，其他链可能用 `{"question": ...}`。

#### 3.4.3 load_memory_variables 的格式化

```python
def load_memory_variables(self, inputs) -> dict:
    history = "\n".join(str(msg) for msg in self.buffer)
    return {self.memory_key: history}
```

`str(msg)` 调用 `ChatMessage.__str__`，返回 `"Role: content"` 格式。所以历史字符串格式是：

```
Human: 你好
AI: 你好!
Human: 再见
AI: 再见!
```

这个格式会被 `ConversationChain` 注入到提示词模板的 `{history}` 占位符。

#### 3.4.4 save_context 追加两条消息

```python
def save_context(self, inputs, outputs) -> None:
    human_text = self._extract_text(inputs)
    ai_text = self._extract_text(outputs)
    self.buffer.append(ChatMessage(role="human", content=human_text))
    self.buffer.append(ChatMessage(role="ai", content=ai_text))
```

每轮对话保存两条消息：一条 `human`，一条 `ai`。这保持了对话的完整结构——加载时能区分用户和模型的发言。

### 3.5 ConversationBufferWindowMemory 实现

???+ abstract "src/mini_langchain/memory/window.py"
    ```python
    class ConversationBufferWindowMemory(BaseMemory):
        """滑动窗口记忆：只保留最近 k 轮对话。"""

        def __init__(self, k: int = 5, memory_key: str = "history") -> None:
            if k < 1:
                raise ValueError("窗口大小 k 必须 >= 1")
            self.k = k
            self.memory_key = memory_key
            self.buffer: list[ChatMessage] = []

        @property
        def memory_variables(self) -> list[str]:
            return [self.memory_key]

        def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
            """返回最近 k 轮对话（k*2 条消息）。"""
            recent = self.buffer[-self.k * 2:]
            history = "\n".join(str(msg) for msg in recent)
            return {self.memory_key: history}

        def save_context(self, inputs, outputs) -> None:
            """保存一轮对话。"""
            human_text = ConversationBufferMemory._extract_text(inputs)
            ai_text = ConversationBufferMemory._extract_text(outputs)
            self.buffer.append(ChatMessage(role="human", content=human_text))
            self.buffer.append(ChatMessage(role="ai", content=ai_text))

        def clear(self) -> None:
            self.buffer = []

        @property
        def message_count(self) -> int:
            return len(self.buffer)
    ```

### 3.6 ConversationBufferWindowMemory 关键设计点

#### 3.6.1 k 的语义：轮数而非消息数

```python
def load_memory_variables(self, inputs) -> dict:
    recent = self.buffer[-self.k * 2:]  # k 轮 = k*2 条消息
```

`k` 表示**轮数**，每轮包含一条 human 和一条 ai 消息，所以切片是 `[-k*2:]`。这让 API 更直观——`k=5` 表示"记住最近 5 轮对话"，而非"记住最近 5 条消息"。

#### 3.6.2 保存时不截断，加载时截断

```python
def save_context(self, inputs, outputs):
    # 保存时：追加，不截断
    self.buffer.append(...)

def load_memory_variables(self, inputs):
    # 加载时：只取最近 k*2 条
    recent = self.buffer[-self.k * 2:]
```

注意 `save_context` **不截断** buffer——它一直追加。截断只在 `load_memory_variables` 时发生。

这个设计选择有两个理由：

1. **保留完整历史**：如果后续想调整 `k`，完整历史还在，不需要重新对话；
2. **简化实现**：截断逻辑集中在一处，避免 `save` 和 `load` 的截断不一致。

代价是内存占用持续增长——长对话下 `buffer` 会很大。生产中可以考虑在 `save_context` 后异步截断，或用环形缓冲区。

#### 3.6.3 k 的验证

```python
if k < 1:
    raise ValueError("窗口大小 k 必须 >= 1")
```

构造时验证 `k >= 1`，避免 `k=0` 导致 `[-0:]` 切片出整个列表（Python 的 `[-0:]` 等于 `[0:]`，返回全部元素，这是常见陷阱）。

#### 3.6.4 复用 _extract_text

```python
def save_context(self, inputs, outputs):
    human_text = ConversationBufferMemory._extract_text(inputs)
    ai_text = ConversationBufferMemory._extract_text(outputs)
```

`ConversationBufferWindowMemory` 不继承 `ConversationBufferMemory`，但复用了它的静态方法 `_extract_text`。这是"**组合优于继承**"的体现——只需要一个方法，不需要继承整个类的状态和接口。

### 3.7 ConversationSummaryMemory 实现

???+ abstract "src/mini_langchain/memory/summary.py"
    ```python
    SUMMARY_PROMPT = PromptTemplate(
        "你是对话摘要助手。请根据当前摘要和新对话，生成更新的摘要。\n\n"
        "当前摘要: {summary}\n"
        "新对话:\n"
        "Human: {input}\n"
        "AI: {output}\n\n"
        "更新后的摘要:"
    )

    class ConversationSummaryMemory(BaseMemory):
        """摘要记忆：用 LLM 将历史压缩为摘要。"""

        def __init__(self, llm: BaseLLM, memory_key: str = "history", initial_summary: str = ""):
            self.llm = llm
            self.memory_key = memory_key
            self.summary: str = initial_summary

        @property
        def memory_variables(self) -> list[str]:
            return [self.memory_key]

        def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
            """返回当前摘要。"""
            return {self.memory_key: self.summary}

        def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
            """用 LLM 更新摘要。"""
            human_text = ConversationBufferMemory._extract_text(inputs)
            ai_text = ConversationBufferMemory._extract_text(outputs)

            prompt = SUMMARY_PROMPT.invoke({
                "summary": self.summary or "（空）",
                "input": human_text,
                "output": ai_text,
            })
            self.summary = self.llm.invoke(prompt)

        def clear(self) -> None:
            self.summary = ""
    ```

### 3.8 ConversationSummaryMemory 关键设计点

#### 3.8.1 SUMMARY_PROMPT 模板

```python
SUMMARY_PROMPT = PromptTemplate(
    "你是对话摘要助手。请根据当前摘要和新对话，生成更新的摘要。\n\n"
    "当前摘要: {summary}\n"
    "新对话:\n"
    "Human: {input}\n"
    "AI: {output}\n\n"
    "更新后的摘要:"
)
```

这个模板指导 LLM 如何更新摘要。它包含三个变量：

- `{summary}`：当前摘要（初始为空）；
- `{input}`：新的人类输入；
- `{output}`：新的 AI 回复。

LLM 据此生成"更新后的摘要"。这个模板是摘要策略的核心——不同的模板会产生不同风格的摘要。

#### 3.8.2 save_context 调用 LLM

```python
def save_context(self, inputs, outputs):
    human_text = ConversationBufferMemory._extract_text(inputs)
    ai_text = ConversationBufferMemory._extract_text(outputs)

    prompt = SUMMARY_PROMPT.invoke({
        "summary": self.summary or "（空）",
        "input": human_text,
        "output": ai_text,
    })
    self.summary = self.llm.invoke(prompt)
```

关键区别：`save_context` **调用 LLM** 生成新摘要。这意味着每次保存都产生一次 LLM 调用——成本和延迟的来源。

`self.summary or "（空）"` 处理初始空摘要，避免模板里出现 `"当前摘要: "` 后面什么都没有的尴尬。

#### 3.8.3 load 直接返回摘要

```python
def load_memory_variables(self, inputs) -> dict:
    return {self.memory_key: self.summary}
```

加载时直接返回当前摘要字符串，无需格式化。摘要已经是 LLM 生成的自然语言文本，可以直接注入提示词。

#### 3.8.4 没有 buffer

注意 `ConversationSummaryMemory` **没有** `buffer` 属性——它不保存原始消息，只保存摘要。这是与 Buffer/Window 的根本区别：信息在保存时就被压缩了，原始对话不可恢复。

#### 3.8.5 initial_summary 参数

```python
def __init__(self, llm, memory_key="history", initial_summary=""):
    self.summary = initial_summary
```

`initial_summary` 允许从非空摘要开始——比如预加载用户信息："用户叫小明，是 Python 开发者"。这让摘要记忆可以携带先验知识。

### 3.9 ConversationChain 实现

???+ abstract "src/mini_langchain/chains/conversation_chain.py"
    ```python
    DEFAULT_CONVERSATION_PROMPT_TEMPLATE = (
        "以下是人类与 AI 的对话历史:\n{history}\n\nHuman: {input}\nAI:"
    )

    class ConversationChain(Runnable[dict[str, Any], str]):
        """带记忆的对话链。"""

        def __init__(self, llm: BaseLLM, memory: BaseMemory, prompt: PromptTemplate | None = None):
            self.llm = llm
            self.memory = memory
            if prompt is not None:
                self.prompt = prompt
            else:
                self.prompt = PromptTemplate(DEFAULT_CONVERSATION_PROMPT_TEMPLATE)

        def invoke(self, input: dict[str, Any], config: RunnableConfig | None = None) -> str:
            """执行一轮对话：加载记忆 → 组装提示 → 调用 LLM → 保存上下文。"""
            # 1. 加载记忆变量
            memory_vars = self.memory.load_memory_variables(input)

            # 2. 合并记忆和当前输入
            full_input = {**memory_vars, **input}

            # 3. 格式化提示词
            prompt_text = self.prompt.invoke(full_input)

            # 4. 调用 LLM
            output = self.llm.invoke(prompt_text, config)

            # 5. 保存上下文到记忆
            self.memory.save_context(input, {"output": output})

            return output
    ```

### 3.10 ConversationChain 工作流程解析

#### 3.10.1 默认提示词模板

```python
DEFAULT_CONVERSATION_PROMPT_TEMPLATE = (
    "以下是人类与 AI 的对话历史:\n{history}\n\nHuman: {input}\nAI:"
)
```

默认模板把历史和当前输入拼成：

```
以下是人类与 AI 的对话历史:
Human: 我叫小明
AI: 你好小明!

Human: 我叫什么？
AI:
```

模型看到这个提示词，会接着 `AI:` 后面生成回复。`{history}` 来自记忆，`{input}` 是当前用户输入。

#### 3.10.2 五步流程

```python
def invoke(self, input, config=None):
    # 1. 加载记忆变量
    memory_vars = self.memory.load_memory_variables(input)

    # 2. 合并记忆和当前输入
    full_input = {**memory_vars, **input}

    # 3. 格式化提示词
    prompt_text = self.prompt.invoke(full_input)

    # 4. 调用 LLM
    output = self.llm.invoke(prompt_text, config)

    # 5. 保存上下文到记忆
    self.memory.save_context(input, {"output": output})

    return output
```

逐步解析：

1. **加载记忆**：`memory.load_memory_variables(input)` 返回 `{"history": "..."}`；
2. **合并**：`{**memory_vars, **input}` 把历史和当前输入合并为一个字典 `{"history": "...", "input": "..."}`；
3. **格式化**：`prompt.invoke(full_input)` 把模板里的 `{history}` 和 `{input}` 替换为实际值；
4. **调用 LLM**：`llm.invoke(prompt_text)` 生成回复；
5. **保存**：`memory.save_context(input, {"output": output})` 把本轮对话存入记忆。

注意第 5 步保存的是**原始 input**（`{"input": "..."}`）而非合并后的 `full_input`——否则历史会被重复保存。

#### 3.10.3 为什么 ConversationChain 是 Runnable[dict, str]

```python
class ConversationChain(Runnable[dict[str, Any], str]):
```

输入是 `{"input": "..."}` 字典，输出是回复字符串。这使得 `ConversationChain` 可以接入更大的 LCEL 管道：

```python
# 假设有预处理和后处理
full_chain = preprocessor | conversation_chain | postprocessor
```

虽然记忆让 `ConversationChain` 带有状态（每次调用都更新记忆），但它仍然遵循 `Runnable` 接口，可以参与管道组合。

---

## 四、实际应用场景

### 4.1 场景 1：简单多轮对话（Buffer Memory）

最基础的场景——用全量缓冲记忆实现多轮对话：

```python
from mini_langchain.chains import ConversationChain
from mini_langchain.llms import FakeLLM
from mini_langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
chain = ConversationChain(
    llm=FakeLLM(response_func=lambda p: f"收到: {p[-20:]}"),  # 简化回显
    memory=memory,
)

# 第一轮
print(chain.invoke({"input": "我叫小明"}))
# memory.buffer 现在有 2 条消息

# 第二轮：memory 中已有上一轮
print(chain.invoke({"input": "我叫什么？"}))
# 提示词包含 "Human: 我叫小明\nAI: 收到: ..."

# 查看记忆
print(memory.message_count)  # 4 (2 轮 × 2 条)
print(memory.load_memory_variables({}))
# {"history": "Human: 我叫小明\nAI: 收到: ...\nHuman: 我叫什么？\nAI: 收到: ..."}
```

### 4.2 场景 2：长对话用窗口记忆

当对话变长，全量缓冲会消耗过多 Token。用窗口记忆限制历史长度：

```python
from mini_langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(k=2)  # 只保留最近 2 轮
chain = ConversationChain(
    llm=FakeLLM(response_func=lambda p: "回复"),
    memory=memory,
)

# 进行 4 轮对话
chain.invoke({"input": "第1轮"})
chain.invoke({"input": "第2轮"})
chain.invoke({"input": "第3轮"})
chain.invoke({"input": "第4轮"})

# 查看记忆：只有最近 2 轮（第3、4轮）
print(memory.load_memory_variables({}))
# {"history": "Human: 第3轮\nAI: 回复\nHuman: 第4轮\nAI: 回复"}
```

第 1、2 轮的对话被丢弃了——模型"忘记"了最早说过的话，但 Token 消耗有上限。

### 4.3 场景 3：长期记忆用摘要

需要记住用户信息等长期内容时，用摘要记忆：

```python
from mini_langchain.memory import ConversationSummaryMemory

# 用 FakeLLM 模拟摘要生成
def mock_summarize(prompt: str) -> str:
    if "我叫小明" in prompt:
        return "用户名叫小明"
    if "我喜欢猫" in prompt:
        return "用户名叫小明，喜欢猫"
    return "用户正在对话"

llm = FakeLLM(response_func=mock_summarize)
memory = ConversationSummaryMemory(llm=llm)

chain = ConversationChain(llm=llm, memory=memory)

chain.invoke({"input": "我叫小明"})
print(memory.summary)  # "用户名叫小明"

chain.invoke({"input": "我喜欢猫"})
print(memory.summary)  # "用户名叫小明，喜欢猫"
```

摘要记忆把整个对话压缩为一段文本，Token 固定，但每轮多一次 LLM 调用。

### 4.4 场景 4：带初始摘要的记忆

`ConversationSummaryMemory` 支持初始摘要，可以预加载用户信息：

```python
memory = ConversationSummaryMemory(
    llm=llm,
    initial_summary="用户是 Python 开发者，偏好简洁代码，使用 VS Code 编辑器。",
)

chain = ConversationChain(llm=llm, memory=memory)

# 第一轮就"知道"用户信息
chain.invoke({"input": "推荐一个库"})
# 提示词包含 "用户是 Python 开发者，偏好简洁代码..."
# 模型会据此推荐适合的库
```

这相当于给对话一个"先验知识"起点，常用于个性化对话系统。

### 4.5 场景 5：自定义提示词模板

`ConversationChain` 默认模板可能不适合所有场景。可以自定义：

```python
from mini_langchain import PromptTemplate

custom_prompt = PromptTemplate(
    "你是一个友好的助手。以下是之前的对话:\n{history}\n\n"
    "用户现在说: {input}\n请回复:"
)

chain = ConversationChain(
    llm=llm,
    memory=ConversationBufferMemory(),
    prompt=custom_prompt,
)
```

自定义模板必须包含 `{history}` 和 `{input}` 两个占位符，否则格式化会失败。

### 4.6 场景 6：清空记忆

用户想"重新开始"时，清空记忆：

```python
memory = ConversationBufferMemory()
chain = ConversationChain(llm=llm, memory=memory)

chain.invoke({"input": "我叫小明"})
print(memory.message_count)  # 2

# 用户想重新开始
memory.clear()
print(memory.message_count)  # 0

# 现在模型"忘了"之前说过什么
chain.invoke({"input": "我叫什么？"})  # 模型不知道用户叫小明
```

### 4.7 场景 7：切换记忆策略

同一应用在不同阶段可能需要不同策略。由于 `ConversationChain` 接受任何 `BaseMemory`，切换只需改一行：

```python
# 短对话阶段：用 Buffer
memory = ConversationBufferMemory()
chain = ConversationChain(llm=llm, memory=memory)
for _ in range(5):
    chain.invoke({"input": "..."})

# 对话变长：切换为 Window
new_memory = ConversationBufferWindowMemory(k=5)
# 把旧记忆的消息迁移过来
new_memory.buffer = memory.buffer[:]
chain = ConversationChain(llm=llm, memory=new_memory)
```

注意迁移时要把 `buffer` 列表复制过去。这是教学版的一个便利——三种记忆的 `buffer` 结构相同，可以互转。

### 4.8 场景 8：查看记忆内容

调试时需要查看记忆内容：

```python
memory = ConversationBufferMemory()
chain = ConversationChain(llm=llm, memory=memory)

chain.invoke({"input": "你好"})
chain.invoke({"input": "再见"})

# 查看原始消息列表
for msg in memory.buffer:
    print(f"{msg.role}: {msg.content}")
# human: 你好
# ai: ...
# human: 再见
# ai: ...

# 查看格式化历史
print(memory.load_memory_variables({})["history"])

# 查看消息数
print(memory.message_count)  # 4
```

### 4.9 场景 9：窗口记忆的 k 调优

`k` 的选择影响记忆效果和 Token 消耗：

```python
# k=1：只记住上一轮，最省 Token
memory = ConversationBufferWindowMemory(k=1)

# k=5：记住最近 5 轮，常用默认
memory = ConversationBufferWindowMemory(k=5)

# k=20：记住最近 20 轮，较长上下文
memory = ConversationBufferWindowMemory(k=20)
```

经验法则：

- 简单问答：`k=1-3`；
- 日常对话：`k=5-10`；
- 复杂任务：`k=10-20`；
- 超过 20 轮考虑用 Summary。

### 4.10 场景 10：记忆与回调

`ConversationChain` 把 `config` 传给 `llm.invoke`，因此回调仍然有效：

```python
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

manager = CallbackManager([LoggingCallbackHandler()])
chain = ConversationChain(
    llm=FakeLLM(response_func=str.upper),
    memory=ConversationBufferMemory(),
)

chain.invoke({"input": "hello"}, config={"callbacks": manager})
# [回调] LLM开始 | prompts=['以下是对话历史...\nHuman: hello\nAI:']
# [回调] LLM结束 | response=...
```

每次 `chain.invoke` 会触发一次 LLM 回调（摘要记忆会触发两次：一次摘要更新，一次主回复）。

---

## 五、优势与局限

### 5.1 与官方 LangChain 对比

/// comparison | 对比官方实现

| 特性 | 官方 | 教学版 | 说明 |
|------|:----:|:------:|------|
| Buffer Memory | ✅ | ✅ | 全量缓冲 |
| Window Memory | ✅ | ✅ | 滑动窗口 |
| Summary Memory | ✅ | ✅ | LLM 摘要 |
| ConversationChain | ✅ deprecated | ✅ | 带记忆的链 |
| 自定义提示词 | ✅ | ✅ | `prompt` 参数 |
| 初始摘要 | ✅ | ✅ | `initial_summary` |
| VectorStoreRetrieverMemory | ✅ | ❌ | 向量记忆 |
| EntityMemory | ✅ | ❌ | 实体记忆 |
| KnowledgeGraphMemory | ✅ | ❌ | 知识图谱记忆 |
| Token Buffer Memory | ✅ | ❌ | 按 token 数截断 |
| 持久化（save/load） | ✅ | ❌ | 保存到文件/数据库 |
| 多变量记忆 | ✅ | ❌ | 只提供 `history` |
| 异步支持 | ✅ | ❌ | 同步 only |

教学版实现三种最核心策略，覆盖"全量/窗口/摘要"的取舍三角。

///

### 5.2 教学版的优势

1. **三种策略覆盖核心取舍**：Buffer（全量）、Window（窗口）、Summary（摘要）是三种最基本的策略，理解它们就能理解所有记忆变体；
2. **实现简洁**：每个类不到 100 行，易于阅读和理解；
3. **接口一致**：三种记忆互换只需改一行，上层代码不变；
4. **`ConversationChain` 清晰展示集成**：五步流程一目了然，是学习记忆集成的最佳示例；
5. **`FakeLLM` 友好**：所有示例可以用 `FakeLLM` 演示，无需真实 API。

### 5.3 教学版的局限

1. **无持久化**：记忆只在内存中，进程退出就丢失。生产需要保存到数据库；
2. **无向量记忆**：不能基于语义相似度检索相关历史，只支持顺序访问；
3. **无实体记忆**：不能提取和记住特定实体（如用户姓名、偏好）；
4. **无 Token 计数**：不能按 Token 数截断，只能按轮数；
5. **单变量**：只提供 `history` 变量，不能同时提供 `history` 和 `user_profile` 等；
6. **无异步**：`ConversationChain.invoke` 是同步的，摘要记忆的 LLM 调用也是同步的；
7. **Window 不主动截断**：`buffer` 持续增长，长对话下内存占用增加。

### 5.4 何时应该升级到官方版

- 需要持久化记忆 → 官方版 `save` / `load`；
- 需要语义检索历史 → 官方版 `VectorStoreRetrieverMemory`；
- 需要记住实体 → 官方版 `EntityMemory`；
- 需要 Token 级控制 → 官方版 `ConversationTokenBufferMemory`；
- 需要异步 → 官方版异步支持；
- 生产环境 → 官方版（`ConversationChain` 已 deprecated，推荐用 LCEL + memory）。

---

## 六、延伸思考

### 6.1 Token 管理的三个层次

<details>
<summary>展开详细分析</summary>

Token 消耗是记忆系统的核心约束。三个层次的 Token 管理：

1. **轮数控制**（Window Memory）：限制保留的轮数，间接限制 Token。简单但不够精确——一轮对话可能 10 token 也可能 1000 token；
2. **Token 控制**（Token Buffer Memory）：直接限制保留的 Token 数。更精确但需要 Token 计数器；
3. **语义压缩**（Summary Memory）：用 LLM 压缩历史，Token 固定但信息有损。最灵活但成本最高。

教学版实现了第 1 和第 3 层，第 2 层（Token Buffer）需要 Token 计数器，教学版未实现。

生产中常组合使用：Window + Summary（窗口内全量，窗口外摘要），或 Token + Summary（Token 内全量，超出部分摘要）。

</details>

### 6.2 持久化的设计考量

<details>
<summary>展开详细分析</summary>

教学版记忆只在内存中，进程退出就丢失。生产中需要持久化：

**Buffer/Window 持久化**：直接序列化 `buffer` 列表：

```python
import json

# 保存
data = [{"role": m.role, "content": m.content} for m in memory.buffer]
with open("memory.json", "w") as f:
    json.dump(data, f)

# 加载
with open("memory.json") as f:
    data = json.load(f)
memory.buffer = [ChatMessage(**d) for d in data]
```

**Summary 持久化**：只保存摘要字符串：

```python
with open("summary.txt", "w") as f:
    f.write(memory.summary)
```

生产中通常存到数据库（Redis、PostgreSQL），按用户 ID 或会话 ID 索引。

</details>

### 6.3 为什么 ConversationChain 在官方版被 deprecated

<details>
<summary>展开详细分析</summary>

官方 LangChain 把 `ConversationChain` 标记为 deprecated，推荐用 LCEL 手动组合：

```python
# 官方推荐写法
from langchain_core.runnables import RunnableLambda

def load_history(inputs):
    history = memory.load_memory_variables(inputs)["history"]
    return {"history": history, **inputs}

chain = (
    RunnableLambda(load_history)
    | prompt
    | llm
    | RunnableLambda(lambda output: (memory.save_context(...), output)[1])
)
```

原因：

1. **灵活性**：LCEL 组合更灵活，可以插入任意步骤；
2. **显式性**：记忆的加载和保存显式写在管道里，而非藏在 `ConversationChain` 内部；
3. **统一性**：所有链都用 LCEL 表达，不需要特殊的 `ConversationChain` 类。

教学版保留 `ConversationChain` 是因为它的五步流程清晰展示了记忆的工作机制——对教学而言，显式的类比 LCEL lambda 更易理解。

</details>

### 6.4 摘要记忆的递归风险

<details>
<summary>展开详细分析</summary>

`ConversationSummaryMemory.save_context` 调用 LLM 更新摘要。如果这个 LLM 本身又用了记忆，会形成递归：

```python
# 危险：摘要记忆的 LLM 又用了记忆
inner_memory = ConversationBufferMemory()
inner_llm = ConversationChain(llm=real_llm, memory=inner_memory)  # 带记忆的 LLM

# 摘要记忆用带记忆的 LLM → 递归
summary_memory = ConversationSummaryMemory(llm=inner_llm)  # 不要这样做
```

这会导致摘要更新时触发内层记忆的加载和保存，行为难以预测。

正确做法：摘要记忆的 LLM 应该是**无记忆的纯 LLM**：

```python
# 正确：摘要记忆用纯 LLM
summary_memory = ConversationSummaryMemory(llm=real_llm)  # real_llm 是 BaseLLM，不是 ConversationChain
```

</details>

### 6.5 三种策略各适合什么场景

<details>
<summary>展开详细分析</summary>

- **Buffer**：短对话（< 10 轮）、测试、教学。简单但不 scalable；
- **Window**：中等对话、聊天机器人、不需要长期记忆。最常用的平衡选择；
- **Summary**：长对话、客服系统、需要记住用户信息。token 固定但每轮多一次 LLM 调用。

实际生产中常组合使用：Window + Summary（窗口内全量，窗口外摘要）。

选择决策树：

```
对话轮数 < 10?
  └─ 是 → Buffer Memory
  └─ 否 → 需要长期记忆?
       └─ 是 → Summary Memory
       └─ 否 → Window Memory (k=5-10)
```

</details>

### 6.6 面试题

<details>
<summary>Q1: 为什么 Memory 用 load/save 而不是直接维护一个 history 字符串？</summary>

三个理由：
1. **策略可切换**：`load` 和 `save` 是抽象接口，不同策略（Buffer/Window/Summary）实现不同，上层代码不变；
2. **结构化**：内部用 `list[ChatMessage]` 而非字符串，保留消息结构，便于窗口切片、角色识别；
3. **可扩展**：可以给 `save` 加副作用（如摘要记忆调 LLM），而纯字符串维护做不到。

</details>

<details>
<summary>Q2: Window Memory 为什么保存时不截断，加载时才截断？</summary>

两个理由：
1. **保留完整历史**：如果后续想调整 k，完整历史还在，不需要重新对话；
2. **简化实现**：截断逻辑集中在一处，避免 save 和 load 的截断不一致。

代价是内存占用持续增长。生产中可以考虑在 save 后异步截断，或用环形缓冲区。

</details>

<details>
<summary>Q3: Summary Memory 的 save_context 为什么要调用 LLM？</summary>

因为摘要需要"理解"对话内容才能压缩。这不是简单的字符串拼接，而是语义压缩——只有 LLM 能做到。

代价是每次 save 多一次 LLM 调用（成本和延迟）。这是 Summary Memory 相对 Buffer/Window 的根本权衡：用额外 LLM 调用换取固定 Token 消耗。

</details>

<details>
<summary>Q4: _extract_text 为什么尝试那么多键名？</summary>

因为 Memory 的输入来自不同的上游链，键名不统一：
- `ConversationChain` 用 `{"input": ...}`；
- QA 链可能用 `{"question": ...}`；
- 自定义链可能用 `{"query": ...}`。

`_extract_text` 尝试常见键名，让 Memory 能适配各种上游。这是"**宽容接口**"的设计——接受多种输入格式，降低集成成本。

</details>

<details>
<summary>Q5: ConversationChain 为什么是 Runnable[dict, str] 而非 Runnable[str, str]？</summary>

输入是 `{"input": "..."}` 字典而非裸字符串，原因：
1. **与 Memory 接口一致**：`save_context` 接收字典，`load_memory_variables` 返回字典；
2. **可扩展**：未来可以加 `{"input": "...", "user_id": "..."}` 等额外字段；
3. **与 LCEL 一致**：管道中 dict 输入是常见模式（PromptTemplate 也是 dict 输入）。

输出是 str 而非 dict，因为下游通常只需要回复文本。

</details>

### 6.7 练习题

<details>
<summary>练习 1：实现 Token Buffer Memory</summary>

**题目**：实现按 Token 数截断的记忆，保留最近不超过 `max_tokens` 的历史。

**参考答案**：

```python
class ConversationTokenBufferMemory(BaseMemory):
    def __init__(self, max_tokens: int = 1000, memory_key: str = "history"):
        self.max_tokens = max_tokens
        self.memory_key = memory_key
        self.buffer: list[ChatMessage] = []

    def _count_tokens(self, text: str) -> int:
        return len(text) // 4  # 粗略估算：4 字符 ≈ 1 token

    def load_memory_variables(self, inputs):
        # 从后往前累加，直到超出 max_tokens
        result = []
        total = 0
        for msg in reversed(self.buffer):
            tokens = self._count_tokens(str(msg))
            if total + tokens > self.max_tokens:
                break
            result.insert(0, msg)
            total += tokens
        return {self.memory_key: "\n".join(str(m) for m in result)}

    def save_context(self, inputs, outputs):
        human_text = ConversationBufferMemory._extract_text(inputs)
        ai_text = ConversationBufferMemory._extract_text(outputs)
        self.buffer.append(ChatMessage(role="human", content=human_text))
        self.buffer.append(ChatMessage(role="ai", content=ai_text))

    def clear(self):
        self.buffer = []
```

</details>

<details>
<summary>练习 2：实现组合记忆（Window + Summary）</summary>

**参考答案**：

```python
class CombinedMemory(BaseMemory):
    """窗口内全量，窗口外摘要。"""
    def __init__(self, llm, k=5):
        self.window = ConversationBufferWindowMemory(k=k)
        self.summary = ConversationSummaryMemory(llm=llm)

    @property
    def memory_variables(self):
        return ["history"]

    def load_memory_variables(self, inputs):
        window_history = self.window.load_memory_variables(inputs)["history"]
        summary = self.summary.load_memory_variables(inputs)["history"]
        return {"history": f"摘要: {summary}\n最近对话:\n{window_history}"}

    def save_context(self, inputs, outputs):
        self.window.save_context(inputs, outputs)
        self.summary.save_context(inputs, outputs)

    def clear(self):
        self.window.clear()
        self.summary.clear()
```

</details>

<details>
<summary>练习 3：实现持久化 Buffer Memory</summary>

**参考答案**：

```python
import json

class PersistentBufferMemory(ConversationBufferMemory):
    def __init__(self, filepath="memory.json", memory_key="history"):
        super().__init__(memory_key)
        self.filepath = filepath
        self._load()

    def _load(self):
        try:
            with open(self.filepath) as f:
                data = json.load(f)
            from mini_langchain.prompts.chat import ChatMessage
            self.buffer = [ChatMessage(**d) for d in data]
        except FileNotFoundError:
            pass

    def _save(self):
        data = [{"role": m.role, "content": m.content} for m in self.buffer]
        with open(self.filepath, "w") as f:
            json.dump(data, f, ensure_ascii=False)

    def save_context(self, inputs, outputs):
        super().save_context(inputs, outputs)
        self._save()
```

</details>

---

## 七、最佳实践

### 7.1 策略选择决策表

| 对话轮数 | 需要长期记忆 | Token 敏感 | 推荐策略 |
|:--------:|:----------:|:---------:|----------|
| < 10 | 否 | 否 | Buffer |
| < 10 | 是 | 否 | Summary |
| 10-50 | 否 | 否 | Window (k=5-10) |
| 10-50 | 是 | 否 | Summary |
| > 50 | 否 | 是 | Window (k=3-5) |
| > 50 | 是 | 是 | Window + Summary 组合 |

### 7.2 k 值选择指南

- `k=1`：只记住上一轮，最省 Token，适合简单问答；
- `k=3`：记住最近 3 轮，适合多轮任务；
- `k=5`：常用默认值，平衡记忆和 Token；
- `k=10`：较长上下文，适合复杂讨论；
- `k>20`：考虑用 Summary，Window 的 Token 消耗可能过高。

### 7.3 摘要模板设计

`SUMMARY_PROMPT` 的设计影响摘要质量。好的摘要模板应当：

1. **明确任务**：告诉 LLM "生成更新的摘要"；
2. **保留关键信息**：用户姓名、偏好、任务目标、已达成结论；
3. **控制长度**：摘要应当比原始对话短得多；
4. **增量更新**：基于当前摘要 + 新对话，而非重新摘要全部。

```python
# 更精细的摘要模板
SUMMARY_PROMPT = PromptTemplate(
    "你是对话摘要助手。请维护一个简洁的对话摘要，保留：\n"
    "1. 用户的个人信息（姓名、偏好、目标）\n"
    "2. 已讨论的关键话题和结论\n"
    "3. 待办事项或未解决问题\n\n"
    "当前摘要: {summary}\n"
    "新对话:\n"
    "Human: {input}\n"
    "AI: {output}\n\n"
    "更新后的摘要（不超过 200 字）:"
)
```

### 7.4 记忆与多用户

教学版记忆是单用户的（一个 `buffer` 对应一个对话）。多用户场景需要按用户 ID 隔离：

```python
# 简单的多用户记忆管理
class MultiUserMemory:
    def __init__(self):
        self.memories: dict[str, ConversationBufferMemory] = {}

    def get(self, user_id: str) -> ConversationBufferMemory:
        if user_id not in self.memories:
            self.memories[user_id] = ConversationBufferMemory()
        return self.memories[user_id]

# 使用
manager = MultiUserMemory()
memory = manager.get("user_123")  # 获取该用户的记忆
chain = ConversationChain(llm=llm, memory=memory)
```

生产中通常用 Redis 等外部存储，按 `user_id` 索引记忆。

### 7.5 记忆的测试

记忆应当被单元测试覆盖：

```python
def test_buffer_memory():
    memory = ConversationBufferMemory()
    memory.save_context({"input": "你好"}, {"output": "你好!"})
    memory.save_context({"input": "再见"}, {"output": "再见!"})

    history = memory.load_memory_variables({})["history"]
    assert "Human: 你好" in history
    assert "AI: 你好!" in history
    assert memory.message_count == 4

def test_window_memory():
    memory = ConversationBufferWindowMemory(k=1)
    memory.save_context({"input": "第1轮"}, {"output": "回复1"})
    memory.save_context({"input": "第2轮"}, {"output": "回复2"})

    history = memory.load_memory_variables({})["history"]
    assert "第1轮" not in history  # 被丢弃
    assert "第2轮" in history
```

测试要点：保存后能加载、窗口正确截断、清空后为空。

### 7.6 监控记忆状态

生产中监控记忆状态很重要：

```python
# 监控指标
print(f"消息数: {memory.message_count}")
print(f"历史长度: {len(memory.load_memory_variables({})['history'])} 字符")

# 对于摘要记忆
if hasattr(memory, 'summary'):
    print(f"摘要长度: {len(memory.summary)} 字符")
    print(f"摘要预览: {memory.summary[:100]}...")
```

当记忆增长过快或摘要质量下降时，需要 alert。

### 7.7 避免记忆泄漏

注意不要让记忆无限增长：

- **Buffer**：长对话下 Token 爆炸，必须切换策略；
- **Window**：`buffer` 列表持续增长（教学版不主动截断），长对话下内存占用增加；
- **Summary**：摘要本身可能越来越长，需要在模板里限制长度。

生产中应当定期清理或归档旧记忆。

---

## 八、总结

记忆机制是让无状态 LLM "记住"上下文的关键。Mini-LangChain 实现了三种最核心的策略，覆盖了"信息完整性 vs Token 消耗"的取舍三角。

核心要点回顾：

1. **LLM 无状态**：每次调用独立，记忆在调用间维护上下文；
2. **BaseMemory 接口**：`load_memory_variables`（加载）+ `save_context`（保存）+ `clear`（清空），三种策略实现同一接口；
3. **Buffer Memory**：全量保存，Token 线性增长，信息 100% 保留，适合短对话；
4. **Window Memory**：只保留最近 k 轮，Token 有上限，丢失早期对话，适合中等对话；
5. **Summary Memory**：LLM 压缩为摘要，Token 固定，信息有损，每轮多一次 LLM 调用，适合长对话；
6. **ConversationChain**：编排五步流程（加载记忆 → 合并 → 格式化 → 调用 LLM → 保存），是记忆集成的清晰示例；
7. **策略可切换**：三种记忆实现同一接口，切换只需改一行，上层代码不变；
8. **教学版取舍**：实现三种核心策略，牺牲了持久化、向量记忆、实体记忆等高级能力，但清晰展示了记忆的本质。

理解了记忆机制，你就理解了对话系统的核心模式——所有聊天机器人、客服系统、AI 助手都依赖某种形式的记忆。下一章我们将看到如何让模型接入私有知识，进一步扩展它的能力。

---

/// note | 下一步
前往 [第五章 · 检索与 RAG](05_rag.md) 了解如何让模型接入私有知识。
///
