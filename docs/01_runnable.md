# 1.1 Runnable 与 LCEL

> LangChain 表达式语言的核心抽象——理解了 Runnable，就理解了现代 LangChain 的灵魂。

---

## 一、设计动机

### 1.1 问题：类爆炸

在 Runnable 出现之前（LangChain v0.0.x ~ v0.1.x），每种组合方式都需要一个专门的 Chain 子类：

```
LLMChain                      # Prompt + LLM
SequentialChain               # 多个 Chain 顺序执行
RouterChain                   # 根据输入选择不同 Chain
TransformChain                # 自定义变换
RetrievalQA                   # 检索 + LLM
ConversationalRetrievalQA     # 记忆 + 检索 + LLM
ConversationalChain           # 记忆 + LLM
MultiRouteChain               # 多路由
MultiPromptChain              # 多提示词
LLMRouterChain                # LLM 决定路由
EmbeddingRouterChain          # 嵌入决定路由
CustomChain                   # 用户自定义
...
```

每新增一种组合模式，就要写一个新类。这导致了**类爆炸**——官方 LangChain 有超过 50 种 Chain 子类。这种设计带来三个严重问题：

1. **学习曲线陡峭**：用户必须记住每种 Chain 的构造参数、执行语义、适用场景
2. **组合不灵活**：想把 `RetrievalQA` 嵌入 `SequentialChain` 中？需要手动适配
3. **维护成本高**：每个 Chain 子类都要单独处理回调、内存、错误、异步

### 1.2 洞察：万物皆 `input → output`

LangChain 团队意识到一个关键事实：**所有组件本质上都是 `input → output` 的函数**。

| 组件 | 输入 | 输出 | 语义 |
|------|------|------|------|
| PromptTemplate | `dict`（变量） | `str`（提示词） | 模板插值 |
| LLM | `str`（提示词） | `str`（回复） | 模型生成 |
| OutputParser | `str`（文本） | `Any`（结构化） | 文本解析 |
| Retriever | `str`（查询） | `list[Document]` | 知识检索 |
| Tool | `str`（参数） | `str`（结果） | 工具调用 |
| Memory | `str`（输入） | `dict`（历史） | 上下文加载 |
| Embeddings | `str`（文本） | `list[float]` | 向量嵌入 |

既然所有组件都是 `input → output`，就能用**一种统一的接口**和**一种组合方式**（管道）表达所有编排。这是函数式编程中"函数是一等公民"思想在 LLM 框架中的体现。

### 1.3 解决方案：Runnable + LCEL

```python
# 以前：每种组合一个类
chain = LLMChain(llm=llm, prompt=prompt, output_parser=parser)
qa = RetrievalQA(retriever=retriever, llm=llm, prompt=prompt)
conv = ConversationalRetrievalQA(retriever=retriever, llm=llm, memory=memory)

# 现在：全是 Runnable，用 | 组合
chain = prompt | llm | parser
qa = retriever | prompt | llm
conv = {"context": retriever, "question": passthrough, "history": memory} | prompt | llm
```

这就是 **LCEL（LangChain Expression Language）** 的核心思想。它带来的好处是：

- **统一接口**：所有组件都是 `Runnable[Input, Output]`
- **统一组合**：`|` 运算符表达所有编排
- **自动异步**：实现 `invoke` 自动获得 `ainvoke`
- **类型追踪**：泛型让类型检查器能验证管道类型匹配

### 1.4 从函数到 Runnable 的演化

```mermaid
graph LR
    A["纯函数<br/>f(x) → y"] --> B["类型化函数<br/>f: A → B"]
    B --> C["带配置的函数<br/>f(x, config) → y"]
    C --> D["异步感知函数<br/>invoke + ainvoke"]
    D --> E["可组合函数<br/>+ __or__ 管道"]
    E --> F["Runnable[Input, Output]"]

    style A fill:#e8f5e9
    style F fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

这个演化过程本质上是给"函数"逐步添加能力：

1. **纯函数**：最简单的 `f(x) → y`
2. **类型化**：用泛型标注输入输出类型 `f: A → B`
3. **带配置**：支持运行时配置 `f(x, config) → y`（用于回调、超时等）
4. **异步感知**：同时提供同步和异步实现
5. **可组合**：重载 `|` 运算符，让函数能像 Unix 管道一样串联
6. **Runnable**：以上所有能力的整合

### 1.5 设计动机总结

```mermaid
graph TB
    P["问题：类爆炸<br/>50+ Chain 子类"] --> I["洞察：万物皆 input→output"]
    I --> S["方案：Runnable + LCEL"]
    S --> B1["统一接口 invoke/ainvoke"]
    S --> B2["统一组合 | 运算符"]
    S --> B3["自动异步包装"]
    S --> B4["类型安全 Generic"]
    S --> B5["自动函数包装 RunnableLambda"]

    style P fill:#ffebee,stroke:#c62828
    style I fill:#fff3e0,stroke:#e65100
    style S fill:#e8f5e9,stroke:#2e7d32
```

---

## 二、架构设计

### 2.1 Runnable 泛型类

`Runnable` 是一个泛型类，使用 `Generic[Input, Output]` 参数化：

```python
from typing import Generic, TypeVar

Input = TypeVar("Input")
Output = TypeVar("Output")

class Runnable(Generic[Input, Output]):
    """所有组件的统一接口。"""
    ...
```

这让类型检查器能追踪数据流。例如：

- `PromptTemplate` 是 `Runnable[dict, str]`：输入字典，输出字符串
- `BaseLLM` 是 `Runnable[str, str]`：输入字符串，输出字符串
- `StrOutputParser` 是 `Runnable[str, str]`：输入字符串，输出字符串
- `Retriever` 是 `Runnable[str, list[Document]]`：输入查询，输出文档列表

当用 `|` 组合时，类型检查器能验证前一步的输出类型与后一步的输入类型是否匹配：

```python
prompt: Runnable[dict, str]
llm:    Runnable[str, str]
parser: Runnable[str, Any]

chain = prompt | llm | parser  # Runnable[dict, Any] ✓
# prompt 输出 str，llm 输入 str ✓
# llm 输出 str，parser 输入 str ✓
```

### 2.2 方法清单

`Runnable` 基类定义了以下方法：

| 方法 | 签名 | 说明 | 子类是否需实现 |
|------|------|------|:--------------:|
| `invoke` | `(input, config) → Output` | 同步执行 | **必须** |
| `ainvoke` | `(input, config) → Output` | 异步执行 | 可选（默认包装同步） |
| `__or__` | `(other) → RunnableSequence` | 管道运算符 `a \| b` | 不需 |
| `__ror__` | `(other) → RunnableSequence` | 反向管道 `non-runnable \| a` | 不需 |
| `pipe` | `(*others) → RunnableSequence` | 链式方法 `a.pipe(b, c)` | 不需 |
| `__repr__` | `→ str` | 字符串表示 | 可选 |

### 2.3 类层次图

```mermaid
graph TB
    R["Runnable[Input, Output]<br/>── 地基 ──<br/>invoke / ainvoke / __or__"]

    RS["RunnableSequence<br/>a | b | c"]
    RP["RunnableParallel<br/>{k1: a, k2: b}"]
    RL["RunnableLambda<br/>任意函数 → Runnable"]
    RPT["RunnablePassthrough<br/>原样返回"]

    PT["PromptTemplate<br/>Runnable[dict, str]"]
    LLM["BaseLLM<br/>Runnable[str, str]"]
    OP["BaseOutputParser<br/>Runnable[str, Any]"]
    TOOL["BaseTool<br/>Runnable[str, str]"]
    MEM["BaseMemory<br/>Runnable[str, dict]"]
    RET["Retriever<br/>Runnable[str, list]"]
    EMB["Embeddings<br/>Runnable[str, list]"]

    R --> RS
    R --> RP
    R --> RL
    R --> RPT
    R --> PT
    R --> LLM
    R --> OP
    R --> TOOL
    R --> MEM
    R --> RET
    R --> EMB

    style R fill:#e1f5fe,stroke:#01579b,stroke-width:3px
    style RS fill:#fff3e0,stroke:#e65100
    style RP fill:#fff3e0,stroke:#e65100
    style RL fill:#fff3e0,stroke:#e65100
    style RPT fill:#fff3e0,stroke:#e65100
```

### 2.4 类型安全设计

`Runnable` 的泛型设计让类型检查器（mypy、pyright）能进行静态类型验证：

```python
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

prompt = PromptTemplate("讲一个关于{topic}的笑话")  # Runnable[dict, str]
llm = FakeLLM()                                    # Runnable[str, str]
parser = StrOutputParser()                         # Runnable[str, str]

# 类型检查器能推断出：
chain = prompt | llm | parser
# chain: Runnable[dict, str]
# 所以 chain.invoke({"topic": "猫"}) 返回 str
```

/// warning | 教学版的类型局限
教学版为了简洁，组合运算符的返回类型标注为 `Runnable[Any, Any]`，丢失了精确的类型追踪。官方版用 `@overload` 装饰器为不同输入类型提供精确返回类型。这是教学版刻意简化的部分。
///

### 2.5 执行流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as chain = prompt | llm | parser
    participant S as RunnableSequence
    participant P as PromptTemplate
    participant L as LLM
    participant O as OutputParser

    U->>C: chain.invoke({"topic": "猫"})
    C->>S: invoke(input)
    S->>P: invoke({"topic": "猫"})
    P-->>S: "讲一个关于猫的笑话"
    S->>L: invoke("讲一个关于猫的笑话")
    L-->>S: "为什么猫不玩扑克？因为它们会掀牌！"
    S->>O: invoke("为什么猫不玩扑克？...")
    O-->>S: "为什么猫不玩扑克？因为它们会掀牌！"
    S-->>U: "为什么猫不玩扑克？因为它们会掀牌！"
```

### 2.6 异步执行流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as chain = prompt | llm | parser
    participant S as RunnableSequence
    participant P as PromptTemplate
    participant L as LLM
    participant O as OutputParser

    U->>C: await chain.ainvoke({"topic": "猫"})
    C->>S: ainvoke(input)
    S->>P: ainvoke({"topic": "猫"})
    P-->>S: "讲一个关于猫的笑话"
    S->>L: ainvoke("讲一个关于猫的笑话")
    Note over L: 真正异步 HTTP 请求<br/>不阻塞事件循环
    L-->>S: "为什么猫不玩扑克？..."
    S->>O: ainvoke("为什么猫不玩扑克？...")
    O-->>S: "为什么猫不玩扑克？..."
    S-->>U: "为什么猫不玩扑克？..."
```

### 2.7 数据流类型变化

```mermaid
graph LR
    A["dict<br/>{'topic': '猫'}"] -->|PromptTemplate| B["str<br/>'讲一个关于猫的笑话'"]
    B -->|LLM| C["str<br/>'为什么猫不玩扑克？...'"]
    C -->|OutputParser| D["str<br/>'为什么猫不玩扑克？...'"]

    style A fill:#e8f5e9
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#e1f5fe
```

---

## 三、关键源码解析

### 3.1 Runnable 基类完整源码

???+ abstract "src/mini_langchain/schema/runnable.py"
    ```python
    """Runnable —— LCEL 的核心抽象。

    这是整个框架的地基。所有组件（Prompt、LLM、Chain、Tool、Parser...）
    都继承 Runnable，因此都能用 ``|`` 运算符自由组合。
    """

    from __future__ import annotations

    import asyncio
    from typing import TYPE_CHECKING, Any, Generic, TypeVar

    # 类型变量：Input 是输入类型，Output 是输出类型
    Input = TypeVar("Input")
    Output = TypeVar("Output")

    # 运行配置：目前仅支持 {"callbacks": CallbackManager | handler | list}
    RunnableConfig = dict[str, Any]


    class Runnable(Generic[Input, Output]):
        """所有组件的统一接口。"""

        def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
            """同步执行：接收输入，返回输出。"""
            raise NotImplementedError(f"{type(self).__name__} 未实现 invoke 方法")

        async def ainvoke(
            self,
            input: Input,
            config: RunnableConfig | None = None,
        ) -> Output:
            """异步执行：用 asyncio.to_thread 在线程池中运行同步 invoke。"""
            return await asyncio.to_thread(self.invoke, input, config)

        def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
            """管道运算符：self | other → RunnableSequence。"""
            from mini_langchain.schema.runnable_lambda import RunnableLambda
            from mini_langchain.schema.runnable_sequence import RunnableSequence

            if not isinstance(other, Runnable):
                other = RunnableLambda(other)
            return RunnableSequence(self, other)

        def __ror__(self, other: Any) -> Runnable[Any, Any]:
            """反向管道：other | self（允许非 Runnable 在左侧）。"""
            from mini_langchain.schema.runnable_lambda import RunnableLambda
            from mini_langchain.schema.runnable_sequence import RunnableSequence

            if isinstance(other, Runnable):
                return RunnableSequence(other, self)
            if isinstance(other, dict):
                from mini_langchain.schema.runnable_parallel import RunnableParallel
                return RunnableSequence(RunnableParallel(other), self)
            return RunnableSequence(RunnableLambda(other), self)

        def pipe(self, *others: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
            """链式方法：self.pipe(a, b, c) 等价于 self | a | b | c。"""
            result: Runnable[Any, Any] = self
            for other in others:
                result = result | other
            return result

        def __repr__(self) -> str:
            return f"{type(self).__name__}()"
    ```

### 3.2 invoke 方法逐行解析

```python
def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
    raise NotImplementedError(f"{type(self).__name__} 未实现 invoke 方法")
```

**逐行讲解**：

1. **`def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:`**
   - `input: Input` — 泛型类型参数，子类实例化时确定具体类型
   - `config: RunnableConfig | None = None` — 运行配置，可选参数
   - `-> Output` — 返回类型也是泛型

2. **`raise NotImplementedError(...)`**
   - 这是抽象方法模式的 Pythonic 实现
   - 不用 `abc.ABC` 是因为 Runnable 的子类不一定都需要实现 `invoke`（如 `RunnablePassthrough` 有默认实现）
   - 错误消息包含类名，方便调试

/// note | 为什么不用 ABC？
Python 的 `abc.ABC` + `@abstractmethod` 会强制子类实现抽象方法，否则无法实例化。但 Runnable 的设计中，有些子类（如 `RunnablePassthrough`）可以直接实现 `invoke`，而有些组合类（如 `RunnableSequence`）也实现 `invoke`。用 `NotImplementedError` 更灵活，且错误消息更友好。
///

### 3.3 ainvoke 方法逐行解析

```python
async def ainvoke(
    self,
    input: Input,
    config: RunnableConfig | None = None,
) -> Output:
    return await asyncio.to_thread(self.invoke, input, config)
```

**逐行讲解**：

1. **`async def ainvoke(...)`** — 声明为协程函数，调用时必须 `await`

2. **`asyncio.to_thread(self.invoke, input, config)`**
   - Python 3.9+ 引入的函数，在线程池中运行同步函数
   - 返回一个协程，`await` 后得到结果
   - 这是"同步转异步"的桥梁

3. **默认实现的设计精妙之处**：
   - 子类只需实现同步 `invoke`，自动获得异步 `ainvoke`
   - 需要真正异步的子类（如 `ChatOpenAI` 用 `httpx.AsyncClient`）可重写 `ainvoke`
   - 这是**模板方法模式**的变体：基类提供默认实现，子类按需重写

```mermaid
graph TB
    A["子类实现 invoke"] --> B{"是否需要真正异步？"}
    B -->|否| C["使用默认 ainvoke<br/>asyncio.to_thread 包装"]
    B -->|是| D["重写 ainvoke<br/>用原生 async HTTP"]
    C --> E["自动获得异步能力"]
    D --> F["真正异步，不阻塞事件循环"]

    style A fill:#e8f5e9
    style E fill:#e1f5fe
    style F fill:#e1f5fe
```

### 3.4 __or__ 方法逐行解析

```python
def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
    from mini_langchain.schema.runnable_lambda import RunnableLambda
    from mini_langchain.schema.runnable_sequence import RunnableSequence

    if not isinstance(other, Runnable):
        other = RunnableLambda(other)
    return RunnableSequence(self, other)
```

**逐行讲解**：

1. **`def __or__(self, other)`** — 重载 `|` 运算符，当执行 `self | other` 时调用

2. **延迟导入**：
   ```python
   from mini_langchain.schema.runnable_lambda import RunnableLambda
   from mini_langchain.schema.runnable_sequence import RunnableSequence
   ```
   - 为什么不在模块顶层导入？因为存在**循环依赖**：
     - `runnable.py` 需要 `RunnableSequence`（用于 `__or__` 返回值）
     - `runnable_sequence.py` 需要 `Runnable`（用于继承）
   - 延迟导入在方法调用时才执行，此时所有模块已加载完毕
   - 这是 Python 处理循环依赖的标准技巧

3. **自动包装**：
   ```python
   if not isinstance(other, Runnable):
       other = RunnableLambda(other)
   ```
   - 如果 `other` 不是 `Runnable`（如 `str.upper` 函数），自动用 `RunnableLambda` 包装
   - 这让 `llm | str.upper` 也能工作，`str.upper` 被包装为 `RunnableLambda(str.upper)`

4. **返回 RunnableSequence**：
   ```python
   return RunnableSequence(self, other)
   ```
   - 创建并返回一个新的 `RunnableSequence`，持有两个步骤

### 3.5 __ror__ 方法逐行解析

```python
def __ror__(self, other: Any) -> Runnable[Any, Any]:
    from mini_langchain.schema.runnable_lambda import RunnableLambda
    from mini_langchain.schema.runnable_sequence import RunnableSequence

    if isinstance(other, Runnable):
        return RunnableSequence(other, self)
    if isinstance(other, dict):
        from mini_langchain.schema.runnable_parallel import RunnableParallel
        return RunnableSequence(RunnableParallel(other), self)
    return RunnableSequence(RunnableLambda(other), self)
```

**逐行讲解**：

`__ror__` 是反向管道运算符，当 `other | self` 中 `other` 没有 `__or__` 时调用。

1. **`other` 是 `Runnable`**：直接组成 `RunnableSequence(other, self)`

2. **`other` 是 `dict`**：这是 `dict | Runnable` 语法糖的关键
   ```python
   {"context": retriever, "question": passthrough} | prompt | llm
   ```
   - Python 先尝试 `dict.__or__(prompt)`，但 dict 的 `|` 是 merge 语义，且类型不匹配
   - 回退到 `prompt.__ror__(dict)`
   - 我们将 dict 包装为 `RunnableParallel`，实现并行分支

3. **其他类型**：用 `RunnableLambda` 包装，如 `"固定文本" | llm`

### 3.6 pipe 方法逐行解析

```python
def pipe(self, *others: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
    result: Runnable[Any, Any] = self
    for other in others:
        result = result | other
    return result
```

**逐行讲解**：

`pipe` 是 `|` 运算符的链式方法版本，适合在不支持运算符重载的环境中使用（如某些模板引擎）。

- `self.pipe(a, b, c)` 等价于 `self | a | b | c`
- 实现简单：从 `self` 开始，依次用 `|` 追加每个 `other`
- 由于 `RunnableSequence.__or__` 有展平优化，最终结果是单个 `RunnableSequence`

### 3.7 RunnableSequence 完整源码

???+ abstract "src/mini_langchain/schema/runnable_sequence.py"
    ```python
    """RunnableSequence —— LCEL 顺序组合的核心实现。"""

    from __future__ import annotations
    from typing import Any, Generic, TypeVar
    from mini_langchain.schema.runnable import Runnable, RunnableConfig

    Input = TypeVar("Input")
    Output = TypeVar("Output")


    class RunnableSequence(Runnable[Input, Output], Generic[Input, Output]):
        """顺序组合：first | second | ... | last。"""

        def __init__(self, *steps: Runnable[Any, Any]) -> None:
            if len(steps) < 2:
                raise ValueError("RunnableSequence 至少需要 2 个步骤")
            self.steps: tuple[Runnable[Any, Any], ...] = steps

        def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
            result: Any = input
            for step in self.steps:
                result = step.invoke(result, config)
            return result

        async def ainvoke(
            self,
            input: Input,
            config: RunnableConfig | None = None,
        ) -> Output:
            result: Any = input
            for step in self.steps:
                result = await step.ainvoke(result, config)
            return result

        def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
            from mini_langchain.schema.runnable_lambda import RunnableLambda
            if not isinstance(other, Runnable):
                other = RunnableLambda(other)
            return RunnableSequence(*self.steps, other)

        def __repr__(self) -> str:
            parts = [repr(step) for step in self.steps]
            return " | ".join(parts)
    ```

### 3.8 invoke 逐行解析（RunnableSequence）

```python
def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
    result: Any = input
    for step in self.steps:
        result = step.invoke(result, config)
    return result
```

**逐行讲解**：

1. **`result: Any = input`** — 初始化 result 为输入值
2. **`for step in self.steps:`** — 顺序遍历每个步骤
3. **`result = step.invoke(result, config)`** — 前一步输出作为后一步输入
4. **`return result`** — 返回最后一步的输出

这是**reduce/fold** 模式的实现：将一系列函数依次应用到初始值上。

```python
# 等价的函数式写法：
def invoke(self, input, config=None):
    return reduce(
        lambda acc, step: step.invoke(acc, config),
        self.steps,
        input,
    )
```

### 3.9 展平优化详解

```python
def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
    from mini_langchain.schema.runnable_lambda import RunnableLambda
    if not isinstance(other, Runnable):
        other = RunnableLambda(other)
    return RunnableSequence(*self.steps, other)
```

**展平优化的效果**：

```python
a | b          # → RunnableSequence(a, b)        # 2 步
a | b | c      # → RunnableSequence(a, b, c)     # 3 步（展平）
a | b | c | d  # → RunnableSequence(a, b, c, d)  # 4 步（展平）
```

如果没有展平，`a | b | c` 会变成：

```python
# 不展平的嵌套结构
RunnableSequence(
    RunnableSequence(a, b),  # 内层
    c,
)
```

执行时需要递归进入内层，效率低且调试困难。展平后是单层列表，顺序遍历，更高效也更易调试。

```mermaid
graph TB
    subgraph 不展平
        A1["a | b | c"] --> A2["RunnableSequence(RunnableSequence(a, b), c)"]
        A2 --> A3["执行: 递归调用"]
    end
    subgraph 展平
        B1["a | b | c"] --> B2["RunnableSequence(a, b, c)"]
        B2 --> B3["执行: 顺序遍历"]
    end

    style A3 fill:#ffebee
    style B3 fill:#e8f5e9
```

### 3.10 RunnableLambda 完整源码

???+ abstract "src/mini_langchain/schema/runnable_lambda.py"
    ```python
    """RunnableLambda 与 RunnablePassthrough —— LCEL 的函数适配器。"""

    from __future__ import annotations
    import asyncio
    from typing import Generic, TypeVar
    from mini_langchain.schema.runnable import Runnable, RunnableConfig

    Input = TypeVar("Input")
    Output = TypeVar("Output")


    class RunnableLambda(Runnable[Input, Output], Generic[Input, Output]):
        """将任意函数包装为 Runnable。"""

        def __init__(self, func: Callable[[Input], Output]) -> None:
            self.func = func

        def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
            return self.func(input)

        async def ainvoke(
            self,
            input: Input,
            config: RunnableConfig | None = None,
        ) -> Output:
            result = self.func(input)
            if asyncio.iscoroutine(result):
                return await result
            return result

        def __repr__(self) -> str:
            name = getattr(self.func, "__name__", repr(self.func))
            return f"RunnableLambda({name})"


    class RunnablePassthrough(Runnable[Input, Input], Generic[Input]):
        """透传 Runnable：原样返回输入。"""

        def invoke(self, input: Input, config: RunnableConfig | None = None) -> Input:
            return input

        async def ainvoke(
            self,
            input: Input,
            config: RunnableConfig | None = None,
        ) -> Input:
            return input

        def __repr__(self) -> str:
            return "RunnablePassthrough()"
    ```

### 3.11 RunnableLambda 的异步处理

```python
async def ainvoke(self, input, config=None):
    result = self.func(input)
    if asyncio.iscoroutine(result):
        return await result
    return result
```

**关键设计**：`RunnableLambda` 重写了 `ainvoke`，而不是用基类的默认包装。原因是：

- 用户可能传入协程函数 `async def f(x): ...`
- 调用 `f(x)` 返回一个协程对象，需要 `await`
- `asyncio.iscoroutine(result)` 检测是否为协程
- 如果是协程则 `await`，否则直接返回

这让 `RunnableLambda` 既能包装同步函数，也能包装异步函数：

```python
# 同步函数
sync_lambda = RunnableLambda(str.upper)
await sync_lambda.ainvoke("hello")  # "HELLO"

# 异步函数
async def async_upper(s):
    await asyncio.sleep(0.1)
    return s.upper()

async_lambda = RunnableLambda(async_upper)
await async_lambda.ainvoke("hello")  # "HELLO"（真正异步）
```

### 3.12 RunnablePassthrough 的作用

`RunnablePassthrough` 是一个特殊的 Lambda：原样返回输入。它在并行分支中非常有用：

```python
from mini_langchain.schema import RunnableParallel, RunnablePassthrough

# RAG 模式：同时保留原始问题和检索结果
chain = RunnableParallel(
    context=retriever,           # 检索相关文档
    question=RunnablePassthrough(),  # 保留原始问题
) | prompt | llm
```

如果没有 `RunnablePassthrough`，要保留原始输入需要写一个 lambda：

```python
chain = RunnableParallel(
    context=retriever,
    question=RunnableLambda(lambda x: x),  # 等价但更冗长
) | prompt | llm
```

`RunnablePassthrough` 提供了语义更清晰的写法。

### 3.13 延迟导入策略详解

```mermaid
graph TB
    subgraph 模块依赖
        R["runnable.py<br/>定义 Runnable"]
        RS["runnable_sequence.py<br/>继承 Runnable"]
        RL["runnable_lambda.py<br/>继承 Runnable"]
        RP["runnable_parallel.py<br/>继承 Runnable"]
    end

    R -->|"__or__ 中需要"| RS
    R -->|"__or__ 中需要"| RL
    R -->|"__ror__ 中需要"| RP
    RS -->|"继承需要"| R
    RL -->|"继承需要"| R
    RP -->|"继承需要"| R

    style R fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

**循环依赖问题**：

- `runnable.py` 的 `__or__` 方法需要 `RunnableSequence`（用于创建返回值）
- `runnable_sequence.py` 需要 `Runnable`（用于继承）
- 如果都在模块顶层导入，会形成循环

**解决方案**：在方法内部延迟导入

```python
def __or__(self, other):
    # 延迟导入：在调用时才执行
    from mini_langchain.schema.runnable_sequence import RunnableSequence
    return RunnableSequence(self, other)
```

**为什么这样可行**？

1. Python 模块在第一次导入时执行顶层代码
2. 当 `runnable.py` 完成加载后，`Runnable` 类已定义
3. 此时 `runnable_sequence.py` 可以导入 `Runnable` 并继承
4. 当用户调用 `a | b` 时，所有模块都已加载完毕，延迟导入能成功

/// tip | 延迟导入的性能
延迟导入在第一次调用时有微小开销（查找 `sys.modules`），但后续调用会被 Python 的导入缓存优化。对于 LCEL 这种不是性能瓶颈的代码，延迟导入的开销可以忽略。
///

---

## 四、实际应用场景

### 4.1 场景一：基本 invoke

最简单的用法——直接调用 `invoke`：

```python
from mini_langchain import RunnableLambda

# 创建一个 RunnableLambda
upper = RunnableLambda(str.upper)

# 同步调用
result = upper.invoke("hello")
print(result)  # "HELLO"
```

执行流程：

```mermaid
sequenceDiagram
    participant U as 用户
    participant L as RunnableLambda(str.upper)
    participant F as str.upper

    U->>L: invoke("hello")
    L->>F: str.upper("hello")
    F-->>L: "HELLO"
    L-->>U: "HELLO"
```

### 4.2 场景二：异步 ainvoke

使用异步接口执行：

```python
import asyncio
from mini_langchain import RunnableLambda

async def main():
    # 同步函数的异步调用
    upper = RunnableLambda(str.upper)
    result = await upper.ainvoke("hello")
    print(result)  # "HELLO"

    # 异步函数的异步调用
    async def async_upper(s: str) -> str:
        await asyncio.sleep(0.1)  # 模拟异步操作
        return s.upper()

    async_lambda = RunnableLambda(async_upper)
    result = await async_lambda.ainvoke("hello")
    print(result)  # "HELLO"

asyncio.run(main())
```

### 4.3 场景三：管道组合

用 `|` 运算符组合多个 Runnable：

```python
from mini_langchain import RunnableLambda, StrOutputParser

# 构建一个简单管道
chain = (
    RunnableLambda(lambda x: f"话题: {x}")  # 格式化
    | RunnableLambda(str.upper)              # 转大写
    | StrOutputParser()                      # 原样返回
)

result = chain.invoke("猫")
print(result)  # "话题: 猫"（注意：中文 upper 不变）
```

执行流程：

```mermaid
graph LR
    A["'猫'"] -->|RunnableLambda| B["'话题: 猫'"]
    B -->|str.upper| C["'话题: 猫'"]
    C -->|StrOutputParser| D["'话题: 猫'"]

    style A fill:#e8f5e9
    style D fill:#e1f5fe
```

### 4.4 场景四：与非 Runnable 组合

普通函数可以直接参与管道，会被自动包装为 `RunnableLambda`：

```python
from mini_langchain import RunnableLambda

# str.strip 和 str.upper 不是 Runnable，但能直接用 |
chain = RunnableLambda(lambda x: f"  {x}  ") | str.strip | str.upper

result = chain.invoke("hello")
print(result)  # "HELLO"
```

**自动包装的过程**：

```python
# 用户写的
chain = RunnableLambda(lambda x: f"  {x}  ") | str.strip | str.upper

# 等价于
chain = RunnableLambda(lambda x: f"  {x}  ") | RunnableLambda(str.strip) | RunnableLambda(str.upper)

# 最终展平为
chain = RunnableSequence(
    RunnableLambda(lambda x: f"  {x}  "),
    RunnableLambda(str.strip),
    RunnableLambda(str.upper),
)
```

### 4.5 场景五：pipe 方法

使用 `pipe` 方法代替 `|` 运算符：

```python
from mini_langchain import RunnableLambda

# 用 | 运算符
chain1 = RunnableLambda(lambda x: f"话题: {x}") | str.upper

# 用 pipe 方法（等价）
chain2 = RunnableLambda(lambda x: f"话题: {x}").pipe(str.upper)

# pipe 支持多参数
chain3 = RunnableLambda(lambda x: f"  {x}  ").pipe(str.strip, str.upper)

print(chain1.invoke("hello"))
print(chain2.invoke("hello"))
print(chain3.invoke("hello"))
```

`pipe` 方法适合在不支持运算符重载的环境中使用，例如：

- 某些模板引擎中 `|` 是过滤器语法
- 需要动态构建管道时用 `*args` 展开

### 4.6 场景六：复杂链（Prompt + LLM + Parser）

完整的 LLM 应用链：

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
print(result)  # "答案是: 1+1等于几?"
```

执行流程：

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as chain
    participant P as PromptTemplate
    participant L as FakeLLM
    participant O as StrOutputParser

    U->>C: invoke({"question": "1+1等于几?"})
    C->>P: invoke({"question": "1+1等于几?"})
    P-->>C: "用中文回答: 1+1等于几?"
    C->>L: invoke("用中文回答: 1+1等于几?")
    L-->>C: "答案是: 1+1等于几?"
    C->>O: invoke("答案是: 1+1等于几?")
    O-->>C: "答案是: 1+1等于几?"
    C-->>U: "答案是: 1+1等于几?"
```

### 4.7 场景七：自定义 Runnable

继承 `Runnable` 实现自定义组件：

```python
from mini_langchain.schema import Runnable
from typing import Any

class WordCountRunnable(Runnable[str, int]):
    """统计字符串词数。"""

    def invoke(self, input: str, config: dict[str, Any] | None = None) -> int:
        return len(input.split())

# 使用
counter = WordCountRunnable()
print(counter.invoke("hello world foo bar"))  # 4

# 在管道中使用
from mini_langchain import RunnableLambda

chain = RunnableLambda(lambda x: x * 2) | counter
print(chain.invoke("hello world "))  # 4（"hello world hello world"）
```

**自定义 Runnable 的步骤**：

1. 继承 `Runnable[InputType, OutputType]`，标注类型
2. 实现 `invoke` 方法
3. （可选）重写 `ainvoke` 提供原生异步实现
4. （可选）重写 `__repr__` 提供友好的字符串表示

### 4.8 场景八：并行分支 + 合并

使用 `RunnableParallel` 同时计算多个值：

```python
from mini_langchain.schema import RunnableParallel, RunnablePassthrough, RunnableLambda

# 同时计算多个值
parallel = RunnableParallel(
    original=RunnablePassthrough(),    # 保留原始输入
    length=RunnableLambda(len),        # 计算长度
    upper=RunnableLambda(str.upper),   # 转大写
    lower=RunnableLambda(str.lower),   # 转小写
)

result = parallel.invoke("Hello")
# {
#     "original": "Hello",
#     "length": 5,
#     "upper": "HELLO",
#     "lower": "hello",
# }
```

### 4.9 场景九：dict | Runnable 语法糖

使用 dict 字面量创建并行分支：

```python
from mini_langchain.schema import RunnablePassthrough, RunnableLambda
from mini_langchain import PromptTemplate, FakeLLM

# 模拟 retriever
retriever = RunnableLambda(lambda q: "相关文档: 猫是哺乳动物")

# dict | Runnable 语法糖
chain = {
    "context": retriever,                # 检索相关文档
    "question": RunnablePassthrough(),   # 保留原始问题
} | PromptTemplate("上下文: {context}\n问题: {question}") | FakeLLM()

result = chain.invoke("猫是什么？")
```

**语法糖的工作原理**：

```mermaid
graph LR
    A["dict<br/>{'context': retriever,<br/>'question': passthrough}"] -->|"| prompt"| B["RunnableParallel"]
    B -->|"_|_"| C["RunnableSequence"]
    C -->|"_|_"| D["PromptTemplate"]
    D -->|"_|_"| E["FakeLLM"]

    style A fill:#fff3e0
    style B fill:#e1f5fe
```

### 4.10 场景十：RAG 模式（预告）

P5 阶段将实现的完整 RAG 模式：

```python
from mini_langchain.schema import RunnableParallel, RunnablePassthrough, StrOutputParser
from mini_langchain import PromptTemplate, FakeLLM

# 假设有 retriever
retriever = RunnableLambda(lambda q: "猫是哺乳动物，喜欢睡觉。")

prompt = PromptTemplate("根据以下上下文回答问题:\n上下文: {context}\n问题: {question}")
llm = FakeLLM(response_func=lambda p: f"根据知识: {p}")

# 完整 RAG 链
rag_chain = (
    RunnableParallel(
        context=retriever,           # 检索相关文档
        question=RunnablePassthrough(),  # 保留问题
    )
    | prompt                         # 组装提示词
    | llm                            # 调用 LLM
    | StrOutputParser()              # 解析输出
)

result = rag_chain.invoke("猫是什么？")
```

---

## 五、优势与局限

### 5.1 对比官方实现

/// comparison | 对比官方实现

### 保留了什么

| 特性 | 官方 | 教学版 | 说明 |
|------|:----:|:------:|------|
| `invoke` / `ainvoke` | ✅ | ✅ | 核心执行接口 |
| `\|` 运算符 | ✅ | ✅ | LCEL 管道组合 |
| `pipe` 方法 | ✅ | ✅ | 链式 API |
| `RunnableSequence` 展平 | ✅ | ✅ | 避免嵌套 |
| `RunnableParallel` | ✅ | ✅ | 并行分支 |
| `RunnableLambda` 自动包装 | ✅ | ✅ | 函数 → Runnable |
| `RunnablePassthrough` | ✅ | ✅ | 透传分支 |
| `dict \| Runnable` 语法 | ✅ | ✅ | 并行语法糖 |
| `Generic[Input, Output]` | ✅ | ✅ | 泛型类型参数 |
| 延迟导入解循环依赖 | ✅ | ✅ | 工程实现技巧 |

### 裁剪了什么

| 特性 | 官方 | 教学版 | 裁剪原因 |
|------|:----:|:------:|---------|
| `batch` / `abatch` | ✅ | ❌ | 批量执行，增加复杂度 |
| `stream` / `astream` | ✅ | ❌ | 流式输出，需生成器协程 |
| `transform` / `atransform` | ✅ | ❌ | 流变换，最复杂的接口 |
| `with_retry` | ✅ | ❌ | 重试机制 |
| `with_fallbacks` | ✅ | ❌ | 降级策略 |
| `with_config` | ✅ | ❌ | 配置绑定 |
| `with_types` | ✅ | ❌ | 类型断言 |
| `with_listeners` | ✅ | ❌ | 监听器绑定 |
| `with_alisteners` | ✅ | ❌ | 异步监听器 |
| `assign` | ✅ | ❌ | dict 追加键 |
| `get_name` / `with_name` | ✅ | ❌ | 命名系统 |
| `identify_as` | ✅ | ❌ | 类型标识 |
| `RunnableConfig` 完整版 | ✅ | ❌ | tags/metadata/run_name 等 |
| Serializable 持久化 | ✅ | ❌ | 序列化/反序列化 |
| `astream_log` | ✅ | ❌ | 流式日志 |
| `ainvoke` 真正异步 | 部分 | 默认包装 | 教学版默认用线程池 |

### 性能差异

- 官方版的 `batch` 用线程池/协程池并行处理多个输入，吞吐量高 10-50x
- 官方版的 `stream` 支持逐 token 返回，用户体验更好
- 教学版足够理解原理，但不适合高并发生产场景

///

### 5.2 教学版 vs 官方版代码量对比

| 模块 | 教学版行数 | 官方版行数 | 精简比例 |
|------|:----------:|:----------:|:--------:|
| `runnable.py` | ~150 | ~1500 | 10% |
| `runnable_sequence.py` | ~90 | ~400 | 22% |
| `runnable_lambda.py` | ~105 | ~300 | 35% |
| `runnable_parallel.py` | ~104 | ~350 | 30% |
| **总计** | **~450** | **~2550** | **18%** |

教学版用 18% 的代码量保留了 LCEL 80% 的核心语义。

### 5.3 batch / stream / transform 缺失分析

**batch（批处理）**：

```python
# 官方版的 batch
results = chain.batch(["输入1", "输入2", "输入3"])
# 内部用线程池/协程池并行处理，吞吐量高

# 教学版的替代（手动循环）
results = [chain.invoke(x) for x in ["输入1", "输入2", "输入3"]]
# 顺序执行，但语义等价
```

**stream（流式输出）**：

```python
# 官方版的 stream
for chunk in chain.stream("讲个故事"):
    print(chunk, end="", flush=True)
# 逐 token 返回，用户看到打字机效果

# 教学版无法实现，因为需要 LLM 支持流式 API
```

**transform（流变换）**：

```python
# 官方版的 transform
def transform_fn(input_stream):
    for chunk in input_stream:
        yield chunk.upper()

chain = chain.transform(transform_fn)
# 在流上做变换，最强大但也最复杂
```

这三个方法的缺失是教学版的主要局限，但它们的核心思想（统一接口、组合优先）已经由 `invoke`/`ainvoke` + `|` 充分展示。

### 5.4 局限总结

| 局限 | 影响 | 缓解方式 |
|------|------|---------|
| 无 batch | 高并发场景吞吐量低 | 手动用 `concurrent.futures` |
| 无 stream | 无法逐 token 输出 | 用官方版 |
| 无重试/降级 | 生产环境不够健壮 | 在外层包装 |
| 无序列化 | 无法保存/加载链 | 用 pickle（不推荐） |
| 类型标注用 Any | 类型检查不严格 | 可手动加 `@overload` |

---

## 六、延伸思考

### 6.1 Generic 类型安全

`Runnable[Input, Output]` 的泛型设计让类型检查器能追踪数据流。理想情况下：

```python
prompt: Runnable[dict, str]   # 输入 dict，输出 str
llm:    Runnable[str, str]    # 输入 str，输出 str
parser: Runnable[str, int]    # 输入 str，输出 int

chain = prompt | llm | parser  # 推断为 Runnable[dict, int]
result: int = chain.invoke({"x": 1})  # ✓ 类型正确
```

**教学版的简化**：为了简洁，组合运算符返回 `Runnable[Any, Any]`，丢失了精确类型。官方版用 `@overload` 装饰器为不同情况提供精确返回类型：

```python
# 官方版的 overload 示例
@overload
def __or__(self, other: Runnable[Output, T]) -> Runnable[Input, T]: ...
@overload
def __or__(self, other: Callable[[Output], T]) -> Runnable[Input, T]: ...
def __or__(self, other):
    # 实际实现
    ...
```

### 6.2 协变与逆变

`Runnable[Input, Output]` 中：

- `Input` 是**逆变**（contravariant）位置：只出现在参数位置
- `Output` 是**协变**（covariant）位置：只出现在返回位置

这意味着：

```python
# 如果 Dog 是 Animal 的子类
# Runnable[Animal, str] 是 Runnable[Dog, str] 的子类（Input 逆变）
# Runnable[str, Dog] 是 Runnable[str, Animal] 的子类（Output 协变）
```

教学版用 `TypeVar`（不变），官方版用 `TypeVar("Input", contravariant=True)` 和 `TypeVar("Output", covariant=True)` 精确表达。

### 6.3 与 Java Stream 对比

| 特性 | Java Stream | Python Runnable |
|------|-------------|-----------------|
| 基本单元 | `Stream<T>` | `Runnable[I, O]` |
| 组合方式 | `.map().filter()` 方法链 | `a \| b \| c` 运算符 |
| 惰性求值 | ✅ 惰性 | ❌ 即时 |
| 并行 | `.parallel()` | `RunnableParallel` |
| 类型安全 | 泛型 ✅ | 泛型 ✅ |
| 函数式风格 | ✅ | ✅ |

Java Stream 的方法链是命令式的（`.map().filter()`），而 LCEL 的 `|` 是运算符重载，更接近 Unix 管道的声明式风格。

### 6.4 与 RxJS 对比

| 特性 | RxJS | Python Runnable |
|------|------|-----------------|
| 基本单元 | `Observable<T>` | `Runnable[I, O]` |
| 组合方式 | `.pipe(map, filter)` | `a \| b \| c` |
| 时间维度 | ✅ 异步流 | ❌ 单次调用 |
| 操作符 | `map, filter, mergeMap...` | `RunnableLambda, RunnableParallel...` |
| 惰性求值 | ✅ 订阅时才执行 | ❌ invoke 即时执行 |

RxJS 处理的是**时间流**（多次事件），Runnable 处理的是**单次调用**。如果需要流式处理，需要扩展 Runnable 增加 `stream` 方法（官方版有）。

### 6.5 与 Unix 管道对比

```bash
# Unix 管道
cat data.txt | grep "error" | sort | uniq -c
```

```python
# LCEL 管道
chain = load_data | filter_errors | sort | count_unique
result = chain.invoke("data.txt")
```

| 特性 | Unix 管道 | LCEL 管道 |
|------|-----------|-----------|
| 基本单元 | 可执行程序 | Runnable |
| 数据流 | 字节流 | Python 对象 |
| 类型 | 无类型 | 泛型 |
| 错误处理 | 退出码 | 异常 |
| 并行 | `&` 后台 | `RunnableParallel` |

LCEL 是 Unix 管道哲学在 Python LLM 应用中的实现。

### 6.6 面试题

**面试题 1：为什么 LCEL 用 `|` 而不是 `+`？**

<details>
<summary>点击展开</summary>

`|` 在 Unix shell 中表示管道（`cat file | grep x`），语义是"前一步的输出作为后一步的输入"。这与 LCEL 的语义完全一致。

`+` 的语义是"拼接"（`[1,2] + [3,4]`），暗示两个操作数是同构的、可交换的。但管道不可交换：`prompt | llm` ≠ `llm | prompt`。

此外，`|` 在 Python 中也用于集合的并集（`a | b`），但通过运算符重载可以赋予不同语义。Python 社区已接受 `|` 作为"组合/管道"的通用约定（如 SQLAlchemy、Polars）。

</details>

**面试题 2：`ainvoke` 的默认包装有什么局限？**

<details>
<summary>点击展开</summary>

`asyncio.to_thread` 在线程池中运行同步函数。局限：

1. **GIL 限制**：CPU 密集任务无法真正并行（但 I/O 密集任务可以）
2. **线程开销**：每个 `ainvoke` 调用创建一个线程，高并发时线程池可能成为瓶颈
3. **无法取消**：一旦在线程中启动，无法从外部取消（真正的 async 可以）
4. **上下文丢失**：线程中没有事件循环上下文，无法嵌套 await

因此，需要高性能的组件（如 `ChatOpenAI`）应该重写 `ainvoke`，用原生异步 HTTP 客户端（如 `httpx.AsyncClient`）。

</details>

**面试题 3：如何实现 `with_retry`？**

<details>
<summary>点击展开</summary>

`with_retry` 本质上是一个 **装饰器模式**——返回一个包装了重试逻辑的新 Runnable：

```python
def with_retry(self, max_retries=3, exceptions=(Exception,)):
    original = self

    class RetryWrapper(Runnable):
        def invoke(self, input, config=None):
            for attempt in range(max_retries):
                try:
                    return original.invoke(input, config)
                except exceptions as e:
                    if attempt == max_retries - 1:
                        raise
                    # 可加退避策略: time.sleep(2 ** attempt)

    return RetryWrapper()
```

这展示了 Runnable 的一个重要特性：**Runnable 可以包装 Runnable**。这是装饰器、中间件、拦截器等模式的基础。

</details>

**面试题 4：为什么 RunnableSequence 要展平？**

<details>
<summary>点击展开</summary>

展平优化避免递归嵌套：

- 不展平：`a | b | c` → `RunnableSequence(RunnableSequence(a, b), c)`，执行时递归
- 展平：`a | b | c` → `RunnableSequence(a, b, c)`，执行时顺序遍历

展平的好处：

1. **性能**：避免递归调用开销
2. **调试**：`repr(chain)` 是扁平的步骤列表，一目了然
3. **优化**：可以整体分析步骤进行优化（如合并连续的 RunnableLambda）

</details>

**面试题 5：延迟导入解决什么问题？**

<details>
<summary>点击展开</summary>

解决**循环依赖**：

- `runnable.py` 的 `__or__` 需要 `RunnableSequence`
- `runnable_sequence.py` 继承 `Runnable`

如果都在顶层导入，Python 会报 `ImportError` 或得到部分初始化的模块。延迟导入在方法调用时才执行，此时所有模块已加载完毕。

这是 Python 处理循环依赖的标准技巧，TypeScript 中类似问题用 `import type` 解决。

</details>

### 6.7 练习题

**练习 1**：实现一个 `RunnableFilter`，根据条件决定是否传递输入。

```python
class RunnableFilter(Runnable[T, T]):
    """条件过滤：满足条件则传递，否则返回 None。"""
    def __init__(self, predicate: Callable[[T], bool]):
        self.predicate = predicate
    def invoke(self, input: T, config=None) -> T | None:
        return input if self.predicate(input) else None
```

**练习 2**：实现一个 `RunnableBranch`，根据输入选择不同分支执行。

```练习提示：参考官方 `RunnableBranch`，本质是 `dict[Callable, Runnable]` + 默认分支。**

**练习 3**：实现 `with_fallbacks` 方法，主 Runnable 失败时依次尝试备选。

```练习提示：类似 `with_retry`，但每次尝试不同的 Runnable。**

**练习 4**：分析 `RunnableParallel` 的同步版为什么顺序执行但语义上是并行的。

```练习提示：同步版用字典推导式 {k: v.invoke(input) for k, v in steps}，Python 字典推导式从左到右顺序执行，但每个分支独立，没有共享状态，所以语义等价于并行。```

**练习 5**：实现一个 `RunnableTimer`，测量执行时间并通过回调输出。

```练习提示：在 invoke 前后记录时间，用 logging 或 callback 输出。```

---

## 七、最佳实践

### 7.1 何时自定义 Runnable

**应该自定义 Runnable 的场景**：

1. 需要维护内部状态（如计数器、缓存）
2. 需要复杂的初始化逻辑
3. 需要重写 `ainvoke` 提供原生异步实现
4. 需要特殊的 `__repr__` 用于调试
5. 业务逻辑复杂，用 `RunnableLambda` 不清晰

**应该用 RunnableLambda 的场景**：

1. 简单的纯函数变换
2. 一次性使用的辅助函数
3. 快速原型开发

```python
# 简单变换：用 RunnableLambda
upper = RunnableLambda(str.upper)

# 复杂组件：自定义 Runnable
class CachingLLM(BaseLLM):
    def __init__(self, llm: BaseLLM):
        self._llm = llm
        self._cache: dict[str, str] = {}

    def _generate(self, prompt: str) -> str:
        if prompt in self._cache:
            return self._cache[prompt]
        result = self._llm._generate(prompt)
        self._cache[prompt] = result
        return result
```

### 7.2 命名规范

| 类型 | 命名规范 | 示例 |
|------|---------|------|
| 自定义 Runnable | `XxxRunnable` | `WordCountRunnable` |
| 自定义 LLM | `XxxLLM` | `MyOpenAILLM` |
| 自定义 Parser | `XxxOutputParser` | `JsonOutputParser` |
| 自定义 Tool | `XxxTool` | `CalculatorTool` |
| 自定义 Memory | `XxxMemory` | `SummaryMemory` |

### 7.3 错误处理

**原则**：让异常向上传播，由调用方决定如何处理。

```python
# ✅ 好的做法：让异常传播
chain = prompt | llm | parser
try:
    result = chain.invoke({"topic": "猫"})
except ValidationError as e:
    print(f"解析失败: {e}")
except Exception as e:
    print(f"执行失败: {e}")

# ❌ 坏的做法：在 Runnable 内部吞掉异常
class BadRunnable(Runnable):
    def invoke(self, input, config=None):
        try:
            return do_something(input)
        except Exception:
            return None  # 吞掉异常，难以调试
```

**需要重试时**：用装饰器模式包装（见 6.6 面试题 3）。

### 7.4 类型标注

尽可能标注精确类型，帮助类型检查器和 IDE 自动补全：

```python
# ✅ 精确类型
class WordCountRunnable(Runnable[str, int]):
    def invoke(self, input: str, config: dict[str, Any] | None = None) -> int:
        return len(input.split())

# ❌ 用 Any
class WordCountRunnable(Runnable[Any, Any]):
    def invoke(self, input: Any, config: Any = None) -> Any:
        return len(input.split())
```

### 7.5 调试技巧

利用 `__repr__` 查看链的结构：

```python
chain = prompt | llm | parser
print(chain)
# PromptTemplate(template='...') | FakeLLM(mode=func) | StrOutputParser()
```

逐步执行定位问题：

```python
# 分步执行
step1 = prompt.invoke({"topic": "猫"})
print(f"prompt 输出: {step1}")

step2 = llm.invoke(step1)
print(f"llm 输出: {step2}")

step3 = parser.invoke(step2)
print(f"parser 输出: {step3}")
```

### 7.6 性能建议

1. **避免在热路径创建 Runnable**：Runnable 创建有开销，应复用
2. **用 RunnableLambda 包装纯函数**：比自定义 Runnable 更轻量
3. **异步场景重写 ainvoke**：不要依赖默认的线程池包装
4. **展平的 RunnableSequence 已是最优**：无需手动优化

```python
# ✅ 复用 chain
chain = prompt | llm | parser
for q in questions:
    result = chain.invoke({"question": q})

# ❌ 每次重新创建
for q in questions:
    chain = prompt | llm | parser  # 重复创建
    result = chain.invoke({"question": q})
```

---

## 八、总结

### 8.1 核心要点

```mermaid
graph TB
    A["Runnable 是 LCEL 的核心抽象"] --> B["统一接口 invoke/ainvoke"]
    A --> C["统一组合 | 运算符"]
    A --> D["泛型 Generic[Input, Output]"]
    A --> E["自动异步包装"]

    B --> F["所有组件都是 input→output"]
    C --> G["prompt | llm | parser 代替 50+ Chain 子类"]
    D --> H["类型检查器能追踪数据流"]
    E --> I["实现 invoke 自动获得 ainvoke"]

    style A fill:#e1f5fe,stroke:#01579b,stroke-width:3px
```

### 8.2 设计哲学

Runnable 的设计体现了几个重要的软件工程原则：

1. **统一接口**：用 `invoke` 统一所有组件的执行接口
2. **组合优于继承**：用 `|` 组合代替 Chain 子类继承
3. **类型安全**：用泛型让类型检查器能验证管道
4. **默认实现**：`ainvoke` 的默认包装减少子类负担
5. **延迟导入**：用工程技巧解决循环依赖
6. **展平优化**：用 `__or__` 重写避免递归嵌套

### 8.3 学习收获

理解 Runnable 后，你应该能：

- ✅ 理解 LCEL `|` 运算符的底层实现
- ✅ 自定义 Runnable 组件
- ✅ 调试 LCEL 链（分步执行、查看 repr）
- ✅ 分析官方 LangChain 的 Runnable 源码
- ✅ 在面试中讲解 LCEL 的设计动机和实现原理

### 8.4 关键源码索引

| 文件 | 行数 | 核心内容 |
|------|:----:|---------|
| `schema/runnable.py` | 149 | Runnable 基类、invoke/ainvoke/__or__/__ror__/pipe |
| `schema/runnable_sequence.py` | 92 | RunnableSequence、展平优化 |
| `schema/runnable_lambda.py` | 105 | RunnableLambda、RunnablePassthrough |
| `schema/runnable_parallel.py` | 104 | RunnableParallel、并行执行 |

### 8.5 下一步

/// note | 下一步
阅读 [1.2 回调系统](01_callbacks.md) 了解如何"观察"执行过程，或跳到 [2.1 提示词模板](02_prompts.md) 开始实现第一个实际组件。
///

### 8.6 延伸阅读

- [LangChain 官方 LCEL 文档](https://python.langchain.com/docs/expression_language/)
- [PEP 484 — Type Hints](https://peps.python.org/pep-0484/)（泛型语法）
- [PEP 612 — Parameter Specification Variables](https://peps.python.org/pep-0612/)
- [Python `asyncio` 文档](https://docs.python.org/3/library/asyncio.html)
- [Unix 管道哲学](https://en.wikipedia.org/wiki/Pipeline_(Unix))

### 8.7 设计模式索引

| 模式 | 在 Runnable 中的体现 |
|------|---------------------|
| 模板方法模式 | `ainvoke` 默认包装 `invoke` |
| 装饰器模式 | `with_retry`、`with_fallbacks` |
| 适配器模式 | `RunnableLambda` 适配普通函数 |
| 组合模式 | `RunnableSequence`、`RunnableParallel` |
| 泛型编程 | `Generic[Input, Output]` |
| 延迟初始化 | 方法内延迟导入 |

### 8.8 术语表

| 术语 | 解释 |
|------|------|
| LCEL | LangChain Expression Language，用 `|` 组合 Runnable 的声明式语法 |
| Runnable | LCEL 的核心抽象，统一所有组件的接口 |
| RunnableSequence | 顺序组合，`a \| b \| c` |
| RunnableParallel | 并行组合，`{k1: a, k2: b}` |
| RunnableLambda | 函数适配器，把普通函数变成 Runnable |
| RunnablePassthrough | 透传，原样返回输入 |
| invoke | 同步执行方法 |
| ainvoke | 异步执行方法 |
| pipe | 链式组合方法，等价于 `\|` |
| 展平优化 | `a \| b \| c` 展平为单层 RunnableSequence |
| 延迟导入 | 在方法内导入以解决循环依赖 |

### 8.9 完整知识图谱

```mermaid
graph TB
    R["Runnable[Input, Output]"]

    R --> M1["invoke<br/>同步执行"]
    R --> M2["ainvoke<br/>异步执行"]
    R --> M3["__or__<br/>管道组合"]
    R --> M4["__ror__<br/>反向管道"]
    R --> M5["pipe<br/>链式方法"]

    M3 --> RS["RunnableSequence<br/>顺序组合"]
    M4 --> RP["RunnableParallel<br/>并行组合"]
    M3 --> RL["RunnableLambda<br/>函数适配"]

    RS --> F1["展平优化"]
    RS --> F2["顺序执行"]
    RP --> F3["dict 语法糖"]
    RP --> F4["asyncio.gather"]
    RL --> F5["自动包装"]
    RL --> F6["协程检测"]

    R --> S1["PromptTemplate"]
    R --> S2["BaseLLM"]
    R --> S3["OutputParser"]
    R --> S4["BaseTool"]
    R --> S5["BaseMemory"]
    R --> S6["Retriever"]

    style R fill:#e1f5fe,stroke:#01579b,stroke-width:3px
    style RS fill:#fff3e0
    style RP fill:#fff3e0
    style RL fill:#fff3e0
```

### 8.10 常见误区

**误区 1：`|` 是位运算符**

`|` 在 Python 中确实是位运算符（`5 | 3 == 7`），但通过运算符重载（`__or__`），Runnable 赋予了它管道语义。这是 Python 的多态特性。

**误区 2：Runnable 是抽象基类必须用 ABC**

教学版用 `raise NotImplementedError` 而非 `abc.ABC`，因为 Runnable 的某些子类（如 `RunnablePassthrough`）有默认实现，不强制子类实现 `invoke`。

**误区 3：ainvoke 一定比 invoke 快**

`ainvoke` 默认用线程池包装 `invoke`，有额外开销。只有重写 `ainvoke` 用原生异步（如 `httpx.AsyncClient`）才真正快。对于 CPU 密集任务，`ainvoke` 甚至更慢（线程切换开销）。

**误区 4：RunnableSequence 嵌套更灵活**

嵌套的 `RunnableSequence(RunnableSequence(a, b), c)` 和展平的 `RunnableSequence(a, b, c)` 语义完全相同，但展平版更高效、更易调试。展平优化在 `__or__` 中自动完成。

**误区 5：所有函数都应包装为 RunnableLambda**

只有需要参与 `|` 管道的函数才需要包装。普通函数直接调用更简单高效。

### 8.11 总结的总结

Runnable 是现代 LangChain 的灵魂。它用最小的代码（150 行）实现了：

- **统一接口**：所有组件都是 `input → output`
- **统一组合**：`|` 运算符表达所有编排
- **类型安全**：泛型让类型检查器能验证管道
- **自动异步**：实现 `invoke` 自动获得 `ainvoke`

理解了 Runnable，就理解了 LCEL；理解了 LCEL，就理解了现代 LangChain 的设计哲学。

---

/// abstract | 本章小结
本章从设计动机、架构设计、源码解析、应用场景、优势局限、延伸思考、最佳实践八个维度全面解析了 Runnable。核心要点：

1. **设计动机**：解决类爆炸，统一所有组件为 `input → output`
2. **架构设计**：泛型类 + invoke/ainvoke + `|` 运算符
3. **源码精妙**：延迟导入解循环依赖、展平优化避免嵌套、ainvoke 默认包装
4. **应用广泛**：从基本 invoke 到复杂 RAG 链
5. **教学取舍**：保留核心语义，裁剪 batch/stream/transform
6. **延伸思考**：泛型、协变逆变、与 Java Stream/RxJS/Unix 管道对比
7. **最佳实践**：何时自定义、命名规范、错误处理、性能建议
///
