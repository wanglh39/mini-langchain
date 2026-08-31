# 3.1 LCEL 详解

> RunnableSequence / Parallel / Lambda 的完整实现——管道组合的底层魔法。

---

## 一、设计动机

### 1.1 类爆炸问题

在 LCEL 出现之前，LangChain 用各种特定的 `Chain` 子类来组合组件：

```
LLMChain              # prompt + llm
RetrievalQA           # retriever + prompt + llm
ConversationalRetrievalQA  # retriever + memory + prompt + llm
SequentialChain       # 多个链顺序执行
RouterChain           # 根据输入选择不同链
TransformChain        # 数据变换
AnalyzeDocumentChain  # 文档分析
MapReduceChain        # MapReduce 模式
...
```

每种组合方式都是一个新类。如果你想要"retriever + prompt + llm + parser + memory"，要么找一个现成的类，要么自己写一个。这导致：

1. **类爆炸**：组合方式指数增长，无法穷举
2. **学习成本高**：每种 Chain 有自己的 API
3. **不可组合**：Chain 之间难以嵌套
4. **难以扩展**：新增组合方式要写新类

### 1.2 统一抽象的洞察

LCEL 的核心洞察是：

> **所有组件本质上都是 `input → output` 的函数。**

只要统一这个接口，就能用**一种组合方式**（管道）表达**所有编排**：

```python
# 一行代替一个 LLMChain 类
chain = prompt | llm | parser

# 一行代替一个 RetrievalQA 类
chain = retriever | prompt | llm

# 一行代替一个 ConversationalRetrievalQA 类
chain = RunnablePassthrough() | memory | retriever | prompt | llm

# 一行代替一个 SequentialChain
chain = chain1 | chain2 | chain3
```

这就是 **Runnable** 抽象——所有组件继承 `Runnable[Input, Output]`，都能用 `|` 组合。

### 1.3 从命令式到声明式

LCEL 把**命令式编排**变为**声明式组合**：

```python
# 命令式：手动管理中间变量
prompt_text = prompt.format(topic="猫")
llm_output = llm.generate(prompt_text)
result = parser.parse(llm_output)

# 声明式：用 | 表达流程
chain = prompt | llm | parser
result = chain.invoke({"topic": "猫"})
```

声明式的好处：

| 维度 | 命令式 | 声明式 (LCEL) |
|------|--------|---------------|
| 流程可见性 | 隐含在变量传递中 | `prompt \| llm \| parser` 一目了然 |
| 可序列化 | ❌ 代码无法序列化 | ✅ 链可以转为 JSON/DAG |
| 可可视化 | ❌ 需手动画图 | ✅ 从链结构自动生成 |
| 可静态分析 | ❌ 需运行才知道 | ✅ 编译时检查类型 |
| 可复用 | 需封装为函数 | 链本身即复用单元 |

**流程即数据**——这是声明式编程的核心优势。链不再是"执行步骤"，而是"数据结构"，可以被分析、变换、优化。

### 1.4 管道运算符的灵感

`|` 运算符的灵感来自 Unix 管道：

```bash
# Unix 管道
cat file.txt | grep "error" | sort | uniq -c | sort -rn
```

每个命令都是 `input → output` 的函数，`|` 把前一个的输出连到后一个的输入。LCEL 把这个理念引入 Python：

```python
# LCEL 管道
chain = load_data | preprocess | llm | postprocess | parse
```

Unix 管道处理的是**文本流**，LCEL 管道处理的是**任意类型的数据**——得益于泛型 `Runnable[Input, Output]`。

### 1.5 为什么用 `|` 而不是 `>>`？

Python 中有几个候选运算符：

| 运算符 | 含义 | 选用原因 |
|--------|------|----------|
| `\|` | 按位或 | 选用：与 Unix 管道视觉一致，优先级合适 |
| `>>` | 右移 | RxJS 用过，但 Python 中优先级太低 |
| `@` | 矩阵乘 | 语义不符 |
| `>` | 大于 | 不是运算符重载候选 |

`|` 的优先级（12）高于 `=`（8）但低于函数调用，适合链式表达：

```python
chain = a | b | c       # 等价于 chain = (a | b) | c
result = chain.invoke()  # 先组合，再调用
```

---

## 二、架构设计

### 2.1 Runnable 类层次

```mermaid
classDiagram
    class Runnable~Input, Output~ {
        +invoke(input, config) Output
        +ainvoke(input, config) Output
        +__or__(other) RunnableSequence
        +__ror__(other) RunnableSequence
        +pipe(*others) RunnableSequence
    }

    class RunnableSequence {
        -steps: tuple~Runnable~
        +invoke(input, config) Output
        +__or__(other) RunnableSequence
    }

    class RunnableParallel {
        -steps: dict~str, Runnable~
        +invoke(input, config) dict
    }

    class RunnableLambda {
        -func: Callable
        +invoke(input, config) Output
    }

    class RunnablePassthrough {
        +invoke(input, config) Input
    }

    class PromptTemplate {
        +invoke(input) str
    }

    class BaseLLM {
        +invoke(input) str
    }

    class BaseOutputParser {
        +invoke(input) Any
    }

    Runnable <|-- RunnableSequence
    Runnable <|-- RunnableParallel
    Runnable <|-- RunnableLambda
    Runnable <|-- RunnablePassthrough
    Runnable <|-- PromptTemplate
    Runnable <|-- BaseLLM
    Runnable <|-- BaseOutputParser
```

**所有组件都是 Runnable**——这是 LCEL 的统一抽象。

### 2.2 `|` 运算符工作原理

当 Python 解释器看到 `a | b`，它执行：

```python
# 1. 先尝试 a.__or__(b)
result = a.__or__(b)

# 2. 如果 a 没有 __or__ 或返回 NotImplemented，尝试 b.__ror__(a)
if result is NotImplemented:
    result = b.__ror__(a)
```

在 LCEL 中：

```python
# 情况 1：a 和 b 都是 Runnable
# a.__or__(b) → RunnableSequence(a, b)
prompt | llm  # → RunnableSequence(prompt, llm)

# 情况 2：a 是 Runnable，b 是普通函数
# a.__or__(b) 中，b 不是 Runnable，包装为 RunnableLambda
llm | str.upper  # → RunnableSequence(llm, RunnableLambda(str.upper))

# 情况 3：a 是 dict，b 是 Runnable
# dict 没有 __or__（3.9+ 的 dict merge 语义不同），回退到 b.__ror__(dict)
{"context": retriever} | prompt
# → prompt.__ror__({"context": retriever})
# → RunnableSequence(RunnableParallel({"context": retriever}), prompt)

# 情况 4：a 是 str，b 是 Runnable
# str 没有 __or__（按位或对 str 无意义），回退到 b.__ror__(str)
"固定文本" | llm
# → llm.__ror__("固定文本")
# → RunnableSequence(RunnableLambda("固定文本"), llm)
```

### 2.3 展平优化

`a | b | c` 在 Python 中是左结合：`(a | b) | c`。

**没有展平**：

```python
(a | b) | c
= RunnableSequence(a, b) | c
= RunnableSequence(RunnableSequence(a, b), c)
```

执行时递归嵌套：

```
RunnableSequence(RunnableSequence(a, b), c).invoke(input)
→ c.invoke(RunnableSequence(a, b).invoke(input))
→ c.invoke(b.invoke(a.invoke(input)))  # 递归
```

**有展平**（教学版的实现）：

```python
(a | b) | c
= RunnableSequence(a, b) | c
= RunnableSequence(a, b, c)  # 展平！
```

执行时顺序遍历：

```
RunnableSequence(a, b, c).invoke(input)
→ a.invoke(input) → b.invoke(...) → c.invoke(...)  # 顺序
```

展平的好处：

1. **更高效**：无递归，单层循环
2. **更易调试**：`repr(chain)` 显示 `a | b | c`，而非嵌套
3. **更省内存**：单层 tuple vs 嵌套对象

### 2.4 执行模型对比

```mermaid
graph LR
    subgraph "RunnableSequence (顺序)"
        I1["input"] --> S1["step_1"] --> S2["step_2"] --> S3["step_3"] --> O1["output"]
    end

    subgraph "RunnableParallel (并行)"
        I2["input"] --> P1["step_a"]
        I2 --> P2["step_b"]
        I2 --> P3["step_c"]
        P1 --> O2["{a: ..., b: ..., c: ...}"]
        P2 --> O2
        P3 --> O2
    end

    style S1 fill:#fff3e0
    style S2 fill:#fff3e0
    style S3 fill:#fff3e0
    style P1 fill:#e8f5e9
    style P2 fill:#e8f5e9
    style P3 fill:#e8f5e9
```

### 2.5 类型流

LCEL 是**类型安全的**（在类型检查器支持的情况下）：

```python
prompt: Runnable[dict, str]          # dict → str
llm: Runnable[str, str]              # str → str
parser: Runnable[str, list[str]]     # str → list[str]

chain = prompt | llm | parser
# chain: Runnable[dict, list[str]]
# 输入 dict，输出 list[str]
```

类型检查器可以推断：

- `prompt | llm` 的输出是 `str`（`llm` 的输出）
- `(prompt | llm) | parser` 的输出是 `list[str]`（`parser` 的输出）
- `chain.invoke({"topic": "猫"})` 返回 `list[str]`

如果类型不匹配（如 `llm | prompt`，`str` 不能作为 `prompt` 的输入 `dict`），类型检查器会报错。

---

## 三、关键源码解析

### 3.1 Runnable 基类

```python
Input = TypeVar("Input")
Output = TypeVar("Output")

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
        """异步执行。

        默认实现：用 ``asyncio.to_thread`` 在线程池中运行同步 ``invoke``。
        子类可重写此方法以提供原生异步实现。
        """
        return await asyncio.to_thread(self.invoke, input, config)

    # ────────────────────────── 组合运算符 ──────────────────────────

    def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
        """管道运算符：``self | other`` → ``RunnableSequence``。"""
        from mini_langchain.schema.runnable_lambda import RunnableLambda
        from mini_langchain.schema.runnable_sequence import RunnableSequence

        if not isinstance(other, Runnable):
            other = RunnableLambda(other)
        return RunnableSequence(self, other)

    def __ror__(self, other: Any) -> Runnable[Any, Any]:
        """反向管道：``other | self``。"""
        from mini_langchain.schema.runnable_lambda import RunnableLambda
        from mini_langchain.schema.runnable_sequence import RunnableSequence

        if isinstance(other, Runnable):
            return RunnableSequence(other, self)
        if isinstance(other, dict):
            from mini_langchain.schema.runnable_parallel import RunnableParallel
            return RunnableSequence(RunnableParallel(other), self)
        return RunnableSequence(RunnableLambda(other), self)

    def pipe(self, *others: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
        """链式方法：``self.pipe(a, b, c)`` 等价于 ``self | a | b | c``。"""
        result: Runnable[Any, Any] = self
        for other in others:
            result = result | other
        return result

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
```

**逐段解析**：

#### `invoke` 和 `ainvoke`

```python
def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
    raise NotImplementedError(...)

async def ainvoke(self, input, config=None) -> Output:
    return await asyncio.to_thread(self.invoke, input, config)
```

- `invoke` 是抽象方法，子类必须实现
- `ainvoke` 有**默认实现**：用 `asyncio.to_thread` 在线程池中运行同步 `invoke`

这种"默认包装"设计的好处：

```python
# 子类只需实现 invoke，自动获得异步能力
class MyRunnable(Runnable[str, str]):
    def invoke(self, input, config=None):
        return input.upper()  # 同步实现
    # 不需要实现 ainvoke，自动获得异步版本

# 需要真正异步的子类可重写 ainvoke
class AsyncLLM(Runnable[str, str]):
    async def ainvoke(self, input, config=None):
        return await http_client.post(input)  # 原生异步
```

#### `__or__`：管道运算符

```python
def __or__(self, other):
    if not isinstance(other, Runnable):
        other = RunnableLambda(other)  # 自动包装普通函数
    return RunnableSequence(self, other)
```

三个关键点：

1. **返回 `RunnableSequence`**：`a | b` 创建新的组合 Runnable
2. **自动包装**：如果 `other` 不是 Runnable（如 `str.upper`），用 `RunnableLambda` 包装
3. **延迟导入**：`from ... import RunnableSequence` 在方法内部，避免循环导入

#### `__ror__`：反向管道

```python
def __ror__(self, other):
    if isinstance(other, Runnable):
        return RunnableSequence(other, self)
    if isinstance(other, dict):
        return RunnableSequence(RunnableParallel(other), self)  # dict → Parallel
    return RunnableSequence(RunnableLambda(other), self)  # 其他 → Lambda
```

`__ror__` 处理 `非Runnable | Runnable` 的情况。Python 的 `|` 运算符规则：

```python
a | b
# 1. 尝试 a.__or__(b)
# 2. 如果返回 NotImplemented 或 a 没有 __or__，尝试 b.__ror__(a)
```

三种情况：

```python
# 情况 1：other 是 Runnable（理论上不会走到 __ror__，但保险起见）
prompt | llm  # prompt.__or__(llm) 优先

# 情况 2：other 是 dict → 包装为 RunnableParallel
{"context": retriever} | prompt
# dict 没有 __or__，回退到 prompt.__ror__({"context": retriever})
# → RunnableSequence(RunnableParallel({"context": retriever}), prompt)

# 情况 3：other 是其他类型 → 包装为 RunnableLambda
"固定文本" | llm
# str 没有 __or__，回退到 llm.__ror__("固定文本")
# → RunnableSequence(RunnableLambda("固定文本"), llm)
```

#### `pipe`：链式方法

```python
def pipe(self, *others):
    result = self
    for other in others:
        result = result | other
    return result
```

`pipe` 是 `|` 的方法版本，适合不支持运算符重载的环境（如某些模板引擎）：

```python
chain = prompt.pipe(llm, parser)  # 等价于 prompt | llm | parser
```

### 3.2 RunnableSequence：顺序组合

```python
class RunnableSequence(Runnable[Input, Output], Generic[Input, Output]):
    """顺序组合：``first | second | ... | last``。"""

    def __init__(self, *steps: Runnable[Any, Any]) -> None:
        if len(steps) < 2:
            raise ValueError("RunnableSequence 至少需要 2 个步骤")
        self.steps: tuple[Runnable[Any, Any], ...] = steps

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
        """依次执行所有步骤。"""
        result: Any = input
        for step in self.steps:
            result = step.invoke(result, config)
        return result

    async def ainvoke(self, input, config=None) -> Output:
        """异步依次执行所有步骤。"""
        result: Any = input
        for step in self.steps:
            result = await step.ainvoke(result, config)
        return result

    def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
        """展平组合：``self | other`` 追加 other 到步骤列表。"""
        from mini_langchain.schema.runnable_lambda import RunnableLambda

        if not isinstance(other, Runnable):
            other = RunnableLambda(other)
        return RunnableSequence(*self.steps, other)

    def __repr__(self) -> str:
        parts = [repr(step) for step in self.steps]
        return " | ".join(parts)
```

**逐段解析**：

#### `__init__`

```python
def __init__(self, *steps):
    if len(steps) < 2:
        raise ValueError("RunnableSequence 至少需要 2 个步骤")
    self.steps = steps
```

- 至少 2 步：1 步的"序列"没有意义，直接用那个 Runnable
- `steps` 是 tuple：不可变，保证链创建后不被修改

#### `invoke`：顺序执行

```python
def invoke(self, input, config=None):
    result = input
    for step in self.steps:
        result = step.invoke(result, config)
    return result
```

等价于：

```python
# 假设 steps = (a, b, c)
result = a.invoke(input, config)
result = b.invoke(result, config)
result = c.invoke(result, config)
return result
```

前一步的输出是后一步的输入——**线性数据流**。

#### `ainvoke`：异步顺序执行

```python
async def ainvoke(self, input, config=None):
    result = input
    for step in self.steps:
        result = await step.ainvoke(result, config)
    return result
```

注意：这里是**顺序 await**，不是并行。每步等前一步完成才开始。如果需要并行，用 `RunnableParallel`。

#### `__or__`：展平的关键

```python
def __or__(self, other):
    if not isinstance(other, Runnable):
        other = RunnableLambda(other)
    return RunnableSequence(*self.steps, other)  # 展平！
```

这是**展平优化**的核心。对比：

```python
# 没有 __or__ 展平（用基类的 __or__）
RunnableSequence(a, b) | c
→ Runnable.__or__(RunnableSequence(a, b), c)  # 基类版本
→ RunnableSequence(RunnableSequence(a, b), c)  # 嵌套！

# 有 __or__ 展平（RunnableSequence 自己的 __or__）
RunnableSequence(a, b) | c
→ RunnableSequence.__or__(RunnableSequence(a, b), c)
→ RunnableSequence(a, b, c)  # 展平！
```

#### `__repr__`

```python
def __repr__(self):
    parts = [repr(step) for step in self.steps]
    return " | ".join(parts)
```

让 `repr(chain)` 显示为 `PromptTemplate() | FakeLLM() | StrOutputParser()`，直观展示管道结构。这对调试非常重要。

### 3.3 RunnableParallel：并行组合

```python
class RunnableParallel(Runnable[Input, dict[str, Any]], Generic[Input]):
    """并行执行多个 ``Runnable``，返回结果字典。"""

    def __init__(self, steps=None, **kwargs):
        from mini_langchain.schema.runnable_lambda import RunnableLambda

        merged = {}
        if steps:
            for key, value in steps.items():
                merged[key] = value if isinstance(value, Runnable) else RunnableLambda(value)
        for key, value in kwargs.items():
            merged[key] = value if isinstance(value, Runnable) else RunnableLambda(value)

        if not merged:
            raise ValueError("RunnableParallel 至少需要一个步骤")

        self.steps = merged

    def invoke(self, input, config=None) -> dict[str, Any]:
        """并行执行所有步骤（同步版：顺序调用，但语义上是并行的）。"""
        return {key: step.invoke(input, config) for key, step in self.steps.items()}

    async def ainvoke(self, input, config=None) -> dict[str, Any]:
        """异步并行执行：用 ``asyncio.gather`` 实现真正的并发。"""
        import asyncio

        keys = list(self.steps.keys())
        tasks = [step.ainvoke(input, config) for step in self.steps.values()]
        results = await asyncio.gather(*tasks)
        return dict(zip(keys, results, strict=True))

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in self.steps.items())
        return f"RunnableParallel({items})"
```

**逐段解析**：

#### `__init__`：自动包装

```python
merged[key] = value if isinstance(value, Runnable) else RunnableLambda(value)
```

字典中的值如果不是 Runnable（如普通函数 `len`、`str.upper`），自动包装为 `RunnableLambda`：

```python
# 这两种写法等价
RunnableParallel({"len": RunnableLambda(len)})
RunnableParallel({"len": len})  # 自动包装
```

#### `invoke`：同步"并行"

```python
return {key: step.invoke(input, config) for key, step in self.steps.items()}
```

**注意**：同步版实际上是**顺序执行**的（字典推导式从左到右）。语义上是并行的（所有分支独立，无依赖），但实现上是顺序的。

官方 LangChain 用线程池实现真正的并行。教学版简化了，因为：

1. GIL 限制下，CPU 密集型任务并行无益
2. I/O 密集型任务应该用 `ainvoke`
3. 简化实现，便于教学

#### `ainvoke`：真正的并行

```python
async def ainvoke(self, input, config=None):
    keys = list(self.steps.keys())
    tasks = [step.ainvoke(input, config) for step in self.steps.values()]
    results = await asyncio.gather(*tasks)
    return dict(zip(keys, results, strict=True))
```

异步版用 `asyncio.gather` 实现真正的并发：

```python
# 假设有 3 个 LLM 调用，每个耗时 1 秒
parallel = RunnableParallel({
    "a": llm1,
    "b": llm2,
    "c": llm3,
})

# 同步：3 秒（顺序执行）
parallel.invoke(input)

# 异步：1 秒（并行执行）
await parallel.ainvoke(input)
```

### 3.4 RunnableLambda：函数适配器

```python
class RunnableLambda(Runnable[Input, Output], Generic[Input, Output]):
    """将任意函数包装为 ``Runnable``。"""

    def __init__(self, func: Callable[[Input], Output]) -> None:
        self.func = func

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
        return self.func(input)

    async def ainvoke(self, input, config=None) -> Output:
        """异步执行：若 func 返回协程则 await，否则直接返回。"""
        result = self.func(input)
        if asyncio.iscoroutine(result):
            return await result
        return result

    def __repr__(self) -> str:
        name = getattr(self.func, "__name__", repr(self.func))
        return f"RunnableLambda({name})"
```

**核心价值**：让普通函数能参与 `|` 管道：

```python
# 没有 RunnableLambda，无法这样写
chain = llm | str.upper | json.loads

# 有了 RunnableLambda（自动包装），可以
chain = llm | str.upper | json.loads
# 等价于
chain = llm | RunnableLambda(str.upper) | RunnableLambda(json.loads)
```

#### `ainvoke` 的协程处理

```python
async def ainvoke(self, input, config=None):
    result = self.func(input)
    if asyncio.iscoroutine(result):
        return await result
    return result
```

这支持**同步函数**和**异步函数**两种：

```python
# 同步函数
sync_lambda = RunnableLambda(str.upper)
await sync_lambda.ainvoke("hello")  # "HELLO"

# 异步函数
async def async_upper(s):
    await asyncio.sleep(0.1)
    return s.upper()

async_lambda = RunnableLambda(async_upper)
await async_lambda.ainvoke("hello")  # "HELLO"（0.1 秒后）
```

### 3.5 RunnablePassthrough：透传

```python
class RunnablePassthrough(Runnable[Input, Input], Generic[Input]):
    """透传 Runnable：原样返回输入。"""

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Input:
        return input

    async def ainvoke(self, input, config=None) -> Input:
        return input

    def __repr__(self) -> str:
        return "RunnablePassthrough()"
```

**为什么需要"什么都不做"的 Runnable？**

主要用于 `RunnableParallel` 中保留原始输入：

```python
# RAG 模式：同时检索和保留问题
chain = RunnableParallel({
    "context": retriever,           # 检索相关文档
    "question": RunnablePassthrough(),  # 保留原始问题
}) | prompt | llm
```

如果没有 `RunnablePassthrough`，你需要写：

```python
chain = RunnableParallel({
    "context": retriever,
    "question": RunnableLambda(lambda x: x),  # 等价但冗长
}) | prompt | llm
```

`RunnablePassthrough` 是 `RunnableLambda(lambda x: x)` 的语义化版本——名字即文档。

---

## 四、实际应用场景

### 场景 1：基本管道

最简单的 LCEL 用法——prompt | llm | parser。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import StrOutputParser

prompt = PromptTemplate("讲一个关于{topic}的笑话")
llm = FakeLLM(response_func=lambda p: f"为什么{p}好笑？因为它自己就很好笑！")
parser = StrOutputParser()

# 用 | 组合
chain = prompt | llm | parser

# 执行
result = chain.invoke({"topic": "程序员"})
print(result)  # "为什么讲一个关于程序员的笑话好笑？因为它自己就很好笑！"

# 查看链结构
print(repr(chain))
# PromptTemplate() | FakeLLM() | StrOutputParser()
```

**执行流程**：

```
{"topic": "程序员"}
    ↓ prompt.invoke
"讲一个关于程序员的笑话"
    ↓ llm.invoke
"为什么讲一个关于程序员的笑话好笑？..."
    ↓ parser.invoke
"为什么讲一个关于程序员的笑话好笑？..."  (原样返回)
```

### 场景 2：并行分支

同时执行多个分支，收集结果。

```python
from mini_langchain.schema import RunnableParallel, RunnableLambda

# 对同一输入并行执行多个变换
parallel = RunnableParallel({
    "upper": RunnableLambda(str.upper),
    "lower": RunnableLambda(str.lower),
    "length": RunnableLambda(len),
    "reversed": RunnableLambda(lambda s: s[::-1]),
})

result = parallel.invoke("Hello")
print(result)
# {
#     "upper": "HELLO",
#     "lower": "hello",
#     "length": 5,
#     "reversed": "olleH"
# }
```

**异步并行**（真正并发）：

```python
import asyncio

async def slow_upper(s):
    await asyncio.sleep(0.1)
    return s.upper()

async def slow_lower(s):
    await asyncio.sleep(0.1)
    return s.lower()

parallel = RunnableParallel({
    "upper": RunnableLambda(slow_upper),
    "lower": RunnableLambda(slow_lower),
})

# 同步版：0.2 秒（顺序）
# 异步版：0.1 秒（并行）
result = await parallel.ainvoke("Hello")
```

### 场景 3：Passthrough 保留原始输入

RAG 模式——同时检索和保留问题。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import RunnableParallel, RunnablePassthrough, RunnableLambda

# 模拟检索器
def retriever(query):
    docs = {"猫": "猫是可爱的动物", "狗": "狗是忠诚的动物"}
    return docs.get(query, "未知")

prompt = PromptTemplate("上下文：{context}\n问题：{question}\n回答：")
llm = FakeLLM(response_func=lambda p: f"基于上下文的回答")

# RAG 链
chain = RunnableParallel({
    "context": RunnableLambda(retriever),     # 检索
    "question": RunnablePassthrough(),         # 保留原始问题
}) | prompt | llm

result = chain.invoke("猫")
# 1. RunnableParallel: "猫" → {"context": "猫是可爱的动物", "question": "猫"}
# 2. prompt: {"context": ..., "question": ...} → "上下文：猫是可爱的动物\n问题：猫\n回答："
# 3. llm: → "基于上下文的回答"
```

**关键点**：`RunnablePassthrough()` 把原始输入 `"猫"` 原样传给 `"question"` 分支，让 prompt 能同时拿到 context 和 question。

### 场景 4：dict 语法糖

用 dict 字面量简写 `RunnableParallel`。

```python
from mini_langchain.schema import RunnablePassthrough

# 完整写法
chain = RunnableParallel({
    "context": retriever,
    "question": RunnablePassthrough(),
}) | prompt | llm

# dict 语法糖（等价）
chain = {
    "context": retriever,
    "question": RunnablePassthrough(),
} | prompt | llm
```

**工作原理**：

```python
# Python 看到 {dict} | prompt
# 1. 尝试 dict.__or__(prompt) → dict 没有 __or__（3.9+ 的 | 是 merge，语义不同）
# 2. 回退到 prompt.__ror__({dict})
# 3. Runnable.__ror__ 检测到 other 是 dict，包装为 RunnableParallel
# 4. 返回 RunnableSequence(RunnableParallel({dict}), prompt)
```

这让 RAG 链的写法非常简洁：

```python
chain = {
    "context": retriever,
    "question": RunnablePassthrough(),
} | prompt | llm | parser
```

### 场景 5：Lambda 包装普通函数

在管道中插入普通函数。

```python
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import RunnableLambda

llm = FakeLLM(response_func=lambda p: "  Hello, World!  ")

# 方式 1：显式包装
chain = llm | RunnableLambda(str.strip) | RunnableLambda(str.upper)
result = chain.invoke("input")
print(result)  # "HELLO, WORLD!"

# 方式 2：自动包装（| 运算符自动包装非 Runnable）
chain = llm | str.strip | str.upper
result = chain.invoke("input")
print(result)  # "HELLO, WORLD!"

# 方式 3：lambda 表达式
chain = llm | RunnableLambda(lambda s: s.strip().upper())
result = chain.invoke("input")
print(result)  # "HELLO, WORLD!"
```

**自动包装的便利**：

```python
# 不用 RunnableLambda，直接写函数
chain = llm | str.strip | str.upper | (lambda s: s.split(","))
# 每个函数都被自动包装为 RunnableLambda
```

### 场景 6：复杂组合

并行 + 顺序混合。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import (
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough,
    CommaSeparatedListOutputParser,
)

# 场景：对文本同时生成摘要和关键词，然后合并

text = "人工智能是计算机科学的一个分支..."

# 摘要分支
summary_prompt = PromptTemplate("总结以下文本：{text}")
summary_llm = FakeLLM(response_func=lambda p: "AI的简要总结")

# 关键词分支
keyword_prompt = PromptTemplate("提取关键词：{text}")
keyword_llm = FakeLLM(response_func=lambda p: "AI, 机器学习, 深度学习")
keyword_parser = CommaSeparatedListOutputParser()

# 并行执行两个分支
parallel = RunnableParallel({
    "summary": summary_prompt | summary_llm,
    "keywords": keyword_prompt | keyword_llm | keyword_parser,
    "original": RunnablePassthrough(),
})

# 合并分支结果
merge_prompt = PromptTemplate(
    "摘要：{summary}\n关键词：{keywords}\n原文：{original}"
)
merge_llm = FakeLLM(response_func=lambda p: "合并后的结果")

# 完整链
chain = parallel | merge_prompt | merge_llm

result = chain.invoke({"text": text})
# 1. parallel: {"text": ...} → {
#        "summary": "AI的简要总结",
#        "keywords": ["AI", "机器学习", "深度学习"],
#        "original": {"text": ...}
#    }
# 2. merge_prompt: → "摘要：AI的简要总结\n关键词：[...]\n原文：..."
# 3. merge_llm: → "合并后的结果"
```

**管道结构图**：

```
                ┌→ summary_prompt → summary_llm → "summary"
{text} ────────┤→ keyword_prompt → keyword_llm → keyword_parser → "keywords"
                └→ passthrough → "original"
                                        ↓
                              {summary, keywords, original}
                                        ↓
                              merge_prompt → merge_llm
```

### 场景 7：pipe 链式方法

在不支持运算符重载的环境中使用 LCEL。

```python
# | 运算符写法
chain = prompt | llm | parser

# pipe 方法写法（等价）
chain = prompt.pipe(llm, parser)
# 或
chain = prompt.pipe(llm).pipe(parser)

# 混合使用
chain = (prompt | llm).pipe(parser)
```

`pipe` 适合：

- 模板引擎中（`|` 可能被模板解释）
- 需要动态添加步骤时
- 链式编程风格偏好

### 场景 8：异步管道

全异步执行。

```python
import asyncio
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import StrOutputParser, RunnableParallel, RunnableLambda

async def async_llm_call(prompt_text):
    await asyncio.sleep(0.1)  # 模拟网络延迟
    return f"回答: {prompt_text}"

prompt = PromptTemplate("问题：{question}")
llm = FakeLLM(response_func=async_llm_call)
parser = StrOutputParser()

# 异步链
chain = prompt | llm | parser

# 异步执行
async def main():
    result = await chain.ainvoke({"question": "什么是AI?"})
    print(result)

asyncio.run(main())
```

**异步并行的威力**：

```python
# 并行调用 3 个 LLM
parallel = RunnableParallel({
    "a": prompt | llm_a,
    "b": prompt | llm_b,
    "c": prompt | llm_c,
})

# 同步：0.3 秒（顺序）
# 异步：0.1 秒（并行）
result = await parallel.ainvoke({"question": "..."})
```

---

## 五、优势与局限

### 5.1 LCEL vs 旧式 Chain

| 维度 | LCEL (`a | b | c`) | 旧式 Chain |
|------|-------------------|------------|
| 语法 | `a \| b \| c` | `Chain(a, b, c)` |
| 可读性 | 高（流程一目了然） | 中（需查文档） |
| 类型安全 | ✅ 泛型推断 | ❌ 字典传递 |
| 可组合性 | ✅ 任意组合 | ❌ 固定模式 |
| 可序列化 | ✅ 链即数据 | ❌ 代码 |
| 学习成本 | 低（一个运算符） | 高（多种 Chain） |
| 灵活性 | 高 | 低 |

### 5.2 教学版 vs 官方版

/// comparison | 对比官方实现

| 特性 | 官方 LCEL | 教学版 | 说明 |
|------|:--------:|:------:|------|
| `\|` 管道 | ✅ | ✅ | 核心组合语法 |
| `RunnableParallel` | ✅ | ✅ | 并行分支 |
| `RunnableLambda` | ✅ | ✅ | 函数适配 |
| `RunnablePassthrough` | ✅ | ✅ | 透传 |
| `dict \|` 语法糖 | ✅ | ✅ | 并行简写 |
| 展平优化 | ✅ | ✅ | 避免嵌套 |
| `pipe` 方法 | ✅ | ✅ | 链式调用 |
| `batch` | ✅ | ❌ | 批量执行 |
| `stream` | ✅ | ❌ | 流式输出 |
| `assign` | ✅ | ❌ | dict 追加键 |
| `with_retry` | ✅ | ❌ | 重试 |
| `with_fallbacks` | ✅ | ❌ | 降级 |
| `with_types` | ✅ | ❌ | 类型断言 |
| `map` | ✅ | ❌ | 映射 |
| `filter` | ✅ | ❌ | 过滤 |
| 自动并行优化 | ✅ | ❌ | 分析依赖图 |
| 回调系统 | ✅ | ⚠️ 基础 | 事件钩子 |
| 配置传播 | ✅ | ⚠️ 基础 | config 传递 |

///

### 5.3 教学版的优势

1. **极简**：核心实现 < 400 行，官方数千行
2. **可读**：每个类 < 100 行，逻辑清晰
3. **可教学**：从 Runnable 到 Sequence/Parallel/Lambda，概念递进
4. **无依赖**：仅用标准库

### 5.4 教学版的局限

1. **无 batch/stream**：不支持批量和流式，生产环境必需
2. **无 retry/fallback**：错误处理需手动
3. **无自动并行**：不分析依赖图自动并行化
4. **回调简陋**：仅支持基本回调，无完整事件系统

### 5.5 何时用教学版 / 官方版

| 场景 | 推荐 |
|------|------|
| 学习 LCEL 原理 | 教学版 |
| 理解管道组合 | 教学版 |
| 原型开发 | 教学版或官方版 |
| 生产环境 | 官方版 |
| 需要流式/批量 | 官方版 |
| 需要高可靠性 | 官方版 |

---

## 六、延伸思考

### 6.1 与 Unix 管道对比

```bash
# Unix 管道
cat file.txt | grep "error" | sort | uniq -c | sort -rn
```

```python
# LCEL 管道
chain = load_file | grep_error | sort | uniq_count | sort_reverse
```

| 维度 | Unix 管道 | LCEL 管道 |
|------|-----------|-----------|
| 数据类型 | 文本流 | 任意类型 |
| 执行方式 | 真并行（多进程） | 同步顺序（教学版） |
| 错误处理 | 进程退出码 | 异常抛出 |
| 类型检查 | 无 | 泛型推断 |
| 可组合性 | 命令行 | Python 对象 |

**核心相似点**：都是"前一步输出 = 后一步输入"的线性数据流。

**核心差异**：LCEL 处理任意类型（得益于泛型），Unix 管道只处理文本。

### 6.2 与 RxJS 对比

```typescript
// RxJS 管道
import { of, map, filter } from 'rxjs';

of(1, 2, 3, 4, 5)
  .pipe(
    filter(x => x % 2 === 0),
    map(x => x * 2)
  )
  .subscribe(console.log);  // 4, 8
```

```python
# LCEL 管道
chain = RunnableLambda(lambda x: x) | RunnableLambda(lambda x: x * 2)
result = chain.invoke(5)  # 10
```

| 维度 | RxJS | LCEL |
|------|------|------|
| 数据模型 | 流（Stream） | 单值 |
| 时间语义 | 有（异步、延迟） | 无 |
| 背压 | 支持 | 不需要 |
| 操作符数量 | 100+ | 几个 |
| 适用场景 | 事件流 | LLM 编排 |

**核心差异**：RxJS 处理**时间序列**（流），LCEL 处理**单次调用**。RxJS 的 `pipe` 更强大但也更复杂。

### 6.3 与函数式编程对比

LCEL 的 `|` 本质是**函数组合**：

```python
# 数学函数组合
(f ∘ g ∘ h)(x) = f(g(h(x)))

# LCEL 管道
chain = h | g | f  # 执行顺序：h → g → f
chain.invoke(x)    # = f(g(h(x)))
```

| 维度 | 函数式组合 | LCEL |
|------|-----------|------|
| 语法 | `f ∘ g` 或 `compose(f, g)` | `g \| f` |
| 方向 | 右到左 | 左到右 |
| 类型 | 函数 | Runnable |
| 可观测 | 无 | 有（回调、配置） |

LCEL 的 `|` 是**左到右**的函数组合，更符合阅读习惯。

### 6.4 为什么 LCEL 是左结合？

Python 的 `|` 是**左结合**运算符：

```python
a | b | c  # 解析为 (a | b) | c
```

这对 LCEL 是**正合适**的：

```python
# 左结合：(prompt | llm) | parser
# 1. prompt | llm → RunnableSequence(prompt, llm)
# 2. ... | parser → RunnableSequence(prompt, llm, parser)  [展平]
```

如果是右结合：

```python
# 右结合：prompt | (llm | parser)
# 1. llm | parser → RunnableSequence(llm, parser)
# 2. prompt | ... → RunnableSequence(prompt, RunnableSequence(llm, parser))  [嵌套]
```

左结合 + 展平 = 最优组合方式。

### 6.5 面试题

**Q1：`a | b | c` 在 Python 中如何求值？**

A：`|` 是左结合运算符，`a | b | c` 解析为 `(a | b) | c`。求值步骤：

1. `a.__or__(b)` → `RunnableSequence(a, b)`
2. `RunnableSequence(a, b).__or__(c)` → `RunnableSequence(a, b, c)`（展平）

**Q2：为什么 `RunnableSequence` 要重写 `__or__`？**

A：为了**展平优化**。如果不重写，用基类的 `__or__`，`(a | b) | c` 会变成 `RunnableSequence(RunnableSequence(a, b), c)`，嵌套结构。重写后展平为 `RunnableSequence(a, b, c)`，单层结构，更高效更易调试。

**Q3：`{"key": runnable} | prompt` 为什么能工作？**

A：Python 的 `|` 运算符规则：先尝试 `dict.__or__(prompt)`，dict 没有 `__or__`（3.9+ 的 `|` 是 merge，返回 `NotImplemented` 给非 dict），回退到 `prompt.__ror__({"key": runnable})`。`Runnable.__ror__` 检测到 dict，包装为 `RunnableParallel`。

**Q4：`RunnableParallel.invoke` 是真正并行的吗？**

A：教学版的同步 `invoke` 是**顺序执行**的（字典推导式从左到右）。异步 `ainvoke` 用 `asyncio.gather` 实现真正并行。官方版的同步 `invoke` 用线程池实现真正并行。

**Q5：`RunnableLambda` 为什么要处理协程？**

A：为了支持异步函数。`ainvoke` 中检查 `asyncio.iscoroutine(result)`，如果是协程则 `await`。这让同一个 `RunnableLambda` 既能包装同步函数，又能包装异步函数。

**Q6：`RunnablePassthrough` 和 `RunnableLambda(lambda x: x)` 有什么区别？**

A：功能上完全等价，都原样返回输入。`RunnablePassthrough` 是**语义化命名**——名字即文档，表达"透传"意图。`RunnableLambda(lambda x: x)` 需要读者理解 lambda 才知道意图。

**Q7：为什么 `Runnable.__or__` 中要延迟导入？**

A：避免**循环导入**。`runnable.py` 被 `runnable_sequence.py`、`runnable_parallel.py`、`runnable_lambda.py` 导入。如果 `runnable.py` 在顶部导入这些模块，会形成循环。延迟导入（在方法内部导入）打破循环。

### 6.8 练习题

**练习 1**：实现一个 `RunnableBranch`，根据输入条件选择不同分支执行。

```python
class RunnableBranch(Runnable[Input, Output]):
    def __init__(self, branches: list[tuple[Callable, Runnable]], default: Runnable = None):
        self.branches = branches
        self.default = default

    def invoke(self, input, config=None):
        for condition, runnable in self.branches:
            if condition(input):
                return runnable.invoke(input, config)
        if self.default:
            return self.default.invoke(input, config)
        raise ValueError("无匹配分支且无默认分支")
```

**练习 2**：实现一个 `RunnableRetry`，在失败时自动重试。

```python
class RunnableRetry(Runnable[Input, Output]):
    def __init__(self, runnable: Runnable, max_retries: int = 3):
        self.runnable = runnable
        self.max_retries = max_retries

    def invoke(self, input, config=None):
        for attempt in range(self.max_retries):
            try:
                return self.runnable.invoke(input, config)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                print(f"第 {attempt + 1} 次失败: {e}，重试中...")
```

**练习 3**：解释为什么 `(a | b) | c` 和 `a | (b | c)` 在 LCEL 中结果不同（不考虑展平）。

A：

- `(a | b) | c` → `RunnableSequence(RunnableSequence(a, b), c)` —— 外层是 2 步
- `a | (b | c)` → `RunnableSequence(a, RunnableSequence(b, c))` —— 外层是 2 步

执行结果相同（都是 `c(b(a(x)))`），但**结构不同**。展平后都变成 `RunnableSequence(a, b, c)`，结构也相同。

**练习 4**：用 LCEL 实现一个 MapReduce 模式。

```python
# Map：对每个元素应用 llm
# Reduce：合并所有结果
map_step = RunnableLambda(lambda items: [llm.invoke(item) for item in items])
reduce_step = RunnableLambda(lambda results: "\n".join(results))

mapreduce = map_step | reduce_step
result = mapreduce.invoke(["问题1", "问题2", "问题3"])
```

**练习 5**：为什么 `RunnableSequence` 要求至少 2 个步骤？

A：因为 1 步的"序列"没有意义——直接用那个 Runnable 即可。要求至少 2 步避免了 `RunnableSequence(a)` 这种冗余结构，保持链的最简表示。

---

## 七、最佳实践

### 7.1 何时用 LCEL

```
需要组合多个组件？
├── 否 → 直接用单个组件
└── 是 → 需要并行分支？
    ├── 是 → RunnableParallel 或 dict 语法糖
    └── 否 → 需要顺序执行？
        ├── 是 → | 管道
        └── 否 → 需要条件分支？
            ├── 是 → RunnableBranch（自定义）或 RouterChain
            └── 否 → 重新审视需求
```

### 7.2 命名与可读性

```python
# ❌ 不清晰：lambda 太多
chain = llm | (lambda x: x.strip()) | (lambda x: x.upper()) | (lambda x: x.split())

# ✅ 清晰：用有名字的函数或 RunnableLambda
def clean_output(s: str) -> str:
    return s.strip().upper()

chain = llm | RunnableLambda(clean_output) | RunnableLambda(str.split)

# ✅ 更清晰：用 StrOutputParser 等语义化组件
chain = llm | StrOutputParser()  # 如果只需要字符串
```

### 7.3 调试技巧

#### 技巧 1：打印链结构

```python
chain = prompt | llm | parser
print(repr(chain))
# PromptTemplate() | FakeLLM() | StrOutputParser()
```

#### 技巧 2：插入调试节点

```python
def debug_print(x):
    print(f"中间结果: {x}")
    return x

chain = prompt | llm | RunnableLambda(debug_print) | parser
```

#### 技巧 3：逐步执行

```python
# 不用 chain.invoke，逐步执行
step1 = prompt.invoke({"topic": "猫"})
print(f"prompt 输出: {step1}")

step2 = llm.invoke(step1)
print(f"llm 输出: {step2}")

step3 = parser.invoke(step2)
print(f"parser 输出: {step3}")
```

### 7.4 常见陷阱

#### 陷阱 1：类型不匹配

```python
# prompt: dict → str
# llm: str → str
# parser: str → list[str]

# ❌ 类型不匹配：llm 的输出 str 不能作为 prompt 的输入 dict
chain = llm | prompt  # 运行时会出错

# ✅ 正确顺序
chain = prompt | llm | parser
```

#### 陷阱 2：忘记 RunnablePassthrough

```python
# ❌ 丢失原始输入
chain = RunnableParallel({
    "context": retriever,
}) | prompt | llm
# prompt 需要 {context, question}，但只有 {context}

# ✅ 保留原始输入
chain = RunnableParallel({
    "context": retriever,
    "question": RunnablePassthrough(),
}) | prompt | llm
```

#### 陷阱 3：误以为同步并行

```python
parallel = RunnableParallel({"a": llm1, "b": llm2})

# ❌ 误以为并行：实际是顺序（教学版）
parallel.invoke(input)

# ✅ 真正并行：用异步
await parallel.ainvoke(input)
```

### 7.5 性能考虑

- **展平优化**：`a | b | c` 是单层 `RunnableSequence(a, b, c)`，无递归
- **同步并行**：教学版的 `RunnableParallel.invoke` 是顺序的，不要期待并行加速
- **异步并行**：`ainvoke` 用 `asyncio.gather` 实现真正并行
- **Lambda 开销**：`RunnableLambda` 包装有微小开销，但对 LLM 应用可忽略

---

## 八、总结

LCEL 是 Mini-LangChain 的**核心设计**。它通过三个抽象实现声明式编排：

| 抽象 | 作用 | 一句话 |
|------|------|--------|
| `Runnable` | 统一接口 | 所有组件都是 `input → output` |
| `RunnableSequence` | 顺序组合 | `a \| b \| c` 依次执行 |
| `RunnableParallel` | 并行组合 | 同时执行多个分支 |
| `RunnableLambda` | 函数适配 | 让普通函数参与管道 |
| `RunnablePassthrough` | 透传 | 保留原始输入 |

核心设计决策：

1. **统一抽象**：所有组件继承 `Runnable`，都能用 `|` 组合
2. **管道运算符**：`|` 实现声明式组合，流程即数据
3. **展平优化**：`a | b | c` 展平为单层序列，避免嵌套
4. **自动包装**：普通函数自动包装为 `RunnableLambda`
5. **dict 语法糖**：`{dict} | runnable` 自动转为 `RunnableParallel`

LCEL 的设计哲学：

> **用一种组合方式（管道）表达所有编排，而非为每种编排写一个类。**

这是从"类爆炸"到"组合自由"的关键转变。理解了 LCEL，你就理解了现代 LLM 编排的核心范式——无论是 LangChain、LangGraph 还是其他框架，这个范式都成立。

---

/// note | 下一步
阅读 [3.2 LLMChain](03_llm_chain.md) 了解经典链与路由链，或前往 [第四章 · 记忆](04_memory.md)。
///
