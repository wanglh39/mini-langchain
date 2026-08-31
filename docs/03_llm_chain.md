# 3.2 LLMChain 与编排链

> LLMChain、SequentialChain、RouterChain——三种编排方式的对比与选择，以及 LLMChain 从核心到语法糖的演变。

---

## 一、设计动机

### 1.1 LLMChain 的历史角色

在 LangChain 早期（2022 年），`LLMChain` 是**最核心的类**。它组合了三个最常用的组件：

1. **PromptTemplate** — 将变量格式化为提示词
2. **LLM** — 调用模型生成回复
3. **OutputParser** — 将回复结构化

这三者的组合是 LLM 应用最基础的模式：

```python
# 旧式 API（2022 年）
chain = LLMChain(
    prompt=PromptTemplate("讲一个关于{topic}的笑话"),
    llm=OpenAI(),
    output_parser=StrOutputParser(),
)
result = chain.run(topic="猫")
```

当时没有 LCEL，每种组合都需要一个专门的类。`LLMChain` 就是"prompt + llm + parser"这个组合的封装。

### 1.2 三种编排需求

随着应用复杂化，出现了三种编排需求：

| 需求 | 解决方案 | 语法 | 时代 |
|------|---------|------|------|
| 单步：Prompt → LLM → Parser | `LLMChain` | `LLMChain(prompt, llm, parser)` | 2022 初 |
| 多步：顺序执行多个链 | `SequentialChain` | `SequentialChain(chains=[...])` | 2022 中 |
| 分支：根据输入选择不同链 | `RouterChain` | `RouterChain(routes={...})` | 2022 中 |

每种需求催生一个类。这是**命令式编排**时代——每种组合方式都是一个专门的类。

### 1.3 LCEL 的颠覆

2023 年，LangChain 引入 LCEL（LangChain Expression Language）。LCEL 的核心洞察：

> **所有组件本质上都是 `input → output` 的函数，用管道 `|` 就能表达所有编排。**

```python
# LCEL 时代：一行代替一个类
chain = prompt | llm | parser
```

这让 `LLMChain` 退化为**语法糖**——它的内部实现就是 `prompt | llm | parser`：

```python
# LLMChain 方式（旧式）
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)

# LCEL 方式（新式，完全等价）
chain = prompt | llm | parser
```

### 1.4 从必要到语法糖的演变

`LLMChain` 的角色演变：

```
2022 初  LLMChain 是核心类，唯一组合方式
         ↓
2023 中  LCEL 引入，prompt | llm | parser 成为推荐方式
         ↓
2023 末  LLMChain 标记为 deprecated
         ↓
2024 初  LLMChain 保留为语法糖，方便旧代码迁移
         ↓
2024 末  官方推荐完全用 LCEL，LLMChain 仅为兼容
```

**保留 LLMChain 的教学价值**：

1. **对比旧式 API 和 LCEL**：理解设计进步
2. **迁移过渡**：为从旧版 LangChain 迁移的用户提供熟悉接口
3. **展示设计演进**：从"专门类"到"通用管道"的范式转变

### 1.5 为什么不直接删除 LLMChain？

```python
# 有些场景 LLMChain 的写法更清晰
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)

# 等价的 LCEL
chain = prompt | llm | parser
```

对于**简单场景**，两者清晰度相当。但对于：

- **教学材料**：`LLMChain` 显式列出三个组件，初学者更容易理解
- **旧代码迁移**：`LLMChain(...)` → `prompt | llm | parser` 是机械替换
- **API 兼容**：大量旧代码依赖 `LLMChain` 接口

所以 `LLMChain` 作为**语法糖**保留，而非删除。

---

## 二、架构设计

### 2.1 LLMChain 类图

```mermaid
classDiagram
    class Runnable~Input, Output~ {
        +invoke(input, config) Output
        +ainvoke(input, config) Output
    }

    class LLMChain {
        -prompt: PromptTemplate
        -llm: BaseLLM
        -output_parser: BaseOutputParser
        -_chain: RunnableSequence
        +invoke(input, config) Any
        +ainvoke(input, config) Any
        +input_keys: list~str~
    }

    class PromptTemplate {
        +invoke(input) str
        -input_variables: list~str~
    }

    class BaseLLM {
        +invoke(input) str
    }

    class BaseOutputParser {
        +invoke(input) Any
    }

    class RunnableSequence {
        -steps: tuple~Runnable~
        +invoke(input, config) Output
    }

    Runnable <|-- LLMChain
    LLMChain ..> PromptTemplate : 持有
    LLMChain ..> BaseLLM : 持有
    LLMChain ..> BaseOutputParser : 持有
    LLMChain ..> RunnableSequence : 内部委托
```

**关键设计**：`LLMChain` 内部持有一个 `RunnableSequence`（即 `prompt | llm | parser`），`invoke` 委托给这个内部链。这是**委托模式**——`LLMChain` 不自己实现执行逻辑，而是委托给 LCEL 链。

### 2.2 内部用 LCEL 实现

```python
class LLMChain(Runnable[dict[str, Any], Any]):
    def __init__(self, prompt, llm, output_parser=None):
        self.prompt = prompt
        self.llm = llm
        self.output_parser = output_parser or StrOutputParser()
        # 内部用 LCEL 组合——这就是 LLMChain 的全部执行逻辑
        self._chain = prompt | llm | self.output_parser

    def invoke(self, input, config=None):
        return self._chain.invoke(input, config)  # 委托
```

**这 30 行代码就是 LLMChain 的全部**。对比官方版 LLMChain 的 200+ 行（含回调、内存、停止条件等），教学版极简，因为 LCEL 已经处理了组合逻辑。

### 2.3 三种链的架构对比

```mermaid
graph TB
    subgraph "LLMChain (单步)"
        L1["Prompt"] --> L2["LLM"] --> L3["Parser"]
    end

    subgraph "SequentialChain (多步)"
        S1["Chain 1"] --> S2["Chain 2"] --> S3["Chain 3"]
    end

    subgraph "RouterChain (分支)"
        R0{"router_func"} --> R1["Chain A"]
        R0 --> R2["Chain B"]
        R0 --> R3["Chain C"]
    end

    style L1 fill:#e1f5fe
    style S1 fill:#fff3e0
    style R0 fill:#f3e5f5,stroke-width:2px
```

| 链 | 数据流 | 组合方式 | 适用场景 |
|----|--------|----------|----------|
| `LLMChain` | 线性：prompt → llm → parser | 单步 | 最基础的 LLM 调用 |
| `SequentialChain` | 累积：共享上下文字典 | 多步顺序 | 多步共享中间结果 |
| `RouterChain` | 分发：根据输入选择链 | 动态分支 | 条件路由 |

### 2.4 与旧版 API 对比

```python
# ──────── 旧版 API (2022) ────────
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.llms import OpenAI

chain = LLMChain(
    prompt=PromptTemplate(template="...", input_variables=["topic"]),
    llm=OpenAI(temperature=0.7),
)
result = chain.run(topic="猫")  # .run() 方法

# ──────── LCEL API (2023+) ────────
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

chain = PromptTemplate.from_template("...") | ChatOpenAI(temperature=0.7)
result = chain.invoke({"topic": "猫"})  # .invoke() 方法
```

**API 差异**：

| 维度 | 旧版 | LCEL |
|------|------|------|
| 组合方式 | `LLMChain(prompt=, llm=)` | `prompt \| llm` |
| 执行方法 | `.run(**kwargs)` | `.invoke(dict)` |
| 输入格式 | 关键字参数 | 字典 |
| 输出格式 | 字符串（默认） | 取决于管道末尾 |
| 类型安全 | 无 | 泛型推断 |

### 2.5 LLMChain 在生态中的位置

```
┌─────────────────────────────────────────┐
│           用户代码                       │
│  chain = LLMChain(...) 或 prompt|llm    │
├─────────────────────────────────────────┤
│           LLMChain (语法糖)              │
│  内部委托给 LCEL                        │
├─────────────────────────────────────────┤
│           LCEL (Runnable 管道)           │
│  prompt | llm | parser                  │
├─────────────────────────────────────────┤
│           组件层                         │
│  Prompt / LLM / Parser / Retriever     │
└─────────────────────────────────────────┘
```

`LLMChain` 是**薄封装层**——它不增加功能，只提供熟悉的 API。真正的执行逻辑在 LCEL 层。

---

## 三、关键源码解析

### 3.1 完整源码

```python
"""LLMChain —— Prompt + LLM + OutputParser 的封装。

设计动机:
    LLMChain 是旧版 LangChain 最核心的类，组合了三个最常用的组件:
    1. PromptTemplate — 将变量格式化为提示词
    2. LLM — 调用模型生成回复
    3. OutputParser — 将回复结构化

    在 LCEL 时代，LLMChain 退化为**语法糖**——
    它的内部实现就是 ``prompt | llm | parser``。

    保留它的教学价值:
    - 对比旧版 API 和 LCEL 的差异
    - 为从旧版 LangChain 迁移的用户提供熟悉接口
    - 展示"LCEL 让专门的 Chain 子类变得不必要"这一设计进步

架构设计:
    LLMChain(Runnable[dict, Any])
        ├── prompt: PromptTemplate      # 提示词模板
        ├── llm: BaseLLM                # 模型
        ├── output_parser: BaseOutputParser  # 输出解析器
        └── _chain = prompt | llm | parser   # 内部用 LCEL 实现

对比官方 LangChain:
    官方版 LLMChain 有 ~200 行代码（含回调、内存、停止条件等）。
    本教学版仅 30 行，因为 LCEL 已经处理了组合逻辑。
    这正是 LCEL 的设计目标：让专门的 Chain 类变得精简甚至不必要。
"""

from __future__ import annotations

from typing import Any

from mini_langchain.llms.base import BaseLLM
from mini_langchain.prompts.base import PromptTemplate
from mini_langchain.schema.output_parser import BaseOutputParser, StrOutputParser
from mini_langchain.schema.runnable import Runnable, RunnableConfig


class LLMChain(Runnable[dict[str, Any], Any]):
    """Prompt + LLM + OutputParser 的封装。

    用法::

        from mini_langchain.prompts import PromptTemplate
        from mini_langchain.llms import FakeLLM
        from mini_langchain.chains import LLMChain

        chain = LLMChain(
            prompt=PromptTemplate("讲一个关于{topic}的笑话"),
            llm=FakeLLM(response_func=lambda p: f"笑话: {p}"),
        )
        result = chain.invoke({"topic": "猫"})

    等价的 LCEL 写法（推荐）::

        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"topic": "猫"})
    """

    def __init__(
        self,
        prompt: PromptTemplate,
        llm: BaseLLM,
        output_parser: BaseOutputParser[Any] | None = None,
    ) -> None:
        self.prompt = prompt
        self.llm = llm
        self.output_parser: BaseOutputParser[Any] = output_parser or StrOutputParser()
        # 内部用 LCEL 组合——这就是 LLMChain 的全部执行逻辑
        self._chain: Runnable[Any, Any] = prompt | llm | self.output_parser

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> Any:
        """执行链：prompt → llm → parser。

        等价于 ``(prompt | llm | parser).invoke(input)``。
        """
        return self._chain.invoke(input, config)

    async def ainvoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> Any:
        """异步执行链。"""
        return await self._chain.ainvoke(input, config)

    @property
    def input_keys(self) -> list[str]:
        """链的输入变量名（来自 prompt）。"""
        return self.prompt.input_variables

    def __repr__(self) -> str:
        return f"LLMChain(prompt={self.prompt!r}, llm={self.llm!r})"
```

### 3.2 逐段解析

#### `__init__`：构造与内部链组装

```python
def __init__(self, prompt, llm, output_parser=None):
    self.prompt = prompt
    self.llm = llm
    self.output_parser = output_parser or StrOutputParser()
    # 内部用 LCEL 组合
    self._chain = prompt | llm | self.output_parser
```

**关键点**：

1. **`output_parser or StrOutputParser()`**：如果没传解析器，默认用 `StrOutputParser`。这是**默认参数模式**——提供合理默认值。

2. **`self._chain = prompt | llm | self.output_parser`**：这是 LLMChain 的**核心**。用 LCEL 管道组装三个组件，创建内部的 `RunnableSequence`。

3. **`self._chain` 以 `_` 开头**：表示是内部实现细节，外部不应直接访问。

**对比：如果没有 LCEL，LLMChain 需要自己实现执行逻辑**：

```python
# 假想的"无 LCEL"版本
class LLMChainNoLCEL:
    def __init__(self, prompt, llm, output_parser=None):
        self.prompt = prompt
        self.llm = llm
        self.output_parser = output_parser or StrOutputParser()

    def invoke(self, input, config=None):
        # 需要自己写执行逻辑
        prompt_text = self.prompt.invoke(input, config)
        llm_output = self.llm.invoke(prompt_text, config)
        result = self.output_parser.invoke(llm_output, config)
        return result

    async def ainvoke(self, input, config=None):
        # 还要自己写异步版本
        prompt_text = await self.prompt.ainvoke(input, config)
        llm_output = await self.llm.ainvoke(prompt_text, config)
        result = await self.output_parser.ainvoke(llm_output, config)
        return result
```

LCEL 版本只需 `self._chain.invoke(input)`，执行逻辑由 `RunnableSequence` 统一处理。**这就是 LCEL 的价值——让专门的 Chain 类变得精简甚至不必要**。

#### `invoke`：委托给内部链

```python
def invoke(self, input, config=None):
    return self._chain.invoke(input, config)
```

**委托模式**：`LLMChain.invoke` 不做任何事，直接委托给 `self._chain.invoke`。

这是**委托模式**（Delegation Pattern）的体现：

```python
# LLMChain 是"门面"，真正干活的是 _chain
llm_chain.invoke(input)
  → self._chain.invoke(input)
    → RunnableSequence.invoke(input)
      → prompt.invoke(input) → llm.invoke(...) → parser.invoke(...)
```

#### `ainvoke`：异步委托

```python
async def ainvoke(self, input, config=None):
    return await self._chain.ainvoke(input, config)
```

异步版本同样委托。注意 `await`——`_chain.ainvoke` 是协程，需要 await。

#### `input_keys`：输入变量

```python
@property
def input_keys(self) -> list[str]:
    return self.prompt.input_variables
```

返回 prompt 需要的变量名。这是**旧版 API 的残留**——旧版用 `input_keys` / `output_keys` 做类型检查。LCEL 版本用泛型代替，但 `input_keys` 保留用于兼容。

```python
chain = LLMChain(prompt=PromptTemplate("关于{topic}"), llm=llm)
print(chain.input_keys)  # ["topic"]
```

### 3.3 `invoke` 方法与 LCEL 等价性证明

**定理**：`LLMChain(prompt, llm, parser).invoke(input)` ≡ `(prompt | llm | parser).invoke(input)`

**证明**：

```python
# LLMChain 的 invoke
def invoke(self, input, config=None):
    return self._chain.invoke(input, config)

# self._chain 的定义
self._chain = prompt | llm | self.output_parser
# 即 RunnableSequence(prompt, llm, parser)

# RunnableSequence 的 invoke
def invoke(self, input, config=None):
    result = input
    for step in self.steps:  # (prompt, llm, parser)
        result = step.invoke(result, config)
    return result

# 展开循环
result = prompt.invoke(input, config)
result = llm.invoke(result, config)
result = parser.invoke(result, config)
return result

# 而 (prompt | llm | parser).invoke(input) 展开后完全相同
# ∴ LLMChain.invoke(input) ≡ (prompt | llm | parser).invoke(input)  ∎
```

**这意味着**：`LLMChain` 不增加任何功能，只是 `(prompt | llm | parser)` 的语法糖。两者可以互相替换：

```python
# 这两种写法完全等价
chain1 = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
chain2 = prompt | llm | parser

# 执行结果相同
assert chain1.invoke(input) == chain2.invoke(input)
```

### 3.4 时序图：LLMChain.invoke 的执行流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant L as LLMChain
    participant S as RunnableSequence
    participant P as PromptTemplate
    participant M as LLM
    participant O as OutputParser

    U->>L: invoke({"topic": "猫"})
    L->>S: _chain.invoke({"topic": "猫"})
    S->>P: invoke({"topic": "猫"})
    P-->>S: "讲一个关于猫的笑话"
    S->>M: invoke("讲一个关于猫的笑话")
    M-->>S: "为什么猫好笑？..."
    S->>O: invoke("为什么猫好笑？...")
    O-->>S: "为什么猫好笑？..."
    S-->>L: "为什么猫好笑？..."
    L-->>U: "为什么猫好笑？..."
```

**注意**：`LLMChain` 只是转发，真正的工作在 `RunnableSequence`。

---

## 四、实际应用场景

### 场景 1：基础笑话生成

最简单的 LLMChain 用法。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.chains import LLMChain

prompt = PromptTemplate("讲一个关于{topic}的笑话")
llm = FakeLLM(response_func=lambda p: f"为什么{p}好笑？因为它自己就很好笑！")

# 用 LLMChain
chain = LLMChain(prompt=prompt, llm=llm)
result = chain.invoke({"topic": "程序员"})
print(result)
# "为什么讲一个关于程序员的笑话好笑？因为它自己就很好笑！"

# 等价的 LCEL
chain_lcel = prompt | llm
result_lcel = chain_lcel.invoke({"topic": "程序员"})
assert result == result_lcel
```

### 场景 2：带输出解析器的信息抽取

用 Pydantic 解析器获取结构化数据。

```python
from pydantic import BaseModel
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.chains import LLMChain
from mini_langchain.schema import PydanticOutputParser


class Person(BaseModel):
    name: str
    age: int
    occupation: str


parser = PydanticOutputParser(pydantic_object=Person)
prompt = PromptTemplate(
    "从文本提取人物信息。\n{format_instructions}\n文本：{text}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)
llm = FakeLLM(response_func=lambda p: '{"name": "小明", "age": 25, "occupation": "工程师"}')

chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
person = chain.invoke({"text": "小明，25岁，工程师"})
print(person)
# Person(name='小明', age=25, occupation='工程师')
print(person.name, person.age)  # '小明' 25
```

### 场景 3：翻译链

将翻译任务封装为 LLMChain。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.chains import LLMChain

prompt = PromptTemplate("将以下{text}翻译为{target_language}：\n{text}")
llm = FakeLLM(response_func=lambda p: f"翻译结果：{p}")

translate_chain = LLMChain(prompt=prompt, llm=llm)

result = translate_chain.invoke({
    "text": "Hello, world!",
    "target_language": "中文",
})
print(result)
```

### 场景 4：多链顺序执行（SequentialChain）

当多个链需要共享中间结果时，用 `SequentialChain`。

```python
from mini_langchain.chains import SequentialChain
from mini_langchain.schema import RunnableLambda

# 场景：step1 生成摘要，step2 基于摘要生成标题，step3 基于摘要和标题生成标签
seq = SequentialChain(
    chains=[
        # step1: 输入 {input} → 输出 {summary}
        RunnableLambda(lambda ctx: {"summary": f"摘要：{ctx['input']}"}),
        # step2: 读取 {summary} → 输出 {title}
        RunnableLambda(lambda ctx: {"title": f"标题：{ctx['summary']}"}),
        # step3: 同时读取 {summary} 和 {title} → 输出 {tags}
        RunnableLambda(lambda ctx: {"tags": f"标签：{ctx['summary']} + {ctx['title']}"}),
    ],
    input_variables=["input"],
    output_variables=["tags"],
)

result = seq.invoke({"input": "一段文本"})
print(result)
# {"tags": "标签：摘要：一段文本 + 标题：摘要：一段文本"}
```

**与 LCEL 的关键差异**：

```python
# LCEL：step3 只能收到 step2 的输出
chain = step1 | step2 | step3
# step3 收到的是 step2 的输出，无法直接访问 step1 的输出

# SequentialChain：step3 可以读取所有前序结果
seq = SequentialChain(chains=[step1, step2, step3], ...)
# step3 收到的是 {step1的结果, step2的结果}，可以访问所有
```

### 场景 5：条件路由（RouterChain）

根据输入动态选择不同链。

```python
from mini_langchain.chains import RouterChain
from mini_langchain import PromptTemplate, FakeLLM

# 两个不同的链
math_prompt = PromptTemplate("计算：{question}")
math_llm = FakeLLM(response_func=lambda p: f"计算结果：{p}")
math_chain = math_prompt | math_llm

chat_prompt = PromptTemplate("聊天：{question}")
chat_llm = FakeLLM(response_func=lambda p: f"聊天回复：{p}")
chat_chain = chat_prompt | chat_llm

# 路由函数：根据问题类型选择链
def router_func(input):
    question = input["question"]
    if any(kw in question for kw in ["计算", "求", "等于"]):
        return "math"
    return "chat"

router = RouterChain(
    routes={"math": math_chain, "chat": chat_chain},
    router_func=router_func,
)

# 测试
result1 = router.invoke({"question": "计算 1+1"})
print(result1)  # 走 math_chain

result2 = router.invoke({"question": "你好"})
print(result2)  # 走 chat_chain
```

### 场景 6：带默认路由的 RouterChain

```python
from mini_langchain.chains import RouterChain

general_chain = PromptTemplate("通用：{question}") | FakeLLM()

router = RouterChain(
    routes={
        "math": math_chain,
        "chat": chat_chain,
        "default": general_chain,
    },
    router_func=classify,  # 可能返回未预料的键
    default_key="default",  # 兜底
)

# 即使 classify 返回未知的键，也走 default
result = router.invoke({"question": "未知类型的问题"})
```

### 场景 7：LLMChain 与 LCEL 互转

展示两者的等价性。

```python
from mini_langchain.chains import LLMChain
from mini_langchain.schema import StrOutputParser

prompt = PromptTemplate("关于{topic}")
llm = FakeLLM(response_func=lambda p: f"回答：{p}")

# LLMChain → LCEL
chain1 = LLMChain(prompt=prompt, llm=llm)
# 内部：chain1._chain = prompt | llm | StrOutputParser()

# LCEL（等价）
chain2 = prompt | llm | StrOutputParser()

# 执行结果完全相同
input_data = {"topic": "猫"}
assert chain1.invoke(input_data) == chain2.invoke(input_data)

# 可以从 LLMChain 提取内部的 LCEL 链
internal_chain = chain1._chain
print(repr(internal_chain))
# PromptTemplate() | FakeLLM() | StrOutputParser()
```

---

## 五、优势与局限

### 5.1 LLMChain 的优势

1. **API 熟悉**：旧版 LangChain 用户无需学习新概念
2. **显式组件**：`LLMChain(prompt=, llm=, output_parser=)` 明确列出三个组件
3. **默认解析器**：不传 `output_parser` 时默认用 `StrOutputParser`
4. **`input_keys` 属性**：方便检查链需要什么输入

### 5.2 LLMChain 的局限

1. **冗余**：`LLMChain(prompt, llm, parser)` 比 `prompt | llm | parser` 更长
2. **不灵活**：只能组合 prompt + llm + parser，不能加其他组件
3. **不组合**：`LLMChain` 之间难以用 `|` 组合（虽然技术上可以）
4. **已 deprecated**：官方不推荐，未来可能移除

### 5.3 LLMChain vs LCEL

| 维度 | `LLMChain` | `prompt \| llm \| parser` |
|------|-----------|---------------------------|
| 代码长度 | 较长 | 简洁 |
| 可读性 | 显式组件 | 流程一目了然 |
| 灵活性 | 固定三组件 | 任意组件组合 |
| 可组合性 | 难以嵌套 | 天然可组合 |
| 类型安全 | 弱 | 强（泛型） |
| 官方推荐 | ❌ deprecated | ✅ 推荐 |
| 学习成本 | 低（熟悉） | 低（一个运算符） |

### 5.4 三种链对比

| 维度 | LCEL (`\|`) | LLMChain | SequentialChain | RouterChain |
|------|:-----------:|:--------:|:---------------:|:-----------:|
| 复杂度 | 最低 | 低 | 中 | 中 |
| 灵活性 | 中 | 低 | 高 | 高 |
| 数据流 | 线性 | 线性 | 上下文累积 | 动态分发 |
| 类型安全 | ✅ | ✅ | ❌ | ❌ |
| 官方推荐 | ✅ | 兼容 | ❌ deprecated | ✅ |
| 适用场景 | 大多数 | 旧版兼容 | 多输入汇聚 | 条件分支 |

### 5.5 教学版 vs 官方版

/// comparison | 对比官方实现

| 特性 | 官方 | 教学版 | 说明 |
|------|:----:|:------:|------|
| `LLMChain` | ✅ deprecated | ✅ | 语法糖 |
| `SequentialChain` | ✅ deprecated | ✅ | 上下文字典 |
| `RouterChain` | ✅ | ✅ | 动态路由 |
| `TransformChain` | ✅ | ❌ | 流变换 |
| `AnalyzeDocumentChain` | ✅ | ❌ | 文档分析 |
| `MapReduceChain` | ✅ | ❌ | MapReduce |
| 多 Agent 编排 | ✅ (LangGraph) | ❌ | P6 阶段 |
| 回调系统 | ✅ 完整 | ⚠️ 基础 | 事件钩子 |
| 内存集成 | ✅ | ❌ | 对话记忆 |
| 停止条件 | ✅ | ❌ | 提前终止 |

官方已将 `SequentialChain` 和 `LLMChain` 标记为 deprecated，推荐用 LCEL 和 LangGraph 替代。

///

---

## 六、延伸思考

### 6.1 为什么 LLMChain 被 deprecated？

**根本原因**：LCEL 让 `LLMChain` 变得**不必要**。

```python
# LLMChain 做的事
LLMChain(prompt, llm, parser).invoke(input)

# 等价于
(prompt | llm | parser).invoke(input)
```

既然 `prompt | llm | parser` 完全等价且更简洁，`LLMChain` 就没有存在必要。它的功能被 LCEL 完全覆盖。

**具体原因**：

1. **冗余**：LCEL 已经提供了等价且更通用的组合方式
2. **限制**：`LLMChain` 只能组合三个固定组件，LCEL 可以组合任意组件
3. **维护负担**：保留 `LLMChain` 需要维护额外代码和文档
4. **教学误导**：新用户学 `LLMChain` 而非 LCEL，走弯路

### 6.2 迁移到 LCEL

**从 LLMChain 迁移**：

```python
# 旧
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
result = chain.run(topic="猫")  # 或 chain({"topic": "猫"})

# 新
chain = prompt | llm | parser
result = chain.invoke({"topic": "猫"})
```

**迁移规则**：

| 旧式 | 新式 |
|------|------|
| `LLMChain(prompt=, llm=)` | `prompt \| llm` |
| `LLMChain(prompt=, llm=, output_parser=)` | `prompt \| llm \| parser` |
| `chain.run(**kwargs)` | `chain.invoke(kwargs)` |
| `chain(kwargs)` | `chain.invoke(kwargs)` |
| `chain.apply([...])` | `chain.batch([...])` |
| `chain.predict(topic="猫")` | `chain.invoke({"topic": "猫"})` |

**从 SequentialChain 迁移**：

```python
# 旧
seq = SequentialChain(chains=[c1, c2, c3], input_variables=["x"], output_variables=["y"])

# 新（如果每步只依赖前一步）
chain = c1 | c2 | c3

# 新（如果需要共享中间结果，用 RunnableParallel 或自定义）
# SequentialChain 的某些用法无法直接迁移，需要重构
```

### 6.3 SequentialChain 的独特价值

尽管 `SequentialChain` 被 deprecated，它有一个 LCEL 难以表达的能力：**多输入汇聚**。

```python
# SequentialChain：step3 可以同时读取 step1 和 step2 的结果
seq = SequentialChain(
    chains=[
        RunnableLambda(lambda ctx: {"a": compute_a(ctx["input"])}),
        RunnableLambda(lambda ctx: {"b": compute_b(ctx["input"])}),
        RunnableLambda(lambda ctx: {"result": combine(ctx["a"], ctx["b"])}),
    ],
    input_variables=["input"],
    output_variables=["result"],
)
# step3 同时拿到 a 和 b
```

```python
# LCEL 等价：用 RunnableParallel
chain = RunnableParallel({
    "a": RunnableLambda(lambda x: compute_a(x)),
    "b": RunnableLambda(lambda x: compute_b(x)),
}) | RunnableLambda(lambda d: combine(d["a"], d["b"]))
```

LCEL 用 `RunnableParallel` 表达"同时计算 a 和 b"，然后合并。语义更清晰，且真正并行（异步时）。

### 6.4 涉及的设计模式

#### 委托模式

`LLMChain` 委托给内部的 `RunnableSequence`：

```python
class LLMChain:
    def __init__(self, ...):
        self._chain = prompt | llm | parser  # 委托对象

    def invoke(self, input):
        return self._chain.invoke(input)  # 委托
```

#### 门面模式

`LLMChain` 是 LCEL 的门面——提供简化的接口：

```python
# 门面：LLMChain 简化了三组件组合
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)

# 被简化的：直接用 LCEL
chain = prompt | llm | parser
```

#### 策略模式

`RouterChain` 用策略模式选择不同链：

```python
router = RouterChain(
    routes={"math": math_chain, "chat": chat_chain},  # 策略集
    router_func=classify,  # 策略选择
)
```

### 6.5 历史演进

```
2022 初  LLMChain 发布
         ├── 核心类，组合 prompt + llm + parser
         ├── .run() 方法
         └── 无 LCEL，唯一组合方式

2022 中  SequentialChain / RouterChain 发布
         ├── 解决多步和分支需求
         └── 仍是命令式编排

2023 中  LCEL 引入
         ├── Runnable 统一抽象
         ├── | 管道运算符
         └── LLMChain 可用 prompt | llm | parser 替代

2023 末  LLMChain / SequentialChain 标记 deprecated
         ├── 官方推荐 LCEL
         └── 保留为兼容

2024 初  LangGraph 发布
         ├── 解决更复杂的编排（循环、状态机）
         └── LCEL 仍是基础组件

2024 末  现状
         ├── LCEL 是主流
         ├── LLMChain 仅为兼容
         └── LangGraph 处理复杂场景
```

### 6.6 面试题

**Q1：LLMChain 和 `prompt | llm | parser` 有什么区别？**

A：**功能上完全等价**。`LLMChain` 内部实现就是 `prompt | llm | parser`，`invoke` 委托给内部链。区别在 API 风格：`LLMChain` 是旧式面向对象 API，`|` 是新式声明式 API。官方推荐用 LCEL。

**Q2：为什么 LLMChain 被 deprecated？**

A：三个原因：

1. **冗余**：LCEL 提供了等价且更通用的组合方式
2. **限制**：LLMChain 只能组合固定三组件，LCEL 可组合任意组件
3. **维护负担**：保留 LLMChain 需要额外维护成本

**Q3：LLMChain 内部为什么要用 LCEL 实现？**

A：**代码复用**。如果 LLMChain 自己写执行逻辑（prompt.invoke → llm.invoke → parser.invoke），会和 RunnableSequence 的逻辑重复。用 LCEL 实现，`self._chain = prompt | llm | parser`，执行委托给 RunnableSequence，避免重复且自动获得异步支持。

**Q4：SequentialChain 有什么 LCEL 难以表达的能力？**

A：**多输入汇聚**。SequentialChain 的每步可以读取所有前序结果，而 LCEL 的 `a | b | c` 中 c 只能收到 b 的输出。但 LCEL 可以用 `RunnableParallel` 表达等价语义，且更清晰。

**Q5：RouterChain 的 `router_func` 可以是什么？**

A：任何 `dict → str` 的函数：

1. **关键词匹配**：`lambda x: "math" if "计算" in x["question"] else "chat"`
2. **LLM 分类**：用一个小模型判断问题类型
3. **规则引擎**：复杂的规则系统
4. **嵌入相似度**：根据问题嵌入找最接近的链

**Q6：LLMChain 的 `input_keys` 属性有什么用？**

A：返回 prompt 需要的变量名，用于：

1. **输入验证**：检查调用时是否提供了所有必需变量
2. **文档生成**：自动生成 API 文档
3. **类型检查**：旧版 LangChain 的类型系统

LCEL 用泛型代替，但 `input_keys` 保留用于兼容。

### 6.7 练习题

**练习 1**：将以下 LLMChain 代码迁移到 LCEL。

```python
# 旧
chain = LLMChain(
    prompt=PromptTemplate("翻译{text}为{lang}"),
    llm=OpenAI(),
    output_parser=StrOutputParser(),
)
result = chain.run(text="hello", lang="中文")

# 新（答案）
chain = PromptTemplate("翻译{text}为{lang}") | OpenAI() | StrOutputParser()
result = chain.invoke({"text": "hello", "lang": "中文"})
```

**练习 2**：用 LCEL 表达 SequentialChain 的多输入汇聚。

```python
# SequentialChain
seq = SequentialChain(
    chains=[
        RunnableLambda(lambda ctx: {"a": ctx["x"] + 1}),
        RunnableLambda(lambda ctx: {"b": ctx["x"] * 2}),
        RunnableLambda(lambda ctx: {"result": ctx["a"] + ctx["b"]}),
    ],
    input_variables=["x"],
    output_variables=["result"],
)

# LCEL（答案）
chain = RunnableParallel({
    "a": RunnableLambda(lambda x: x + 1),
    "b": RunnableLambda(lambda x: x * 2),
}) | RunnableLambda(lambda d: d["a"] + d["b"])
```

**练习 3**：实现一个用 LLM 做路由的 RouterChain。

```python
from mini_langchain.llms import FakeLLM

# 用 LLM 判断问题类型
classifier_llm = FakeLLM(response_func=lambda p: "math" if "计算" in p else "chat")

def llm_router(input):
    question = input["question"]
    category = classifier_llm.invoke(f"分类以下问题：{question}")
    return category.strip()

router = RouterChain(
    routes={"math": math_chain, "chat": chat_chain},
    router_func=llm_router,
)
```

**练习 4**：解释为什么 `LLMChain` 只有 30 行而官方版有 200+ 行。

A：因为 LCEL 已经处理了组合逻辑。教学版 `LLMChain` 只需：

- `__init__`：组装 `prompt | llm | parser`
- `invoke`：委托给内部链

官方版还需要处理：

- 回调系统（开始/结束/错误事件）
- 内存集成（对话历史）
- 停止条件（提前终止）
- 错误重试
- 日志记录
- 兼容旧版 API（`.run()`, `.predict()`, `.apply()` 等）

**练习 5**：`LLMChain` 的 `output_parser` 默认值为什么是 `StrOutputParser`？

A：因为最常见的需求就是获取 LLM 的文本输出。如果不传 `output_parser`，说明用户不需要结构化解析，`StrOutputParser` 原样返回字符串，是最合理的默认。这也是**默认参数模式**的体现——提供最常用的默认值。

---

## 七、最佳实践

### 7.1 决策树：选择哪种编排方式

```
需要动态选择不同链？
├── 是 → RouterChain
└── 否 → 需要多步共享中间结果？
    ├── 是 → 用 RunnableParallel（LCEL）或 SequentialChain（兼容）
    └── 否 → 简单的 prompt + llm + parser？
        ├── 是 → LCEL (prompt | llm | parser) 或 LLMChain（兼容）
        └── 否 → LCEL 自由组合
```

### 7.2 何时用 LLMChain

| 场景 | 用 LLMChain？ | 理由 |
|------|:---:|------|
| 新项目 | ❌ | 用 LCEL |
| 学习 LCEL | ❌ | 直接学 LCEL |
| 旧代码迁移过渡 | ✅ | 熟悉的 API |
| 教学（对比旧式） | ✅ | 展示演进 |
| 快速原型 | ⚠️ | 两者皆可 |

### 7.3 何时用 SequentialChain

| 场景 | 用 SequentialChain？ | 理由 |
|------|:---:|------|
| 多步共享中间结果 | ⚠️ | 优先用 RunnableParallel |
| 旧代码迁移 | ✅ | 保持语义 |
| 需要上下文字典 | ✅ | SequentialChain 的特色 |
| 新项目 | ❌ | 用 LCEL |

### 7.4 何时用 RouterChain

| 场景 | 用 RouterChain？ | 理由 |
|------|:---:|------|
| 条件分支 | ✅ | RouterChain 的核心功能 |
| 多 Agent 路由 | ✅ | 动态选择 |
| 简单的 if-else | ⚠️ | 也可以用 RunnableBranch |
| 复杂状态机 | ❌ | 用 LangGraph |

### 7.5 常见陷阱

#### 陷阱 1：混用旧式和新式 API

```python
# ❌ 混用
chain = LLMChain(prompt=prompt, llm=llm)
result = chain.invoke({"topic": "猫"})  # LLMChain 用 invoke 是 OK 的
# 但 chain.run(topic="猫") 是旧式，不要混用

# ✅ 统一用新式
chain = prompt | llm
result = chain.invoke({"topic": "猫"})
```

#### 陷阱 2：忘记 output_parser

```python
# LLMChain 默认用 StrOutputParser，OK
chain = LLMChain(prompt=prompt, llm=llm)

# LCEL 不写 parser，输出也是 str（llm 的输出）
chain = prompt | llm
# 但建议显式写 parser，表明意图
chain = prompt | llm | StrOutputParser()
```

#### 陷阱 3：SequentialChain 的变量冲突

```python
# ❌ 多个链输出同名变量
seq = SequentialChain(
    chains=[
        RunnableLambda(lambda ctx: {"result": ctx["x"] + 1}),
        RunnableLambda(lambda ctx: {"result": ctx["x"] * 2}),  # 覆盖了上一个 result
    ],
    ...
)

# ✅ 用不同的变量名
seq = SequentialChain(
    chains=[
        RunnableLambda(lambda ctx: {"step1": ctx["x"] + 1}),
        RunnableLambda(lambda ctx: {"step2": ctx["x"] * 2}),
    ],
    ...
)
```

### 7.6 调试技巧

#### 技巧 1：检查 LLMChain 内部链

```python
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
print(repr(chain._chain))
# PromptTemplate() | FakeLLM() | StrOutputParser()
```

#### 技巧 2：逐步执行

```python
# 不用 chain.invoke，逐步执行
step1 = prompt.invoke({"topic": "猫"})
print(f"prompt: {step1}")

step2 = llm.invoke(step1)
print(f"llm: {step2}")

step3 = parser.invoke(step2)
print(f"parser: {step3}")
```

#### 技巧 3：对比 LLMChain 和 LCEL

```python
# 验证两者等价
chain1 = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
chain2 = prompt | llm | parser

input_data = {"topic": "猫"}
assert chain1.invoke(input_data) == chain2.invoke(input_data)
print("两者等价 ✓")
```

---

## 八、总结

`LLMChain` 是 LangChain 历史上的重要类，它组合了三个最常用的组件：

```
Prompt + LLM + OutputParser → LLMChain
```

在 LCEL 时代，`LLMChain` 退化为**语法糖**：

```python
# LLMChain（语法糖）
LLMChain(prompt=prompt, llm=llm, output_parser=parser)

# LCEL（等价，推荐）
prompt | llm | parser
```

三种编排方式的对比：

| 方式 | 适用场景 | 现状 |
|------|----------|------|
| `LLMChain` | 单步 prompt + llm + parser | deprecated（语法糖） |
| `SequentialChain` | 多步共享中间结果 | deprecated（用 RunnableParallel 替代） |
| `RouterChain` | 条件分支 | 仍推荐 |
| **LCEL (`\|`)** | **大多数场景** | **首选** |

核心设计教训：

1. **统一抽象优于专门类**：LCEL 的 `|` 管道比 LLMChain 等专门类更通用
2. **委托减少重复**：LLMChain 委托给 LCEL，避免重复执行逻辑
3. **演进不可避免**：LLMChain 从核心到语法糖再到 deprecated，是技术进步的自然过程
4. **兼容与进步的平衡**：保留 deprecated API 方便迁移，但推荐新 API

理解了 `LLMChain` 的演变，你就理解了 LangChain 从"命令式编排"到"声明式组合"的范式转变。这个转变不仅发生在 LangChain，也是整个 LLM 编排领域的趋势。

---

/// note | 下一步
前往 [第四章 · 记忆](04_memory.md) 了解如何让无状态模型"记住"对话。
///

---

## 九、更多 LLMChain 应用场景

### 9.1 场景 8：多轮对话封装

用 LLMChain 封装多轮对话逻辑：

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.chains import LLMChain


class ConversationChain:
    """基于 LLMChain 的多轮对话封装。"""

    def __init__(self, llm):
        self.llm = llm
        self.history: list[str] = []
        self.prompt = PromptTemplate(
            "以下是对话历史：\n{history}\n\n用户：{input}\n助手："
        )
        self.chain = LLMChain(prompt=self.prompt, llm=self.llm)

    def chat(self, user_input: str) -> str:
        # 将历史拼接为文本
        history_text = "\n".join(self.history[-10:])  # 保留最近 10 轮

        # 调用链
        response = self.chain.invoke({
            "history": history_text,
            "input": user_input,
        })

        # 更新历史
        self.history.append(f"用户：{user_input}")
        self.history.append(f"助手：{response}")

        return response


# 使用
conv = ConversationChain(FakeLLM(response_func=lambda p: f"我理解了：{p[-20:]}"))
print(conv.chat("你好"))
print(conv.chat("介绍一下自己"))
print(conv.chat("你能做什么？"))
```

### 9.2 场景 9：摘要生成链

```python
from mini_langchain.schema import StrOutputParser


class SummaryChain:
    """文本摘要生成链。"""

    def __init__(self, llm, max_length: int = 200):
        self.llm = llm
        self.max_length = max_length

    def summarize(self, text: str) -> str:
        prompt = PromptTemplate(
            "请将以下文本摘要为不超过 {max_length} 字：\n\n{text}\n\n摘要："
        )
        chain = LLMChain(prompt=prompt, llm=self.llm)
        return chain.invoke({
            "text": text,
            "max_length": self.max_length,
        })


# 使用
summarizer = SummaryChain(FakeLLM(response_func=lambda p: "这是摘要"))
summary = summarizer.summarize("一段很长的文本..." * 100)
```

### 9.3 场景 10：翻译链工厂

```python
def create_translation_chain(llm, source_lang: str, target_lang: str):
    """创建翻译链的工厂函数。"""
    prompt = PromptTemplate(
        "将以下{source}文本翻译为{target}：\n\n{text}\n\n翻译："
    )
    chain = LLMChain(prompt=prompt, llm=llm)

    def translate(text: str) -> str:
        return chain.invoke({
            "source": source_lang,
            "target": target_lang,
            "text": text,
        })

    return translate


# 使用
llm = FakeLLM(response_func=lambda p: f"翻译结果: {p[-30:]}")

# 创建不同语言对的翻译器
to_english = create_translation_chain(llm, "中文", "英文")
to_chinese = create_translation_chain(llm, "英文", "中文")
to_japanese = create_translation_chain(llm, "中文", "日文")

print(to_english("你好世界"))
print(to_chinese("Hello World"))
print(to_japanese("你好"))
```

### 9.4 场景 11：问答链

```python
from mini_langchain.schema import PydanticOutputParser
from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="答案")
    confidence: float = Field(description="置信度 0-1")
    sources: list[str] = Field(description="信息来源")


def create_qa_chain(llm):
    """创建问答链。"""
    parser = PydanticOutputParser(pydantic_object=Answer)
    prompt = PromptTemplate(
        "根据以下上下文回答问题。\n\n上下文：{context}\n\n问题：{question}\n\n"
        "{format_instructions}"
    )

    chain = LLMChain(
        prompt=prompt,
        llm=llm,
        output_parser=parser,
    )

    def ask(question: str, context: str) -> Answer:
        return chain.invoke({
            "question": question,
            "context": context,
        })

    return ask


# 使用
qa = create_qa_chain(FakeLLM(
    response_func=lambda p: '{"answer": "是的", "confidence": 0.9, "sources": ["文档1"]}'
))
result = qa("回调系统是什么？", "回调系统是框架的神经系统...")
print(result.answer)       # "是的"
print(result.confidence)   # 0.9
```

### 9.5 场景 12：代码解释链

```python
def create_code_explainer(llm):
    """创建代码解释链。"""
    prompt = PromptTemplate(
        "请解释以下 {language} 代码的功能：\n\n```{language}\n{code}\n```\n\n解释："
    )
    chain = LLMChain(prompt=prompt, llm=llm)

    def explain(code: str, language: str = "python") -> str:
        return chain.invoke({"code": code, "language": language})

    return explain


# 使用
explainer = create_code_explainer(FakeLLM(response_func=lambda p: "这段代码实现了..."))
explanation = explainer("def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)")
print(explanation)
```

### 9.6 场景 13：数据增强链

```python
def create_data_augmentation_chain(llm):
    """创建数据增强链：给定一个样本，生成多个变体。"""
    from mini_langchain.schema import CommaSeparatedListOutputParser

    parser = CommaSeparatedListOutputParser()
    prompt = PromptTemplate(
        "请为以下文本生成 {n} 个不同的表述方式，{format_instructions}\n\n原文：{text}"
    )
    chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)

    def augment(text: str, n: int = 5) -> list[str]:
        return chain.invoke({"text": text, "n": n})

    return augment


# 使用
augmenter = create_data_augmentation_chain(
    FakeLLM(response_func=lambda p: "你好, 您好, 早安, 嗨, 哈喽")
)
variants = augmenter("你好")
# ["你好", "您好", "早安", "嗨", "哈喽"]
```

---

## 十、与旧版 LangChain 的完整迁移指南

### 10.1 迁移总览

```python
# ═══════════════════════════════════════════════════════════════
# 旧版 LangChain (v0.0.x) → 新版 LCEL (v0.1+) 迁移对照表
# ═══════════════════════════════════════════════════════════════

# ──── 导入迁移 ────
# 旧：from langchain.chains import LLMChain
# 新：from langchain_core.runnables import RunnablePassthrough  # 或直接用 |

# 旧：from langchain.prompts import PromptTemplate
# 新：from langchain_core.prompts import PromptTemplate

# 旧：from langchain.llms import OpenAI
# 新：from langchain_openai import ChatOpenAI

# 旧：from langchain.schema import StrOutputParser
# 新：from langchain_core.output_parsers import StrOutputParser

# ──── 组合迁移 ────
# 旧：chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
# 新：chain = prompt | llm | parser

# ──── 调用迁移 ────
# 旧：result = chain.run(topic="猫")
# 新：result = chain.invoke({"topic": "猫"})

# 旧：result = chain({"topic": "猫"})
# 新：result = chain.invoke({"topic": "猫"})

# 旧：results = chain.apply([{"topic": "猫"}, {"topic": "狗"}])
# 新：results = chain.batch([{"topic": "猫"}, {"topic": "狗"}])

# 旧：results = chain.predict(topic="猫")
# 新：results = chain.invoke({"topic": "猫"})
```

### 10.2 逐步迁移示例

#### 步骤 1：最简单的 LLMChain

```python
# ──── 旧版 ────
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.llms import OpenAI

chain = LLMChain(
    prompt=PromptTemplate(template="讲一个关于{topic}的笑话", input_variables=["topic"]),
    llm=OpenAI(temperature=0.7),
)
result = chain.run(topic="猫")

# ──── 新版 ────
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

chain = PromptTemplate.from_template("讲一个关于{topic}的笑话") | ChatOpenAI(temperature=0.7)
result = chain.invoke({"topic": "猫"})
```

#### 步骤 2：带输出解析器

```python
# ──── 旧版 ────
from langchain.schema import StrOutputParser

chain = LLMChain(
    prompt=PromptTemplate(template="...", input_variables=["topic"]),
    llm=OpenAI(),
    output_parser=StrOutputParser(),
)
result = chain.run(topic="猫")

# ──── 新版 ────
from langchain_core.output_parsers import StrOutputParser

chain = PromptTemplate.from_template("...") | ChatOpenAI() | StrOutputParser()
result = chain.invoke({"topic": "猫"})
```

#### 步骤 3：带回调

```python
# ──── 旧版 ────
from langchain.callbacks import CallbackManager, StdOutCallbackHandler

chain = LLMChain(
    prompt=prompt,
    llm=llm,
    callback_manager=CallbackManager([StdOutCallbackHandler()]),
)
result = chain.run(topic="猫")

# ──── 新版 ────
chain = prompt | llm
result = chain.invoke(
    {"topic": "猫"},
    config={"callbacks": [StdOutCallbackHandler()]},
)
```

#### 步骤 4：SequentialChain 迁移

```python
# ──── 旧版 ────
from langchain.chains import SequentialChain

seq = SequentialChain(
    chains=[chain1, chain2, chain3],
    input_variables=["input"],
    output_variables=["output"],
)
result = seq({"input": "数据"})

# ──── 新版（如果每步只依赖前一步）────
chain = chain1 | chain2 | chain3
result = chain.invoke({"input": "数据"})

# ──── 新版（如果需要共享中间结果）────
from langchain_core.runnables import RunnableParallel

chain = RunnableParallel({
    "step1": chain1,
    "step2": chain2,
}) | chain3  # chain3 可以同时访问 step1 和 step2 的结果
result = chain.invoke({"input": "数据"})
```

#### 步骤 5：RouterChain 迁移

```python
# ──── 旧版 ────
from langchain.chains import RouterChain

router = RouterChain(
    chains={"math": math_chain, "chat": chat_chain},
    router_chain=classifier_chain,
)
result = router({"input": "计算 1+1"})

# ──── 新版 ────
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: "计算" in x["input"], math_chain),
    (lambda x: True, chat_chain),  # 默认分支
)
result = branch.invoke({"input": "计算 1+1"})
```

### 10.3 迁移检查清单

- [ ] 所有 `LLMChain(...)` 替换为 `prompt | llm | parser`
- [ ] 所有 `.run(**kwargs)` 替换为 `.invoke(dict)`
- [ ] 所有 `.apply([...])` 替换为 `.batch([...])`
- [ ] 所有 `.predict(**kwargs)` 替换为 `.invoke(dict)`
- [ ] 所有 `chain(kwargs)` 替换为 `chain.invoke(kwargs)`
- [ ] 所有 `callback_manager=` 替换为 `config={"callbacks": ...}`
- [ ] 所有 `SequentialChain` 评估是否能用 `|` 或 `RunnableParallel` 替代
- [ ] 所有 `RouterChain` 评估是否能用 `RunnableBranch` 替代
- [ ] 导入路径从 `langchain.*` 更新为 `langchain_core.*` 或 `langchain_openai.*` 等
- [ ] 测试所有迁移后的链输出与旧版一致

---

## 十一、更多代码示例

### 11.1 LLMChain 与回调结合

```python
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

prompt = PromptTemplate("关于{topic}的{style}")
llm = FakeLLM(response_func=lambda p: f"回答: {p}")

chain = LLMChain(prompt=prompt, llm=llm)

# LLMChain 内部委托给 LCEL 链，回调会传递到每个组件
result = chain.invoke(
    {"topic": "猫", "style": "笑话"},
    config={"callbacks": CallbackManager([LoggingCallbackHandler(verbose=True)])},
)
# 回调会打印执行过程
```

### 11.2 LLMChain 嵌套

```python
# 外层 LLMChain 的 LLM 可以是另一个 LLMChain
inner_prompt = PromptTemplate("细化：{text}")
inner_llm = FakeLLM(response_func=lambda p: f"细化后的: {p}")
inner_chain = LLMChain(prompt=inner_prompt, llm=inner_llm)

# 外层链的 "LLM" 是 inner_chain
outer_prompt = PromptTemplate("处理：{input}")
outer_chain = LLMChain(prompt=outer_prompt, llm=inner_chain)

result = outer_chain.invoke({"input": "数据"})
# 执行顺序：outer_prompt → inner_chain → (inner_prompt → inner_llm)
```

### 11.3 LLMChain 与 RunnableLambda 组合

```python
from mini_langchain.schema import RunnableLambda

prompt = PromptTemplate("计算 {a} + {b}")
llm = FakeLLM(response_func=lambda p: "42")
chain = LLMChain(prompt=prompt, llm=llm)

# 在 LLMChain 前后加 RunnableLambda
preprocess = RunnableLambda(lambda x: {"a": str(x["x"]), "b": str(x["y"])})
postprocess = RunnableLambda(lambda r: f"结果是: {r}")

full_chain = preprocess | chain | postprocess
result = full_chain.invoke({"x": 1, "y": 2})
# "结果是: 42"
```

### 11.4 动态构建 LLMChain

```python
def build_chain(task_type: str, llm):
    """根据任务类型动态构建链。"""
    configs = {
        "summarize": {
            "prompt": "请摘要：{text}",
            "parser": StrOutputParser(),
        },
        "extract": {
            "prompt": "请提取关键词：{text}",
            "parser": CommaSeparatedListOutputParser(),
        },
        "analyze": {
            "prompt": "请分析：{text}",
            "parser": JsonOutputParser(),
        },
    }

    config = configs.get(task_type, configs["summarize"])
    return LLMChain(
        prompt=PromptTemplate(config["prompt"]),
        llm=llm,
        output_parser=config["parser"],
    )


# 根据用户需求动态构建
llm = FakeLLM(response_func=lambda p: "结果")
chain = build_chain("extract", llm)
result = chain.invoke({"text": "一段文本"})
```

---

## 十二、常见陷阱与调试技巧

### 12.1 陷阱 1：input_keys 与实际输入不匹配

```python
prompt = PromptTemplate("关于{topic}和{style}")
chain = LLMChain(prompt=prompt, llm=llm)

# ❌ 只传了一个变量
# chain.invoke({"topic": "猫"})  # KeyError: 'style'

# ✅ 传所有必需变量
chain.invoke({"topic": "猫", "style": "笑话"})
```

**调试方法**：

```python
# 检查链需要什么输入
print(chain.input_keys)  # ['topic', 'style']
# 确保调用时提供所有键
```

### 12.2 陷阱 2：output_parser 类型不匹配

```python
from mini_langchain.schema import CommaSeparatedListOutputParser

prompt = PromptTemplate("列出{topic}")
llm = FakeLLM(response_func=lambda p: "这不是逗号分隔的列表")
chain = LLMChain(prompt=prompt, llm=llm, output_parser=CommaSeparatedListOutputParser())

result = chain.invoke({"topic": "水果"})
# result = ["这不是逗号分隔的列表"]  # 被当作单项列表
# 可能不是预期行为
```

**调试方法**：检查 LLM 实际输出，确保格式与解析器匹配。

### 12.3 陷阱 3：LLMChain 之间的组合

```python
# LLMChain 可以用 | 组合，但要注意类型
chain1 = LLMChain(prompt=prompt1, llm=llm1)  # dict → str
chain2 = LLMChain(prompt=prompt2, llm=llm2)  # dict → str

# ❌ chain1 输出 str，chain2 期望 dict
# combined = chain1 | chain2  # 会出错

# ✅ 中间加转换
combined = chain1 | RunnableLambda(lambda s: {"text": s}) | chain2
```

### 12.4 陷阱 4：异步调用混淆

```python
import asyncio

chain = LLMChain(prompt=prompt, llm=llm)

# ❌ 在同步上下文中调用异步方法
# result = chain.ainvoke({"topic": "猫"})  # 返回协程而非结果

# ✅ 正确的异步调用
async def main():
    result = await chain.ainvoke({"topic": "猫"})
    return result

result = asyncio.run(main())

# ✅ 或直接用同步方法
result = chain.invoke({"topic": "猫"})
```

### 12.5 调试技巧汇总

#### 技巧 1：打印内部链结构

```python
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
print(repr(chain))
# LLMChain(prompt=PromptTemplate(...), llm=FakeLLM(...))

print(repr(chain._chain))
# PromptTemplate(...) | FakeLLM(...) | StrOutputParser()
```

#### 技巧 2：逐步执行排查

```python
# 不用 chain.invoke，逐步执行
input_data = {"topic": "猫"}

# 步骤 1：prompt
step1 = chain.prompt.invoke(input_data)
print(f"1. Prompt 输出: {step1!r}")

# 步骤 2：llm
step2 = chain.llm.invoke(step1)
print(f"2. LLM 输出: {step2!r}")

# 步骤 3：parser
step3 = chain.output_parser.invoke(step2)
print(f"3. Parser 输出: {step3!r}")

# 对比
print(f"4. Chain 输出: {chain.invoke(input_data)!r}")
```

#### 技巧 3：用回调追踪执行

```python
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

chain.invoke(
    {"topic": "猫"},
    config={"callbacks": CallbackManager([LoggingCallbackHandler(verbose=True)])},
)
# 观察回调输出，了解每一步发生了什么
```

#### 技巧 4：验证 LLMChain 与 LCEL 等价性

```python
chain1 = LLMChain(prompt=prompt, llm=llm, output_parser=parser)
chain2 = prompt | llm | parser

test_inputs = [{"topic": "猫"}, {"topic": "狗"}, {"topic": "鸟"}]
for inp in test_inputs:
    assert chain1.invoke(inp) == chain2.invoke(inp), f"不等价: {inp}"
print("所有测试通过，两者等价 ✓")
```

---

## 十三、LLMChain 性能分析

### 13.1 执行流程开销分析

```python
# LLMChain.invoke 的执行流程：
# 1. __init__ 时组装 _chain = prompt | llm | parser  ← 一次性开销
# 2. invoke 时委托给 _chain.invoke                     ← 每次调用开销
#    2a. prompt.invoke(input)     ← 字符串格式化，~1μs
#    2b. llm.invoke(prompt_text)  ← LLM 调用，~500ms-5s
#    2c. parser.invoke(response)  ← 解析，~1-10μs
```

**开销分布**：

| 步骤 | 耗时 | 占比 |
|------|------|------|
| `__init__`（组装链） | ~10μs | 一次性 |
| `prompt.invoke` | ~1μs | ~0.001% |
| `llm.invoke` | ~500ms-5s | ~99.99% |
| `parser.invoke` | ~1-10μs | ~0.001% |
| **总计** | **~500ms-5s** | **100%** |

**结论**：LLMChain 的开销几乎完全来自 LLM 调用，框架开销可忽略。

### 13.2 LLMChain vs LCEL 性能对比

```python
import timeit

# LLMChain
chain1 = LLMChain(prompt=prompt, llm=llm)
t1 = timeit.timeit(lambda: chain1.invoke({"topic": "猫"}), number=1000)

# LCEL
chain2 = prompt | llm
t2 = timeit.timeit(lambda: chain2.invoke({"topic": "猫"}), number=1000)

print(f"LLMChain: {t1:.3f}s")
print(f"LCEL: {t2:.3f}s")
print(f"差异: {abs(t1-t2)/max(t1,t2)*100:.2f}%")
# 预期：差异 < 1%，因为 LLMChain 只是委托给 LCEL
```

### 13.3 批量调用优化

```python
import asyncio


async def batch_invoke(chain, inputs: list[dict]) -> list:
    """异步批量调用，提高吞吐量。"""
    tasks = [chain.ainvoke(inp) for inp in inputs]
    return await asyncio.gather(*tasks)


# 使用
inputs = [{"topic": f"主题{i}"} for i in range(100)]
results = asyncio.run(batch_invoke(chain, inputs))
# 并发执行 100 个调用
```

---

## 十四、LLMChain 速查表

### 14.1 API 速查

```python
# 创建
chain = LLMChain(prompt=prompt, llm=llm)
chain = LLMChain(prompt=prompt, llm=llm, output_parser=parser)

# 调用
result = chain.invoke({"key": "value"})           # 同步
result = await chain.ainvoke({"key": "value"})    # 异步

# 属性
print(chain.input_keys)    # 输入变量名列表
print(chain.prompt)       # 内部 prompt
print(chain.llm)          # 内部 llm
print(chain.output_parser)  # 内部 parser
print(chain._chain)       # 内部 LCEL 链
```

### 14.2 迁移速查

| 旧式 | 新式 | 说明 |
|------|------|------|
| `LLMChain(prompt=, llm=)` | `prompt \| llm` | 基础组合 |
| `LLMChain(prompt=, llm=, output_parser=)` | `prompt \| llm \| parser` | 带解析器 |
| `chain.run(topic="猫")` | `chain.invoke({"topic": "猫"})` | 调用方式 |
| `chain.apply([...])` | `chain.batch([...])` | 批量调用 |
| `chain.predict(...)` | `chain.invoke({...})` | 预测 |

### 14.3 决策速查

```
新项目？
├── 是 → 用 LCEL (prompt | llm | parser)
└── 否 → 旧代码迁移？
    ├── 是 → 先用 LLMChain 过渡，再逐步迁移到 LCEL
    └── 否 → 教学/对比？
        ├── 是 → LLMChain 和 LCEL 都展示
        └── 否 → 用 LCEL
```

---

## 十五、扩展阅读

- [LCEL 设计文档](https://python.langchain.com/docs/expression_language/)
- [LangChain 迁移指南](https://python.langchain.com/docs/guides/migrating_to_v0_1/)
- [Runnable 接口规范](https://python.langchain.com/docs/expression_language/interface)
- [LangGraph 复杂编排](https://langchain-ai.github.io/langgraph/)
- [委托模式 - Wikipedia](https://en.wikipedia.org/wiki/Delegation_pattern)
- [门面模式 - Refactoring.Guru](https://refactoring.guru/design-patterns/facade)
