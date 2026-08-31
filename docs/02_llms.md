# 2.2 LLM 封装

> 模型抽象与 FakeLLM / ChatOpenAI 双轨实现——**抽象与实现分离**的教科书级示例。

大语言模型（LLM）是整个 LangChain 体系的核心引擎。然而现实中的 LLM 五花八门：OpenAI 的 GPT、Anthropic 的 Claude、Google 的 Gemini、本地部署的 Llama、各种兼容 OpenAI 接口的第三方服务……它们各有各的 SDK、各有各的调用约定。如果上层代码直接耦合某一家的 API，切换模型就要改动大量代码。

`BaseLLM` 抽象类正是为了解决这一问题而存在。它定义了统一的 `str → str` 接口，把"调用模型"这一动作标准化；具体模型（`FakeLLM`、`ChatOpenAI`）只需实现 `_generate` 方法，回调和异常处理由基类统一管理。这是**模板方法模式**的经典应用。

本章节将深入剖析教学版 Mini-LangChain 的 LLM 封装设计，包括 `BaseLLM` 的模板方法骨架、`FakeLLM` 的三种教学模式、`ChatOpenAI` 的真实 API 集成，以及它们在管道中的协作方式。

---

## 一、设计动机

### 1.1 问题：模型 API 五花八门

不同模型的调用方式差异巨大：

```python
# OpenAI
from openai import OpenAI
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "你好"}],
)
result = response.choices[0].message.content

# Anthropic
from anthropic import Anthropic
client = Anthropic()
response = client.messages.create(
    model="claude-3-opus",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=1024,
)
result = response.content[0].text

# 本地 Ollama
import requests
response = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "llama3", "prompt": "你好"},
)
result = response.json()["response"]
```

如果上层代码直接调用具体 API，会面临三个问题：

1. **切换成本高**：从 OpenAI 换到 Anthropic，要改所有调用点的参数构造、响应解析；
2. **测试困难**：单元测试要么 mock 具体 SDK，要么真的调用 API（慢且贵）；
3. **无法抽象组合**：管道 `prompt | llm | parser` 中的 `llm` 如果没有统一接口，就无法用 `|` 串联不同实现。

### 1.2 第二个问题：横切关注点

即使统一了"调用"接口，每个模型实现还要重复处理：

- **回调触发**：调用前触发 `on_llm_start`，调用后触发 `on_llm_end`，失败时触发 `on_error`；
- **异常处理**：网络错误、API 限流、JSON 解析错误……需要统一的错误传播；
- **日志记录**：记录调用时间、token 消耗、模型版本；
- **重试机制**：临时错误时自动重试。

如果每个模型子类都自己写这些逻辑，会有大量重复代码，且容易遗漏。

### 1.3 第三个问题：教学场景的零依赖需求

教学代码应当**开箱即跑**，不应强制要求用户配置 API Key、安装 SDK、连接网络。我们需要一个"假模型"，按预设规则返回文本，让所有示例无需真实 API 即可演示。

但这个假模型又不能太简陋——它要能模拟多种行为（回显、列表、自定义函数），覆盖教学中常见的场景。

### 1.4 解决方案：BaseLLM 抽象 + 模板方法

```python
class BaseLLM(Runnable[str, str]):
    def _generate(self, prompt: str) -> str:
        raise NotImplementedError  # 子类实现

    def invoke(self, input: str, config=None) -> str:
        # 模板方法：回调 + _generate + 异常处理
        ...
```

`invoke` 是**模板方法**，定义了执行骨架：触发回调 → 调用 `_generate` → 触发回调 / 处理异常。子类只需实现 `_generate`（"做什么"），不必关心回调和异常（"怎么做"）。

所有模型遵循同一契约，切换模型只需换一行：

```python
llm = FakeLLM()          # 教学演示
llm = ChatOpenAI()       # 切换为 OpenAI
# 下游代码完全不变
chain = prompt | llm | parser
```

### 1.5 为什么是 Runnable[str, str]

`BaseLLM` 的类型签名是 `Runnable[str, str]`——输入提示词字符串，输出回复字符串。这精确表达了"**LLM 是文本到文本的函数**"这一本质。

对比 `PromptTemplate` 的 `Runnable[dict, str]`（变量字典 → 提示词），两者在管道中完美衔接：

```
dict ──PromptTemplate──→ str ──BaseLLM──→ str ──Parser──→ Any
```

如果 `BaseLLM` 接收 `dict`，就要在内部决定如何格式化，与 `PromptTemplate` 职责重叠。`str → str` 的设计让职责清晰：模板负责格式化，模型负责生成。

---

## 二、架构设计

### 2.1 类层次总览

```mermaid
graph TB
    R["Runnable[str, str]<br/>（LCEL 接口）"]
    B["BaseLLM<br/>── 抽象基类 ──<br/>_generate / invoke(模板方法)<br/>llm_type"]

    F["FakeLLM<br/>── 教学假模型 ──<br/>echo / list / func 三模式"]
    O["ChatOpenAI<br/>── OpenAI 兼容 ──<br/>_generate / _agenerate<br/>_parse_prompt_to_messages"]

    R --> B
    B --> F
    B --> O

    style R fill:#e1f5fe,stroke:#01579b
    style B fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style F fill:#c8e6c9,stroke:#388e3c
    style O fill:#f3e5f5,stroke:#4a148c
```

`BaseLLM` 继承自 `Runnable[str, str]`，定义了 `_generate` 抽象方法和 `invoke` 模板方法。`FakeLLM` 和 `ChatOpenAI` 是两个具体实现，分别用于教学和真实调用。

### 2.2 模板方法模式详解

`invoke` 是模板方法，定义了执行骨架：

```mermaid
sequenceDiagram
    participant Caller as 调用方
    participant Invoke as BaseLLM.invoke
    participant Gen as _generate
    participant CB as 回调管理器

    Caller->>Invoke: invoke(prompt, config)
    Invoke->>CB: on_llm_start(prompts=[prompt])
    CB-->>Invoke: run_id
    Invoke->>Gen: _generate(prompt)
    alt 成功
        Gen-->>Invoke: result
        Invoke->>CB: on_llm_end(response, run_id)
        Invoke-->>Caller: result
    else 失败
        Gen-->>Invoke: raise Exception
        Invoke->>CB: on_error(error, run_id)
        Invoke-->>Caller: raise
    end
```

子类只需实现 `_generate`，回调和异常处理由基类统一管理。这是模板方法模式的精髓：**基类控制流程，子类提供策略**。

### 2.3 FakeLLM 三模式架构

```mermaid
graph LR
    subgraph "FakeLLM._generate(prompt)"
        D{判断模式}
        E["echo: 'FakeLLM 收到: ' + prompt"]
        L["list: responses.pop(0)"]
        F["func: response_func(prompt)"]
    end

    D -->|response_func is not None| F
    D -->|responses 非空| L
    D -->|都为空| E

    style D fill:#fff3e0
    style E fill:#e1f5fe
    style L fill:#c8e6c9
    style F fill:#f3e5f5
```

三种模式按优先级判断：`response_func` 优先，其次 `responses` 列表，最后默认回显。这覆盖了教学中 90% 的需求：

| 模式 | 用途 | 示例 |
|------|------|------|
| **echo** | 最简透传 | `FakeLLM()` → `"FakeLLM 收到: {prompt}"` |
| **list** | 模拟多轮 | `FakeLLM(responses=["回复1", "回复2"])` |
| **func** | 自定义逻辑 | `FakeLLM(response_func=str.upper)` |

### 2.4 ChatOpenAI 集成架构

```mermaid
graph LR
    subgraph "ChatOpenAI._generate(prompt)"
        P["_parse_prompt_to_messages(prompt)"]
        C["OpenAI client"]
        API["OpenAI API"]
        R["response.choices[0].message.content"]
    end

    P --> C
    C --> API
    API --> R

    style P fill:#e1f5fe
    style API fill:#f3e5f5
    style R fill:#c8e6c9
```

`ChatOpenAI` 的关键步骤是把 `ChatPromptTemplate` 输出的格式化字符串解析回消息列表：

```
"System: 你是助手\nHuman: 你好"
→ [{"role": "system", "content": "你是助手"},
   {"role": "user", "content": "你好"}]
```

这桥接了教学版的字符串约定和 OpenAI API 的消息列表格式。

### 2.5 回调系统集成

```mermaid
classDiagram
    class Runnable~Input, Output~ {
        +invoke(input, config) Output
    }
    class BaseLLM {
        +_generate(prompt) str
        +invoke(input, config) str
        +llm_type str
    }
    class CallbackManager {
        +on_llm_start(serialized, prompts) run_id
        +on_llm_end(response, run_id)
        +on_error(error, run_id)
    }
    class BaseCallbackHandler {
        +on_llm_start(...)
        +on_llm_end(...)
        +on_error(...)
    }

    Runnable <|-- BaseLLM
    BaseLLM ..> CallbackManager : 使用
    CallbackManager o-- BaseCallbackHandler
```

`BaseLLM.invoke` 通过 `ensure_callback_manager(config)` 从配置中提取回调管理器，触发 `on_llm_start` / `on_llm_end` / `on_error` 事件。子类完全不需要关心回调——这是模板方法模式的价值。

### 2.6 模板方法 vs 策略模式

有人可能问：为什么不把 `_generate` 作为构造函数参数传入（策略模式），而要用继承？

```python
# 策略模式写法
llm = BaseLLM(generate_func=lambda p: call_openai(p))

# 模板方法写法
class ChatOpenAI(BaseLLM):
    def _generate(self, prompt):
        return call_openai(prompt)
```

模板方法的优势在于：

1. **子类可以有多个方法**：`ChatOpenAI` 除了 `_generate` 还有 `_agenerate`、`_parse_prompt_to_messages`，用策略模式要传入多个函数；
2. **状态封装**：`ChatOpenAI` 有 `model`、`temperature` 等配置，用类封装比闭包更清晰；
3. **可扩展性**：子类可以覆盖 `invoke` 本身（如流式生成），策略模式做不到。

LangChain 选择模板方法模式，因为它更适合"有状态、多方法、可扩展"的场景。

---

## 三、关键源码解析

### 3.1 BaseLLM 完整源码

???+ abstract "src/mini_langchain/llms/base.py"
    ```python
    class BaseLLM(Runnable[str, str]):
        """LLM 抽象基类。"""

        @property
        def llm_type(self) -> str:
            """模型类型标识，默认为类名。"""
            return type(self).__name__

        def _generate(self, prompt: str) -> str:
            """实际调用模型，返回回复文本。子类必须实现。"""
            raise NotImplementedError(f"{type(self).__name__} 未实现 _generate 方法")

        def invoke(self, input: str, config: RunnableConfig | None = None) -> str:
            """模板方法：回调包裹 _generate。"""
            manager = ensure_callback_manager(config)

            run_id = None
            if manager:
                run_id = manager.on_llm_start(
                    serialized={"name": self.llm_type},
                    prompts=[input],
                )

            try:
                result = self._generate(input)
            except Exception as e:
                if manager and run_id:
                    manager.on_error(error=e, run_id=run_id)
                raise

            if manager and run_id:
                manager.on_llm_end(response=result, run_id=run_id)

            return result

        def __repr__(self) -> str:
            return f"{type(self).__name__}()"
    ```

### 3.2 invoke 模板方法逐行解析

#### 3.2.1 提取回调管理器

```python
manager = ensure_callback_manager(config)
```

`ensure_callback_manager` 是一个工具函数，从 `config` 字典中提取回调配置，支持多种输入形式：

- `config=None` → 无回调；
- `config={"callbacks": handler}` → 单个 handler；
- `config={"callbacks": manager}` → 已有 manager；
- `config={"callbacks": [handler1, handler2]}` → handler 列表。

这让调用方可以灵活传入回调，而不必每次都构造 `CallbackManager`。

#### 3.2.2 触发 on_llm_start

```python
run_id = None
if manager:
    run_id = manager.on_llm_start(
        serialized={"name": self.llm_type},
        prompts=[input],
    )
```

`on_llm_start` 在实际调用模型前触发，携带模型类型名和输入提示词。返回的 `run_id` 用于关联后续的 `on_llm_end` / `on_error`，便于在日志中追踪一次完整调用。

`serialized` 字典可以携带更多元信息（如模型版本、参数），教学版只放了 `name`。

#### 3.2.3 调用 _generate 并处理异常

```python
try:
    result = self._generate(input)
except Exception as e:
    if manager and run_id:
        manager.on_error(error=e, run_id=run_id)
    raise
```

`_generate` 是子类实现的"实际调用"。如果抛异常，先触发 `on_error` 让回调记录失败，然后**重新抛出**异常——`raise` 不吞掉错误，保证调用方能感知失败。

注意 `raise` 在 `except` 块内，重新抛出当前异常。这是正确的异常传播方式。

#### 3.2.4 触发 on_llm_end

```python
if manager and run_id:
    manager.on_llm_end(response=result, run_id=run_id)

return result
```

成功时触发 `on_llm_end`，携带回复文本和 `run_id`。最后返回结果。

#### 3.2.5 完整流程图

```
invoke(prompt, config)
  │
  ├── manager = ensure_callback_manager(config)
  ├── run_id = manager.on_llm_start(...)     [如果有回调]
  │
  ├── try:
  │     result = self._generate(prompt)      [子类实现]
  │   except Exception as e:
  │     manager.on_error(...)                [如果有回调]
  │     raise                                [重新抛出]
  │
  ├── manager.on_llm_end(response=result)    [如果有回调]
  └── return result
```

### 3.3 FakeLLM 完整源码

???+ abstract "src/mini_langchain/llms/fake.py"
    ```python
    class FakeLLM(BaseLLM):
        """教学用假 LLM，无需 API Key。"""

        def __init__(
            self,
            responses: list[str] | None = None,
            response_func: Callable[[str], str] | None = None,
        ) -> None:
            self._responses: list[str] = list(responses) if responses else []
            self._response_func = response_func

        def _generate(self, prompt: str) -> str:
            """根据配置的模式生成回复。"""
            if self._response_func is not None:
                return self._response_func(prompt)
            if self._responses:
                return self._responses.pop(0)
            return f"FakeLLM 收到: {prompt}"

        @property
        def remaining_responses(self) -> int:
            """列表模式中剩余的预设响应数量。"""
            return len(self._responses)

        def __repr__(self) -> str:
            mode = (
                "func"
                if self._response_func
                else f"list({len(self._responses)})"
                if self._responses
                else "echo"
            )
            return f"FakeLLM(mode={mode})"
    ```

### 3.4 FakeLLM 三模式解析

#### 3.4.1 echo 模式（默认）

```python
def _generate(self, prompt: str) -> str:
    if self._response_func is not None:
        return self._response_func(prompt)
    if self._responses:
        return self._responses.pop(0)
    return f"FakeLLM 收到: {prompt}"  # ← echo
```

当 `response_func` 和 `responses` 都未提供时，返回 `"FakeLLM 收到: " + prompt`。这是最简单的透传——输入什么就回显什么（带前缀）。

```python
llm = FakeLLM()
llm.invoke("你好")  # "FakeLLM 收到: 你好"
```

用途：验证管道连通性，确认提示词正确传到模型。

#### 3.4.2 list 模式（模拟多轮）

```python
if self._responses:
    return self._responses.pop(0)  # ← list
```

当提供了 `responses` 列表时，按顺序弹出元素。`pop(0)` 是 O(n) 操作，但教学中列表很短，可忽略。

```python
llm = FakeLLM(responses=["回复1", "回复2", "回复3"])
llm.invoke("任何输入")  # "回复1"
llm.invoke("任何输入")  # "回复2"
llm.invoke("任何输入")  # "回复3"
llm.invoke("任何输入")  # IndexError: pop from empty list
```

用途：模拟多轮对话中模型的逐次回复，测试对话链的轮次逻辑。

#### 3.4.3 func 模式（自定义逻辑）

```python
if self._response_func is not None:
    return self._response_func(prompt)  # ← func
```

当提供了 `response_func` 时，用它处理输入。这是最灵活的模式：

```python
llm = FakeLLM(response_func=str.upper)
llm.invoke("hello")  # "HELLO"

llm = FakeLLM(response_func=lambda p: f"【{len(p)}字】{p}")
llm.invoke("你好世界")  # "【4字】你好世界"
```

用途：模拟特定模型行为（如总是返回 JSON、总是返回固定长度）。

#### 3.4.4 模式优先级

判断顺序是 `response_func` → `responses` → echo。这意味着如果同时提供了函数和列表，函数优先：

```python
llm = FakeLLM(responses=["列表回复"], response_func=lambda p: "函数回复")
llm.invoke("x")  # "函数回复"（func 优先）
```

这个优先级设计合理——函数模式最灵活，应当优先；列表模式次之；echo 是兜底。

### 3.5 ChatOpenAI 完整源码

???+ abstract "src/mini_langchain/llms/openai.py"
    ```python
    class ChatOpenAI(BaseLLM):
        """OpenAI 兼容接口的 LLM 封装。"""

        def __init__(
            self,
            model: str = "gpt-4o-mini",
            api_key: str | None = None,
            temperature: float = 0.7,
            base_url: str | None = None,
            max_tokens: int | None = None,
        ) -> None:
            self.model = model
            self.temperature = temperature
            self.base_url = base_url
            self.max_tokens = max_tokens
            self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
            self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")

        @property
        def llm_type(self) -> str:
            return f"chat-openai({self.model})"

        def _generate(self, prompt: str) -> str:
            """调用 OpenAI Chat Completion API。"""
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError("使用 ChatOpenAI 需要安装 openai 包") from e

            client = OpenAI(api_key=self._api_key, base_url=self._base_url)
            messages = self._parse_prompt_to_messages(prompt)

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content or ""

        async def _agenerate(self, prompt: str) -> str:
            """异步调用 OpenAI API。"""
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)
            messages = self._parse_prompt_to_messages(prompt)
            response = await client.chat.completions.create(...)
            return response.choices[0].message.content or ""

        @staticmethod
        def _parse_prompt_to_messages(prompt: str) -> list[dict[str, str]]:
            """将格式化字符串解析为 OpenAI 消息列表。"""
            role_mapping = {
                "system": "system", "human": "user", "user": "user",
                "ai": "assistant", "assistant": "assistant",
            }
            messages = []
            lines = prompt.strip().split("\n")
            for line in lines:
                parsed = False
                for prefix, openai_role in role_mapping.items():
                    marker = f"{prefix.capitalize()}:"
                    if line.startswith(marker):
                        content = line[len(marker):].strip()
                        messages.append({"role": openai_role, "content": content})
                        parsed = True
                        break
                if not parsed:
                    messages.append({"role": "user", "content": line})
            return messages if messages else [{"role": "user", "content": prompt}]
    ```

### 3.6 ChatOpenAI 关键设计点

#### 3.6.1 延迟导入 openai

```python
def _generate(self, prompt: str) -> str:
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError("使用 ChatOpenAI 需要安装 openai 包: uv sync --extra openai") from e
```

`openai` 包是**可选依赖**——教学版默认不安装。通过在 `_generate` 内部延迟导入，只有真正调用 `ChatOpenAI` 时才需要安装。这让教学版的核心（`FakeLLM`）零依赖，同时不牺牲真实调用能力。

#### 3.6.2 API Key 多来源

```python
self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
```

API Key 可以通过构造参数显式传入，也可以从环境变量读取。`or` 短路求值让显式参数优先。这是 12-Factor App 的最佳实践——配置从环境读取，但允许显式覆盖。

#### 3.6.3 _parse_prompt_to_messages：字符串到消息列表

```python
@staticmethod
def _parse_prompt_to_messages(prompt: str) -> list[dict[str, str]]:
    role_mapping = {
        "system": "system", "human": "user", "user": "user",
        "ai": "assistant", "assistant": "assistant",
    }
    messages = []
    lines = prompt.strip().split("\n")
    for line in lines:
        parsed = False
        for prefix, openai_role in role_mapping.items():
            marker = f"{prefix.capitalize()}:"
            if line.startswith(marker):
                content = line[len(marker):].strip()
                messages.append({"role": openai_role, "content": content})
                parsed = True
                break
        if not parsed:
            messages.append({"role": "user", "content": line})
    return messages if messages else [{"role": "user", "content": prompt}]
```

这个方法是教学版的"桥梁"——把 `ChatPromptTemplate` 输出的 `"Role: content"` 格式字符串解析回 OpenAI 消息列表。

解析逻辑：

1. 按行分割；
2. 每行检查是否以 `"System:"` / `"Human:"` / `"AI:"` 等前缀开头；
3. 匹配则提取角色和内容；
4. 不匹配则整行作为 `user` 消息兜底；
5. 空输入则整体作为 `user` 消息。

角色映射把教学版角色名（`human`、`ai`）转为 OpenAI 角色名（`user`、`assistant`）。这是必要的——OpenAI API 不认识 `human` 角色。

#### 3.6.4 异步支持

```python
async def _agenerate(self, prompt: str) -> str:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)
    messages = self._parse_prompt_to_messages(prompt)
    response = await client.chat.completions.create(...)
    return response.choices[0].message.content or ""
```

`_agenerate` 用 `AsyncOpenAI` 客户端，支持 `await` 调用。注意教学版没有在 `BaseLLM` 层定义 `ainvoke` 模板方法——异步调用直接在 `ChatOpenAI` 上调用 `_agenerate`。这是教学版的简化，官方版有完整的异步模板方法。

#### 3.6.5 llm_type 覆盖

```python
@property
def llm_type(self) -> str:
    return f"chat-openai({self.model})"
```

`ChatOpenAI` 覆盖了 `llm_type`，返回带模型名的字符串（如 `"chat-openai(gpt-4o-mini)"`）。这在回调日志中更有用——能区分不同模型的调用。

---

## 四、实际应用场景

### 4.1 场景 1：echo 模式（最简透传）

```python
from mini_langchain import FakeLLM

llm = FakeLLM()
print(llm.invoke("你好"))
# "FakeLLM 收到: 你好"
```

echo 模式用于验证管道连通性。在构造复杂管道时，先用 `FakeLLM()` 确认数据流正确，再换成真实模型。

### 4.2 场景 2：list 模式（模拟多轮）

```python
llm = FakeLLM(responses=["你好!", "我是助手", "再见!"])

print(llm.invoke("你好"))    # "你好!"
print(llm.invoke("你是谁"))  # "我是助手"
print(llm.invoke("再见"))    # "再见!"
```

list 模式按顺序返回预设回复，用于测试多轮对话链。配合 `ConversationChain` 可以验证记忆机制是否正确工作：

```python
from mini_langchain.chains import ConversationChain
from mini_langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
chain = ConversationChain(
    llm=FakeLLM(responses=["你好小明", "你叫小明"]),
    memory=memory,
)

print(chain.invoke({"input": "我叫小明"}))     # "你好小明"
print(chain.invoke({"input": "我叫什么？"}))   # "你叫小明"
```

### 4.3 场景 3：func 模式（自定义逻辑）

```python
# 模拟总是返回 JSON 的模型
import json
json_llm = FakeLLM(response_func=lambda p: json.dumps({"answer": p, "confidence": 0.9}))
print(json_llm.invoke("天空为什么蓝"))
# '{"answer": "天空为什么蓝", "confidence": 0.9}'

# 模拟总是大写的模型
upper_llm = FakeLLM(response_func=str.upper)
print(upper_llm.invoke("hello world"))
# "HELLO WORLD"

# 模拟带长度统计的模型
stats_llm = FakeLLM(response_func=lambda p: f"收到 {len(p)} 字符")
print(stats_llm.invoke("你好世界"))
# "收到 4 字符"
```

func 模式是最灵活的，可以模拟任何 `str → str` 行为。

### 4.4 场景 4：管道组合

`BaseLLM` 实现了 `Runnable[str, str]`，可以用 `|` 串联进管道：

```python
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

prompt = PromptTemplate("用一句话解释{concept}")
llm = FakeLLM(response_func=lambda p: f"{p}，简单说就是这样的")
parser = StrOutputParser()

chain = prompt | llm | parser

print(chain.invoke({"concept": "递归"}))
# "用一句话解释递归，简单说就是这样的"
```

管道类型流：

```
dict ──prompt──→ str ──llm──→ str ──parser──→ str
```

切换模型只需改一行：

```python
# 教学演示
llm = FakeLLM(response_func=lambda p: f"{p}，简单说就是这样的")

# 真实调用
# llm = ChatOpenAI(model="gpt-4o-mini")

chain = prompt | llm | parser  # 其余不变
```

### 4.5 场景 5：回调集成

```python
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

llm = FakeLLM(response_func=str.upper)
manager = CallbackManager([LoggingCallbackHandler()])

result = llm.invoke("hello", config={"callbacks": manager})
# [回调] LLM开始 | run_id=... | name=FakeLLM | prompts=['hello']
# [回调] LLM结束 | run_id=... | response=HELLO
```

回调自动触发，子类无需关心。自定义回调处理器：

```python
from mini_langchain.schema import BaseCallbackHandler

class TokenCountHandler(BaseCallbackHandler):
    def __init__(self):
        self.total_tokens = 0

    def on_llm_end(self, response, run_id, **kwargs):
        # 简单按字符数估算 token
        self.total_tokens += len(response)

handler = TokenCountHandler()
llm = FakeLLM(response_func=lambda p: p * 2)
llm.invoke("hello", config={"callbacks": CallbackManager([handler])})
llm.invoke("world", config={"callbacks": CallbackManager([handler])})
print(f"总 token: {handler.total_tokens}")  # 10 (hellohello + worldworld)
```

### 4.6 场景 6：OpenAI 真实调用

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."

from mini_langchain import PromptTemplate, ChatOpenAI, StrOutputParser

prompt = PromptTemplate("讲一个关于{topic}的笑话")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
parser = StrOutputParser()

chain = prompt | llm | parser
print(chain.invoke({"topic": "猫"}))
# 真实 GPT-4o-mini 返回的笑话
```

配合 `ChatPromptTemplate` 使用多角色消息：

```python
from mini_langchain.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是幽默的笑话大师"),
    ("human", "讲一个关于{topic}的笑话"),
])

chain = chat_prompt | ChatOpenAI() | StrOutputParser()
print(chain.invoke({"topic": "程序员"}))
```

`ChatOpenAI` 内部会把 `"System: ...\nHuman: ..."` 解析回消息列表发给 API。

### 4.7 场景 7：第三方兼容接口

`ChatOpenAI` 支持任何 OpenAI 兼容接口：

```python
# Azure OpenAI
llm = ChatOpenAI(
    model="gpt-4",
    api_key="azure-key",
    base_url="https://your-resource.openai.azure.com/openai/deployments/gpt-4/v1",
)

# 本地 vLLM
llm = ChatOpenAI(
    model="local-model",
    api_key="not-needed",
    base_url="http://localhost:8080/v1",
)

# DeepSeek
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key="deepseek-key",
    base_url="https://api.deepseek.com/v1",
)
```

只要接口兼容 OpenAI Chat Completions 格式，都能用 `ChatOpenAI` 调用。

### 4.8 场景 8：异步调用

```python
import asyncio
import os
os.environ["OPENAI_API_KEY"] = "sk-..."

from mini_langchain import ChatOpenAI

async def main():
    llm = ChatOpenAI(model="gpt-4o-mini")
    result = await llm._agenerate("你好")
    print(result)

asyncio.run(main())
```

异步调用适合并发场景——同时发起多个请求：

```python
async def batch_call():
    llm = ChatOpenAI(model="gpt-4o-mini")
    prompts = ["问题1", "问题2", "问题3"]
    results = await asyncio.gather(*[llm._agenerate(p) for p in prompts])
    return results
```

### 4.9 场景 9：异常处理

`invoke` 的模板方法会正确传播异常：

```python
from mini_langchain import FakeLLM
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

# 模拟总是失败的模型
llm = FakeLLM(response_func=lambda p: 1 / 0)  # 会抛 ZeroDivisionError

manager = CallbackManager([LoggingCallbackHandler()])

try:
    llm.invoke("hello", config={"callbacks": manager})
except ZeroDivisionError as e:
    print(f"捕获异常: {e}")
# [回调] LLM开始 | prompts=['hello']
# [回调] 错误 | error=division by zero
# 捕获异常: division by zero
```

回调记录了失败，异常正确传播给调用方。子类不需要写任何 try/except——模板方法处理了一切。

### 4.10 场景 10：自定义 LLM 子类

实现自己的模型只需继承 `BaseLLM` 并实现 `_generate`：

```python
from mini_langchain.llms import BaseLLM

class EchoLengthLLM(BaseLLM):
    """返回输入长度的模型。"""

    def _generate(self, prompt: str) -> str:
        return f"输入长度: {len(prompt)} 字符"

llm = EchoLengthLLM()
print(llm.invoke("你好世界"))  # "输入长度: 4 字符"
print(llm.llm_type)            # "EchoLengthLLM"
```

回调自动集成：

```python
manager = CallbackManager([LoggingCallbackHandler()])
llm.invoke("test", config={"callbacks": manager})
# [回调] LLM开始 | name=EchoLengthLLM | prompts=['test']
# [回调] LLM结束 | response=输入长度: 4 字符
```

这是模板方法模式的核心价值——子类只关心"做什么"，"怎么做"（回调、异常）由基类处理。

---

## 五、优势与局限

### 5.1 与官方 LangChain 对比

/// comparison | 对比官方实现

| 特性 | 官方 | 教学版 | 说明 |
|------|:----:|:------:|------|
| `BaseLLM` 抽象 | ✅ | ✅ | 统一接口 |
| 模板方法 + 回调 | ✅ | ✅ | `_generate` + `invoke` |
| FakeLLM | ✅ | ✅ | 零依赖教学 |
| ChatOpenAI | ✅ | ✅ | 真实调用 |
| 异步支持 | ✅ | ✅ | `_agenerate` |
| 第三方兼容接口 | ✅ | ✅ | `base_url` 参数 |
| 流式生成 | ✅ | ❌ | `stream()` 逐 token 返回 |
| 批量调用 | ✅ | ❌ | `batch()` 并行 |
| Function Calling | ✅ | ❌ | 原生工具调用 |
| Token 计数 | ✅ | ❌ | `get_num_tokens()` |
| 重试/超时 | ✅ | ❌ | `with_retry()` |
| `BaseChatModel` 区分 | ✅ | ❌ | 统一为 BaseLLM |
| 多模态（图片/音频） | ✅ | ❌ | 仅文本 |
| 缓存 | ✅ | ❌ | `llm.cache` |

教学版将官方的 `BaseLLM`（补全）和 `BaseChatModel`（对话）统一为一个类，降低理解成本。

///

### 5.2 教学版的优势

1. **零依赖教学**：`FakeLLM` 不需要任何外部包，所有示例开箱即跑；
2. **模板方法清晰**：`invoke` 和 `_generate` 的职责分离一目了然，是学习设计模式的优秀示例；
3. **三模式覆盖**：`FakeLLM` 的 echo/list/func 覆盖教学中 90% 的需求；
4. **类型简洁**：统一为 `Runnable[str, str]`，不需要区分 `BaseLLM` 和 `BaseChatModel`；
5. **异步支持**：`_agenerate` 提供基本的异步能力。

### 5.3 教学版的局限

1. **无流式生成**：不能逐 token 返回，长文本生成时用户要等待完整响应；
2. **无批量化**：`batch()` 需要手动用 `asyncio.gather` 或循环；
3. **无 Function Calling**：不能让模型原生调用工具，只能通过提示词模拟；
4. **无 Token 计数**：无法预估成本或自动截断上下文；
5. **无重试机制**：API 限流时不会自动重试，需要调用方自己处理；
6. **统一为 BaseLLM**：官方区分 `BaseLLM`（补全）和 `BaseChatModel`（对话），教学版统一为 `BaseLLM` 简化了类型但失去了一些语义精度。

### 5.4 何时应该升级到官方版

- 需要流式输出（打字机效果）→ 官方版 `stream()`；
- 需要批量并发 → 官方版 `batch()`；
- 需要 Function Calling / Tool Use → 官方版原生支持；
- 需要 Token 计数和成本控制 → 官方版 `get_num_tokens()`；
- 需要重试和超时 → 官方版 `with_retry()` / `with_timeout()`；
- 需要多模态（图片输入）→ 官方版支持。

教学版的定位是"理解抽象"，官方版的定位是"生产可用"。

---

## 六、延伸思考

### 6.1 模板方法模式的本质

<details>
<summary>展开详细分析</summary>

模板方法模式的本质是**控制反转**——基类控制流程，子类提供策略。在 `BaseLLM` 中：

- **基类控制**（不变部分）：回调触发顺序、异常处理、返回值；
- **子类提供**（可变部分）：`_generate` 的具体实现。

这与 Web 框架的中间件、Django 的 `get_queryset`、React 的生命周期方法是同一思想。框架定义"骨架"，用户填充"血肉"。

对比策略模式（把 `_generate` 作为参数传入）：

```python
# 策略模式
llm = BaseLLM(generate_func=lambda p: call_api(p))

# 模板方法
class MyLLM(BaseLLM):
    def _generate(self, prompt):
        return call_api(prompt)
```

模板方法的优势在于子类可以有多个方法和状态（`ChatOpenAI` 有 `model`、`temperature` 等），而策略模式只能传一个函数。对于"有状态、多方法"的抽象，模板方法更合适。

</details>

### 6.2 为什么区分 BaseLLM 和 BaseChatModel

<details>
<summary>展开详细分析</summary>

官方 LangChain 区分 `BaseLLM`（补全模型，`str → str`）和 `BaseChatModel`（对话模型，`messages → message`）。原因：

1. **API 差异**：补全 API（如 `/v1/completions`）接收纯文本，对话 API（如 `/v1/chat/completions`）接收消息列表；
2. **返回类型**：补全返回文本，对话返回 `BaseMessage` 对象；
3. **能力差异**：对话模型支持 system 消息、function calling，补全模型不支持。

教学版统一为 `BaseLLM`（`str → str`），原因：

1. **简化类型系统**：只有一个抽象类，学习成本更低；
2. **字符串通用**：`ChatPromptTemplate` 输出字符串，`ChatOpenAI` 内部解析，对外接口统一为 `str → str`；
3. **教学够用**：教学场景不需要区分补全和对话，统一接口让管道组合更简单。

代价是失去了一些类型安全——`ChatOpenAI` 接收的字符串可能是普通文本也可能是 `"Role: content"` 格式，类型系统无法区分。

</details>

### 6.3 _generate vs invoke 的命名约定

`_generate` 用下划线前缀表示"**子类应实现的受保护方法**"，`invoke` 是"**公共接口**"。这是 Python 的命名约定：

- `invoke`：公共方法，外部调用方使用；
- `_generate`：受保护方法，子类覆盖，不应被外部直接调用。

这种约定让 API 边界清晰：用户只应调用 `invoke`，子类只应实现 `_generate`。如果用户直接调用 `_generate`，会绕过回调和异常处理，失去模板方法的价值。

### 6.4 FakeLLM 的设计哲学

`FakeLLM` 合并了官方版的 `FakeLLM`、`FakeListLLM`、`FakeStreamingLLM` 等多个假模型。设计哲学是"**一个类，三种模式**"——通过构造参数切换行为，而非为每种行为定义一个类。

这违反了"单一职责原则"，但在教学场景下是合理的：

1. **减少类数量**：学习者不需要记住 5 个假模型类的区别；
2. **模式可组合**：虽然实际不组合，但用一个类表达"假模型可以做什么"更清晰；
3. **`__repr__` 显示模式**：`FakeLLM(mode=func)` 一眼看出当前模式。

生产代码中不建议这种设计——单一职责更易测试和维护。但教学中"一个类覆盖多种行为"减少了认知负担。

### 6.5 面试题

<details>
<summary>Q1: 为什么用 _generate 而不是让子类直接重写 invoke？</summary>

因为 `invoke` 包含了**横切关注点**（cross-cutting concerns）：回调触发、异常处理、日志记录。如果让子类直接重写 `invoke`，每个子类都要重复这些逻辑。

模板方法模式将"不变的骨架"（invoke）和"可变的步骤"（_generate）分离：
- 基类控制流程（回调 → 生成 → 回调）
- 子类只关心"如何生成"（_generate）

这与 Web 框架的中间件、Django 的 `get_queryset` 是同一思想。

</details>

<details>
<summary>Q2: FakeLLM 的三种模式优先级是什么？为什么这样设计？</summary>

优先级：`response_func` > `responses` > echo。设计理由：
- `response_func` 最灵活，能模拟任何行为，应当优先；
- `responses` 是预设回复，次之；
- echo 是兜底，最简单。

如果同时提供 `response_func` 和 `responses`，函数优先。这避免了"同时提供两种模式时行为不确定"的问题。

</details>

<details>
<summary>Q3: ChatOpenAI 为什么在 _generate 内部导入 openai，而不是在文件顶部？</summary>

延迟导入让 `openai` 成为**可选依赖**。教学版默认不安装 `openai`，如果在文件顶部导入，整个 `llms` 模块都无法加载，连 `FakeLLM` 都用不了。

在 `_generate` 内部导入，只有真正调用 `ChatOpenAI` 时才需要安装 `openai`。这让教学版核心零依赖，同时不牺牲真实调用能力。

</details>

<details>
<summary>Q4: _parse_prompt_to_messages 为什么把不匹配的行作为 user 消息？</summary>

兜底为 `user` 是因为：
1. 如果输入是普通文本（没有 `"Role: content"` 标记），应当作为用户消息发给模型；
2. 如果输入格式错误（如手动拼接的字符串），兜底为 `user` 比抛异常更友好；
3. OpenAI API 要求至少有一条消息，兜底保证不会返回空列表。

代价是格式错误不会被发现——模型会收到错误的消息结构，行为不可预测。生产中应当用更严格的解析或直接用 `BaseMessage` 对象。

</details>

<details>
<summary>Q5: 为什么 llm_type 是 property 而不是普通属性？</summary>

`property` 让子类可以覆盖它而不需要调用 `super().__init__()`。`ChatOpenAI` 覆盖 `llm_type` 返回 `f"chat-openai({self.model})"`，如果它是普通属性，子类要在 `__init__` 中设置 `self.llm_type = ...`，更繁琐且容易遗漏。

`property` 的默认实现返回类名，子类按需覆盖，这是"**钩子方法**"模式。

</details>

### 6.6 练习题

<details>
<summary>练习 1：实现一个带重试的 LLM 装饰器</summary>

**题目**：实现一个函数，给任意 `BaseLLM` 添加重试能力。

**参考答案**：

```python
import time
from mini_langchain.llms import BaseLLM

class RetryLLM(BaseLLM):
    def __init__(self, llm: BaseLLM, max_retries: int = 3, delay: float = 1.0):
        self._llm = llm
        self.max_retries = max_retries
        self.delay = delay

    def _generate(self, prompt: str) -> str:
        for attempt in range(self.max_retries):
            try:
                return self._llm._generate(prompt)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(self.delay)

llm = RetryLLM(ChatOpenAI(), max_retries=3, delay=2.0)
```

</details>

<details>
<summary>练习 2：实现一个带缓存的 LLM</summary>

**参考答案**：

```python
class CachedLLM(BaseLLM):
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

</details>

<details>
<summary>练习 3：实现流式 LLM 接口</summary>

**参考答案**：

```python
from collections.abc import Iterator

class StreamingLLM(BaseLLM):
    def stream(self, prompt: str) -> Iterator[str]:
        """逐 token 返回。"""
        result = self._generate(prompt)
        for char in result:
            yield char

llm = FakeLLM(response_func=lambda p: p * 2)
for token in llm.stream("hello"):
    print(token, end="", flush=True)
```

</details>

---

## 七、最佳实践

### 7.1 模型选择策略

| 场景 | 推荐模型 | 原因 |
|------|----------|------|
| 教学演示 | `FakeLLM` | 零依赖，开箱即跑 |
| 单元测试 | `FakeLLM(responses=[...])` | 可预测输出 |
| 开发调试 | `FakeLLM(response_func=...)` | 模拟特定行为 |
| 生产对话 | `ChatOpenAI(model="gpt-4o-mini")` | 性价比高 |
| 复杂推理 | `ChatOpenAI(model="gpt-4")` | 能力强 |
| 本地部署 | `ChatOpenAI(base_url="http://localhost:8080/v1")` | 数据不出本地 |

### 7.2 temperature 选择

- `temperature=0`：确定性输出，适合分类、提取、代码生成；
- `temperature=0.7`：平衡创造性和一致性，适合对话、翻译；
- `temperature=1.0`：高创造性，适合头脑风暴、创意写作；
- `temperature=2.0`：几乎随机，通常不实用。

### 7.3 回调使用时机

- **开发时**：用 `LoggingCallbackHandler` 记录所有调用，便于调试；
- **生产时**：用 LangSmith 等工具做监控和 trace；
- **不要**在每次调用都构造新的 `CallbackManager`——复用同一个实例更高效。

```python
# 推荐：复用 manager
manager = CallbackManager([LoggingCallbackHandler()])
for question in questions:
    llm.invoke(question, config={"callbacks": manager})

# 不推荐：每次构造
for question in questions:
    manager = CallbackManager([LoggingCallbackHandler()])  # 重复构造
    llm.invoke(question, config={"callbacks": manager})
```

### 7.4 异步 vs 同步

- **单次调用**：用同步 `invoke`，简单直接；
- **批量调用**：用异步 `_agenerate` + `asyncio.gather`，并发度高；
- **流式输出**：教学版不支持，用官方版 `stream()`。

```python
# 批量异步
import asyncio

async def batch():
    llm = ChatOpenAI()
    prompts = ["问题1", "问题2", "问题3"]
    return await asyncio.gather(*[llm._agenerate(p) for p in prompts])
```

### 7.5 API Key 管理

- **不要**在代码里硬编码 API Key；
- **用环境变量**或配置文件读取；
- **用 `.env` 文件**管理本地开发环境，但加入 `.gitignore`；
- **生产环境**用密钥管理服务（如 Vault、AWS Secrets Manager）。

```python
# 推荐
import os
api_key = os.environ["OPENAI_API_KEY"]  # 缺失会立即报错

# 不推荐
api_key = "sk-..."  # 硬编码，可能泄露
```

### 7.6 错误处理

`invoke` 会传播 `_generate` 抛出的所有异常。调用方应当捕获并处理：

```python
try:
    result = llm.invoke(prompt)
except Exception as e:
    logger.error(f"LLM 调用失败: {e}")
    # 降级策略：返回默认值、重试、切换模型
    result = "抱歉，服务暂时不可用"
```

常见异常：

- `ImportError`：未安装 `openai` 包；
- `AuthenticationError`：API Key 无效；
- `RateLimitError`：超出速率限制；
- `Timeout`：请求超时；
- `APIError`：其他 API 错误。

### 7.7 自定义 LLM 的检查清单

实现自定义 `BaseLLM` 子类时：

- [ ] 实现了 `_generate(self, prompt: str) -> str`；
- [ ] 覆盖了 `llm_type`（如果有意义的类型名）；
- [ ] 实现了 `__repr__`（便于调试）；
- [ ] 处理了可选依赖的延迟导入；
- [ ] 测试了回调是否正确触发；
- [ ] 测试了异常是否正确传播。

---

## 八、总结

`BaseLLM` 是 LLM 应用的"引擎抽象层"。它通过模板方法模式把"调用模型"标准化为 `invoke`（骨架）+ `_generate`（策略），让上层代码与具体模型解耦。

核心要点回顾：

1. **模板方法模式**：`invoke` 控制流程（回调、异常），`_generate` 提供策略（实际调用）。子类只需实现 `_generate`，回调和异常处理由基类统一管理；
2. **统一接口**：`Runnable[str, str]` 让所有模型可以互换，管道 `prompt | llm | parser` 中的 `llm` 可以是任何 `BaseLLM` 子类；
3. **FakeLLM 三模式**：echo（透传）、list（多轮）、func（自定义）覆盖教学中 90% 的需求，零依赖开箱即跑；
4. **ChatOpenAI 真实集成**：延迟导入 `openai` 包，`_parse_prompt_to_messages` 桥接字符串约定和消息列表格式，支持任何 OpenAI 兼容接口；
5. **回调自动集成**：`invoke` 自动触发 `on_llm_start` / `on_llm_end` / `on_error`，子类无需关心；
6. **教学版取舍**：统一 `BaseLLM` 和 `BaseChatModel`，不支持流式/批量/Function Calling，简化了类型系统但牺牲了部分能力。

理解了 `BaseLLM`，你就理解了 LLM 应用的"中段"——所有模型调用都经过这个抽象。下一章我们将看到管道如何把 `PromptTemplate`、`BaseLLM`、`Parser` 串联起来，形成完整的 LCEL 表达式。

---

/// note | 下一步
阅读 [3.1 LCEL 详解](03_lcel.md) 深入管道组合机制，或前往 [第四章 · 记忆](04_memory.md) 了解如何让模型"记住"对话。
///
