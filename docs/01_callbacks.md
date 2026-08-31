# 回调系统

> 为日志、监控、流式输出留出扩展点——BaseCallbackHandler 与 CallbackManager 的完整解析。

/// abstract | 实现阶段: P1
回调系统是框架的"神经系统"——它不改变执行逻辑，但让执行过程**可观察**。
本文从观察者模式出发，完整解析回调系统的设计动机、架构、源码和应用。
///

---

## 一、设计动机

### 1.1 问题：组件执行是黑盒

当 LLM 应用变复杂时，调试和监控变得极其困难：

```python
# 这个调用内部发生了什么？
result = chain.invoke({"question": "天气怎么样？"})

# 你想知道：
# - LLM 收到了什么 prompt？
# - LLM 返回了什么？
# - 调用了哪些工具？
# - 每一步耗时多少？
# - 为什么最终结果是这个？
```

**传统方案的局限**：

| 方案 | 问题 |
|------|------|
| 修改源码加 `print` | 侵入性强，无法配置，生产环境不可用 |
| 日志包装 | 无法感知内部执行流程，只能看到输入输出 |
| APM 工具 | 通用性能监控，不理解 LLM 语义 |

### 1.2 解决方案：回调钩子

**核心思想**：在组件执行的关键节点预留"钩子"（hook），用户挂载自定义处理器：

```python
class LoggingHandler(BaseCallbackHandler):
    def on_llm_start(self, prompt, **kwargs):
        print(f"LLM 开始: {prompt[:50]}...")

    def on_llm_end(self, response, **kwargs):
        print(f"LLM 结束: {response}")
```

这是**观察者模式**（Observer Pattern）的经典应用：

```mermaid
sequenceDiagram
    participant R as Runnable
    participant CM as CallbackManager
    participant H1 as Handler1 (日志)
    participant H2 as Handler2 (监控)

    R->>CM: on_llm_start(prompt)
    CM->>H1: on_llm_start(prompt)
    CM->>H2: on_llm_start(prompt)
    Note over R: 执行 LLM 调用
    R->>CM: on_llm_end(response)
    CM->>H1: on_llm_end(response)
    CM->>H2: on_llm_end(response)
```

### 1.3 为什么不用装饰器或 AOP？

| 方案 | 优势 | 劣势 |
|------|------|------|
| **回调系统** | 灵活、可组合、不侵入 | 需显式传递 config |
| 装饰器 | 简洁 | 难以传递上下文，难以组合 |
| AOP | 零侵入 | Python 生态支持差，调试困难 |
| 事件总线 | 解耦 | 过度设计，简单场景太重 |

回调系统在**灵活性和简洁性**之间取得了平衡：用户只需实现关心的钩子，框架自动在正确时机调用。

### 1.4 设计哲学

回调系统体现了三个重要的设计哲学：

1. **开放-封闭原则**：框架对扩展开放（添加 handler），对修改封闭（不需改源码）
2. **单一职责**：组件只负责执行，handler 只负责观察
3. **依赖注入**：通过 config 注入回调，而非硬编码

---

## 二、架构设计

### 2.1 类层次

```mermaid
graph TB
    BCH[BaseCallbackHandler<br/>定义 8 个钩子]
    BCH --> LCH[LoggingCallbackHandler<br/>日志打印]
    BCH --> SCH[StatsCallbackHandler<br/>性能统计]
    BCH --> CCH[CustomHandler<br/>用户自定义]

    CM[CallbackManager<br/>聚合多个 handler]
    CM -->|管理| BCH

    R[Runnable / BaseLLM] -->|config.callbacks| CM

    style BCH fill:#e1f5fe
    style CM fill:#fff3e0
    style R fill:#c8e6c9
```

### 2.2 钩子清单

| 钩子 | 触发时机 | 参数 | 典型用途 |
|------|----------|------|----------|
| `on_chain_start` | Chain 执行前 | serialized, inputs, run_id | 记录输入 |
| `on_chain_end` | Chain 执行后 | outputs, run_id | 记录输出 |
| `on_llm_start` | LLM 调用前 | serialized, prompts, run_id | 记录 prompt |
| `on_llm_end` | LLM 调用后 | response, run_id | 记录响应 |
| `on_tool_start` | Tool 执行前 | serialized, input_str, run_id | 记录工具调用 |
| `on_tool_end` | Tool 执行后 | output, run_id | 记录工具结果 |
| `on_text` | 任意文本事件 | text, run_id | Agent 中间思考 |
| `on_error` | 执行出错时 | error, run_id | 错误追踪 |

### 2.3 事件流

一次完整的 Chain 执行（`prompt | llm | parser`）触发的事件序列：

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as Chain
    participant CM as CallbackManager
    participant P as Prompt
    participant L as LLM
    participant PA as Parser

    U->>C: invoke(input, config)
    C->>CM: on_chain_start(inputs)
    CM-->>U: [回调] 链开始

    C->>P: invoke(input)
    P-->>C: prompt_text

    C->>L: invoke(prompt_text, config)
    L->>CM: on_llm_start(prompts)
    CM-->>U: [回调] LLM开始
    L-->>C: response
    L->>CM: on_llm_end(response)
    CM-->>U: [回调] LLM结束

    C->>PA: invoke(response)
    PA-->>C: parsed_result

    C->>CM: on_chain_end(outputs)
    CM-->>U: [回调] 链结束
    C-->>U: result
```

### 2.4 CallbackManager 的设计

CallbackManager 是**中介者模式**（Mediator Pattern）的应用：

- 组件只需与 CallbackManager 交互，不需知道有多少 handler
- CallbackManager 负责将事件转发给所有 handler
- handler 之间互不感知，彼此独立

```
组件 → CallbackManager → [Handler1, Handler2, Handler3]
```

### 2.5 run_id 的作用

每次执行分配一个唯一的 `run_id`（UUID），用于关联同一次执行的所有事件：

```python
# 一次 LLM 调用产生两个事件，通过 run_id 关联
on_llm_start(prompts=["你好"], run_id="abc123")
on_llm_end(response="你好!", run_id="abc123")  # 同一个 run_id
```

这在嵌套调用时尤为重要——通过 run_id 可以重建完整的执行树。

### 2.6 数据流

回调系统中的数据流是**单向**的：

```mermaid
graph LR
    E[执行事件] --> CM[CallbackManager]
    CM --> H1[Handler1]
    CM --> H2[Handler2]
    CM --> H3[Handler3]

    H1 --> O1[日志文件]
    H2 --> O2[监控系统]
    H3 --> O3[数据库]

    style E fill:#e1f5fe
    style CM fill:#fff3e0
```

事件从组件流出，经 CallbackManager 分发，到达各个 handler，最终写入不同的输出端。整个过程中，**组件不感知 handler 的存在，handler 不影响组件的执行**。

---

## 三、关键源码解析

### 3.1 BaseCallbackHandler —— 所有钩子默认空实现

```python
class BaseCallbackHandler:
    """回调处理器基类。

    子类按需重写钩子方法。未重写的方法默认空实现（no-op）。
    每个钩子都接收 ``run_id`` 用于关联同一次执行的事件。
    """

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """链开始执行时触发。"""

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """链执行完成时触发。"""

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """LLM 开始调用时触发。"""

    def on_llm_end(
        self,
        response: Any,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """LLM 调用完成时触发。"""

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """工具开始执行时触发。"""

    def on_tool_end(
        self,
        output: Any,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """工具执行完成时触发。"""

    def on_text(
        self,
        text: str,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """任意文本事件（如 Agent 的中间思考）。"""

    def on_error(
        self,
        error: BaseException,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """执行出错时触发。"""
```

**设计要点**：

1. **空实现而非抽象方法**：子类只需重写关心的钩子，其余自动跳过。这比 `abstractmethod` 更灵活。
2. **`**kwargs` 兜底**：未来添加新参数不会破坏现有 handler。
3. **`run_id` 贯穿始终**：每个钩子都接收 `run_id`，用于关联事件。

### 3.2 CallbackManager —— 多处理器分发

```python
class CallbackManager:
    """回调管理器：聚合多个 handler，统一转发事件。"""

    def __init__(self, handlers: list[BaseCallbackHandler] | None = None) -> None:
        self.handlers: list[BaseCallbackHandler] = handlers or []

    def add_handler(self, handler: BaseCallbackHandler) -> None:
        """添加回调处理器。"""
        self.handlers.append(handler)

    def _trigger(self, method_name: str, *args: Any, **kwargs: Any) -> None:
        """转发事件给所有 handler 的内部辅助方法。"""
        for handler in self.handlers:
            getattr(handler, method_name)(*args, **kwargs)
```

**`_trigger` 的精妙之处**：

用 `getattr` 动态调用方法，避免了为每个事件写一遍转发代码。这是 Python **鸭子类型**的典型应用——只要 handler 有同名方法，就能被调用。

**对比显式转发**：

```python
# 显式转发（冗余）
def on_llm_start(self, serialized, prompts, run_id, **kwargs):
    for h in self.handlers:
        h.on_llm_start(serialized, prompts, run_id, **kwargs)

def on_llm_end(self, response, run_id, **kwargs):
    for h in self.handlers:
        h.on_llm_end(response, run_id, **kwargs)

# ... 重复 8 次 ...

# _trigger 方式（简洁）
def _trigger(self, method_name, *args, **kwargs):
    for h in self.handlers:
        getattr(h, method_name)(*args, **kwargs)
```

### 3.3 LoggingCallbackHandler —— 日志处理器

```python
class LoggingCallbackHandler(BaseCallbackHandler):
    """简单的日志回调处理器：将所有事件打印到控制台。"""

    def __init__(self, *, verbose: bool = True) -> None:
        self.verbose = verbose

    def _log(self, event: str, run_id: UUID, **data: Any) -> None:
        if self.verbose:
            print(f"[回调] {event} | run_id={run_id.hex[:8]} | {data}")

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._log("LLM开始", run_id, name=serialized.get("name"), prompts=prompts)

    def on_llm_end(self, response: Any, run_id: UUID, **kwargs: Any) -> None:
        self._log("LLM结束", run_id, response=response)
```

**`_log` 辅助方法**：所有具体钩子都调用 `_log`，统一格式化逻辑。`verbose` 参数控制是否输出——生产环境可关闭。

### 3.4 ensure_callback_manager —— 便捷转换

```python
def ensure_callback_manager(
    config: dict[str, Any] | None,
) -> CallbackManager | None:
    """从 config 字典中提取 CallbackManager。"""
    if config is None:
        return None
    callbacks = config.get("callbacks")
    if callbacks is None:
        return None
    if isinstance(callbacks, CallbackManager):
        return callbacks
    if isinstance(callbacks, BaseCallbackHandler):
        return CallbackManager([callbacks])
    if isinstance(callbacks, list):
        return CallbackManager(callbacks)
    return None
```

这个函数支持三种传入方式，提升用户体验：

```python
# 方式1: 直接传 handler
llm.invoke("你好", config={"callbacks": LoggingCallbackHandler()})

# 方式2: 传 handler 列表
llm.invoke("你好", config={"callbacks": [handler1, handler2]})

# 方式3: 传 CallbackManager
llm.invoke("你好", config={"callbacks": CallbackManager([handler])})
```

### 3.5 回调在 BaseLLM 中的集成

```python
# BaseLLM.invoke 的回调集成（简化版）
def invoke(self, prompt: str, config=None) -> str:
    manager = ensure_callback_manager(config)

    # 触发 on_llm_start
    if manager:
        run_id = manager.on_llm_start(
            serialized={"name": self.llm_type},
            prompts=[prompt],
            run_id=None,
        )

    try:
        # �5 实际调用
        result = self._generate(prompt)

        # 触发 on_llm_end
        if manager:
            manager.on_llm_end(result, run_id=run_id)

        return result
    except Exception as e:
        # 触发 on_error
        if manager:
            manager.on_error(e, run_id=run_id)
        raise
```

这是**模板方法模式**的体现：`invoke` 定义了"回调 + 执行"的骨架，`_generate` 是可变部分。

---

## 四、实际应用场景

### 4.1 场景一：日志记录

最基础的用途——打印执行过程：

```python
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

manager = CallbackManager([LoggingCallbackHandler(verbose=True)])
llm = FakeLLM()
result = llm.invoke("你好", config={"callbacks": manager})

# 输出:
# [回调] LLM开始 | run_id=abc123 | name=FakeLLM | prompts=['你好']
# [回调] LLM结束 | run_id=abc123 | response=FakeLLM 收到: 你好
```

### 4.2 场景二：性能统计

自定义 handler 统计 LLM 调用耗时：

```python
import time
from mini_langchain.schema import BaseCallbackHandler

class StatsHandler(BaseCallbackHandler):
    def __init__(self):
        self.llm_calls = 0
        self.total_time = 0.0
        self._start_time = 0.0

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self._start_time = time.time()

    def on_llm_end(self, response, run_id, **kwargs):
        elapsed = time.time() - self._start_time
        self.total_time += elapsed
        self.llm_calls += 1

    @property
    def avg_time(self):
        return self.total_time / self.llm_calls if self.llm_calls > 0 else 0

handler = StatsHandler()
llm = FakeLLM()
for q in ["问题1", "问题2", "问题3"]:
    llm.invoke(q, config={"callbacks": CallbackManager([handler])})

print(f"LLM 调用 {handler.llm_calls} 次，平均耗时 {handler.avg_time:.3f}s")
```

### 4.3 场景三：错误追踪

捕获并记录所有异常：

```python
class ErrorTracker(BaseCallbackHandler):
    def __init__(self):
        self.errors = []

    def on_error(self, error, run_id, **kwargs):
        self.errors.append({
            "error": str(error),
            "run_id": run_id,
            "timestamp": time.time(),
        })

tracker = ErrorTracker()
# 如果 LLM 调用出错，错误会被自动记录
```

### 4.4 场景四：多 handler 组合

同时使用日志和统计：

```python
logging_handler = LoggingCallbackHandler(verbose=True)
stats_handler = StatsHandler()

manager = CallbackManager([logging_handler, stats_handler])
llm.invoke("你好", config={"callbacks": manager})

# 两个 handler 都会收到事件
# 日志 handler 打印事件
# 统计 handler 累计耗时
```

### 4.5 场景五：条件回调

根据环境决定是否启用回调：

```python
import os

def get_config():
    handlers = []
    if os.environ.get("DEBUG"):
        handlers.append(LoggingCallbackHandler())
    if os.environ.get("MONITOR"):
        handlers.append(StatsHandler())
    if handlers:
        return {"callbacks": CallbackManager(handlers)}
    return None

llm.invoke("你好", config=get_config())
```

### 4.6 场景六：Agent 执行追踪

在 Agent 执行过程中，回调可以追踪完整的推理链：

```python
class AgentTraceHandler(BaseCallbackHandler):
    def __init__(self):
        self.trace = []

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self.trace.append({"step": len(self.trace), "type": "llm_start", "prompt": prompts[0][:100]})

    def on_llm_end(self, response, run_id, **kwargs):
        self.trace.append({"step": len(self.trace), "type": "llm_end", "response": str(response)[:100]})

    def on_tool_start(self, serialized, input_str, run_id, **kwargs):
        self.trace.append({"step": len(self.trace), "type": "tool_start", "tool": serialized.get("name"), "input": input_str})

    def on_tool_end(self, output, run_id, **kwargs):
        self.trace.append({"step": len(self.trace), "type": "tool_end", "output": str(output)[:100]})

    def print_trace(self):
        for step in self.trace:
            print(f"  步骤{step['step']}: {step['type']} - {step}")
```

### 4.7 场景七：Token 计数

统计 LLM 调用的 token 消耗：

```python
class TokenCounter(BaseCallbackHandler):
    def __init__(self):
        self.total_tokens = 0
        self.calls = []

    def on_llm_end(self, response, run_id, **kwargs):
        # 假设 response 中包含 token 信息
        # 实际使用时需要从 LLM 响应中提取
        self.calls.append(response)
        # 简单估算：response 字符数 / 4
        self.total_tokens += len(str(response)) // 4
```

---

## 五、优势与局限

/// comparison | 对比官方实现
| 维度 | 本教学版 | 官方 LangChain |
|------|----------|----------------|
| 钩子数量 | 8 个同步 | 20+ 个（含异步） |
| 异步回调 | 不支持 | `async on_llm_start` 等 |
| Tag/Metadata | 不支持 | 支持，用于过滤和分组 |
| Run Tree | 不支持 | 嵌套追踪，可视化执行树 |
| LangSmith | 不支持 | 原生集成，一键上传 trace |
| 线程安全 | 不保证 | 保证 |
| 流式回调 | 不支持 | `on_llm_new_token` 逐 token |
| 自定义事件 | 不支持 | `ad_hoc_event` |
| 回调异常隔离 | 不支持 | handler 异常不影响主流程 |
///

### 5.1 教学版的优势

1. **简洁**：8 个钩子覆盖核心场景，不过度设计
2. **可读**：`_trigger` 方法展示了事件分发的本质
3. **可扩展**：添加新 handler 只需继承 BaseCallbackHandler
4. **零依赖**：不依赖任何外部库

### 5.2 教学版的局限

1. **无异步回调**：官方支持 `async on_llm_start`，教学版不支持
2. **无流式回调**：无法逐 token 接收（`on_llm_new_token`）
3. **无嵌套追踪**：无法重建执行树
4. **无线程安全**：多线程环境下可能出错
5. **无异常隔离**：handler 内异常会影响主流程

### 5.3 从教学版到官方的迁移

```python
# 教学版
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler
manager = CallbackManager([LoggingCallbackHandler()])
llm.invoke("你好", config={"callbacks": manager})

# 官方版（API 几乎一致）
from langchain.callbacks import CallbackManager, LoggingCallbackHandler
manager = CallbackManager([LoggingCallbackHandler()])
llm.invoke("你好", config={"callbacks": manager})

# 官方版还支持更多功能
from langchain.callbacks import get_openai_callback
with get_openai_callback() as cb:
    result = llm.invoke("你好")
    print(f"Token 用量: {cb.total_tokens}")
```

---

## 六、延伸思考

### 6.1 回调系统 vs 中间件

| 维度 | 回调系统 | 中间件（如 Express） |
|------|----------|----------------------|
| 方向 | 横切关注点 | 请求管道 |
| 执行 | 被动触发 | 主动调用 next() |
| 顺序 | 并行分发 | 串行链式 |
| 适合 | 观察和记录 | 修改和拦截 |

回调系统是**只读观察者**——它记录事件但不修改执行流程。中间件可以**拦截和修改**请求。两者互补，不互斥。

### 6.2 回调系统 vs 事件总线

| 维度 | 回调系统 | 事件总线 |
|------|----------|----------|
| 耦合度 | 组件知道 CallbackManager | 完全解耦 |
| 性能 | 直接调用，快 | 队列分发，稍慢 |
| 适用 | 单进程 | 跨进程/分布式 |
| 复杂度 | 低 | 高 |

教学版选择回调系统而非事件总线，因为 LLM 应用通常在单进程内执行，不需要跨进程通信的复杂性。

### 6.3 回调系统的演进

```mermaid
timeline
    title 回调系统演进
    2022 : LangChain v0.0 : 简单 print 回调
    2023 : LangChain v0.1 : 完整回调系统 + LangSmith
    2024 : LangChain v0.2 : 异步回调 + Run Tree
    2025 : LangGraph : 基于图的事件系统
```

### 6.4 从回调到事件溯源

回调系统是**事件溯源**（Event Sourcing）的简化版：

- 每次执行产生一系列事件（`on_llm_start`, `on_llm_end`, ...）
- 这些事件可以被记录、回放、分析
- 理论上，有了完整的事件日志，可以重建任何执行

LangSmith 就是这个思路的产物——它收集所有回调事件，构建可视化的执行树。

### 6.5 面试题

**Q1: 为什么 BaseCallbackHandler 的钩子用空实现而非 abstractmethod？**

A: 空实现允许子类只重写关心的钩子，其余自动跳过。如果用 abstractmethod，子类必须实现所有方法，即使大部分都是空操作——这违反了接口隔离原则。

**Q2: CallbackManager 的 `_trigger` 方法为什么用 `getattr`？**

A: 避免为 8 个事件写 8 个几乎相同的转发方法。`getattr` + 动态调用是 Python 的典型简化手段，代价是失去类型检查。在类型安全要求高的场景，可以用 `Protocol` 或代码生成替代。

**Q3: 回调系统如何保证不阻塞主流程？**

A: 教学版中回调是同步的，会阻塞主流程。生产系统通常用异步回调（`async on_llm_start`）或将回调放入队列异步处理。官方 LangChain 支持异步回调，LangSmith 用后台线程上传事件。

**Q4: 为什么回调系统不适合实现缓存？**

A: 回调系统是**只读观察者**——它只能观察事件，不能修改执行流程。缓存需要在 LLM 调用前检查是否命中，如果命中则跳过实际调用——这需要**拦截**能力，超出了回调系统的设计范围。缓存应该用装饰器或 `with_fallbacks` 等机制实现。

### 6.6 练习

1. **实现一个 TokenCountHandler**：统计 LLM 调用的总 token 数（提示：在 `on_llm_end` 中解析 response）

2. **实现一个 CachingHandler**：在 `on_llm_start` 时检查缓存，如果命中则跳过实际调用（提示：这需要修改执行流程，纯回调无法做到——思考为什么）

3. **实现一个 RateLimitHandler**：限制 LLM 调用频率，超限时抛出异常

4. **实现一个 TraceHandler**：记录完整的执行轨迹，支持打印和导出 JSON

5. **思考题**：回调系统为什么不能修改执行结果？如果需要修改（如缓存命中时返回缓存结果），应该用什么模式？

---

## 七、最佳实践

### 7.1 何时使用回调

| 场景 | 推荐 | 原因 |
|------|------|------|
| 日志记录 | ✅ | 经典观察者场景 |
| 性能监控 | ✅ | 非侵入式统计 |
| 错误追踪 | ✅ | 统一异常收集 |
| 缓存 | ❌ | 需要修改流程，用装饰器 |
| 重试 | ❌ | 需要控制流程，用 with_retry |
| 限流 | ⚠️ | 可用回调触发异常，但不优雅 |
| 审计日志 | ✅ | 记录谁在什么时候调用了什么 |
| 调试 | ✅ | 临时查看执行流程 |

### 7.2 handler 设计原则

1. **只读不写**：handler 应只观察，不修改执行状态
2. **快速执行**：handler 不应阻塞主流程，耗时操作用异步
3. **异常隔离**：handler 内异常不应影响主流程（教学版未实现，官方版有 try-except 保护）
4. **无状态优先**：有状态 handler 需注意线程安全
5. **幂等性**：同一事件多次触发不应产生副作用

### 7.3 调试技巧

```python
# 快速调试：用 LoggingCallbackHandler 查看执行流程
from mini_langchain.schema import LoggingCallbackHandler, CallbackManager

config = {"callbacks": CallbackManager([LoggingCallbackHandler(verbose=True)])}
chain.invoke(input, config=config)
# 观察输出，了解每一步发生了什么
```

### 7.4 生产环境建议

```python
# 生产环境：多 handler 组合
handlers = []

if settings.DEBUG:
    handlers.append(LoggingCallbackHandler(verbose=True))

if settings.MONITOR:
    handlers.append(StatsHandler())

if settings.SENTRY_DSN:
    handlers.append(SentryHandler())

if handlers:
    config = {"callbacks": CallbackManager(handlers)}
else:
    config = None

chain.invoke(input, config=config)
```

---

## 八、总结

回调系统是框架的"基础设施"——它不显眼，但不可或缺。通过本文你了解了：

1. **设计动机**：让执行过程可观察，不侵入业务代码
2. **架构设计**：BaseCallbackHandler 定义钩子，CallbackManager 分发事件
3. **源码解析**：空实现策略、`_trigger` 动态转发、`ensure_callback_manager` 便捷转换
4. **应用场景**：日志、统计、错误追踪、多 handler 组合、Agent 追踪、Token 计数
5. **局限对比**：无异步、无流式、无嵌套追踪——教学版裁剪了这些生产特性
6. **延伸思考**：回调是观察者模式的应用，是事件溯源的简化版
7. **最佳实践**：只读不写、快速执行、异常隔离
8. **面试题和练习**：巩固对回调系统设计的理解

回调系统的核心洞察是：**在固定节点预留钩子，将控制权交给用户**。这个简单的思想，支撑了整个框架的可观察性。

---

## 九、源码逐行深度注释

本节对回调系统的核心源码进行逐行注释，帮助读者理解每一行的设计意图。

### 9.1 BaseCallbackHandler 逐行注释

```python
class BaseCallbackHandler:
    # ↑ 使用普通类而非 ABC，因为我们要的是"可选重写"而非"强制实现"
    # 如果用 ABC + abstractmethod，子类必须实现所有 8 个方法，即使只关心一个
    # 这违反了接口隔离原则（ISP）

    """回调处理器基类。"""

    # ─── on_chain_start ───────────────────────────────────────────
    def on_chain_start(
        self,
        serialized: dict[str, Any],  # 组件的序列化信息，如 {"name": "LLMChain"}
        inputs: dict[str, Any],      # 链的输入字典，如 {"topic": "猫"}
        run_id: UUID,                # 本次执行的唯一标识，用于关联 start/end 事件
        **kwargs: Any,               # 兜底参数，未来扩展时不破坏现有 handler
    ) -> None:
        """链开始执行时触发。"""
        # 空实现（no-op）：子类按需重写
        # 不用 pass 而用 docstring，更清晰

    # ─── on_chain_end ─────────────────────────────────────────────
    def on_chain_end(
        self,
        outputs: dict[str, Any],     # 链的输出
        run_id: UUID,                # 与 on_chain_start 同一个 run_id
        **kwargs: Any,
    ) -> None:
        """链执行完成时触发。"""

    # ─── on_llm_start ─────────────────────────────────────────────
    def on_llm_start(
        self,
        serialized: dict[str, Any],  # LLM 的序列化信息，如 {"name": "OpenAI"}
        prompts: list[str],          # 发送给 LLM 的 prompt 列表（支持批量）
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """LLM 开始调用时触发。"""
        # prompts 是列表而非单个字符串，因为 LLM 支持批量调用
        # 即使单次调用也传 [prompt]，保持接口统一

    # ─── on_llm_end ───────────────────────────────────────────────
    def on_llm_end(
        self,
        response: Any,               # LLM 的响应（类型多样，故用 Any）
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """LLM 调用完成时触发。"""
        # response 用 Any 而非具体类型，因为不同 LLM 返回不同结构
        # OpenAI 返回 ChatResponse，FakeLLM 返回 str，等等

    # ─── on_tool_start ────────────────────────────────────────────
    def on_tool_start(
        self,
        serialized: dict[str, Any],  # 工具的序列化信息
        input_str: str,              # 工具的输入字符串
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """工具开始执行时触发。"""

    # ─── on_tool_end ──────────────────────────────────────────────
    def on_tool_end(
        self,
        output: Any,                 # 工具的输出
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """工具执行完成时触发。"""

    # ─── on_text ──────────────────────────────────────────────────
    def on_text(
        self,
        text: str,                   # 任意文本（如 Agent 的中间思考）
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """任意文本事件。"""
        # 这是一个"万能"钩子，用于不属于上述类别的事件
        # 例如 Agent 的 "Thought: ..."、"Action: ..." 等

    # ─── on_error ─────────────────────────────────────────────────
    def on_error(
        self,
        error: BaseException,        # 异常对象
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """执行出错时触发。"""
        # 接收 BaseException 而非 Exception，以捕获所有异常
        # 注意：handler 内不应再抛异常，否则会中断主流程
```

**关键设计决策汇总**：

| 决策 | 选择 | 理由 |
|------|------|------|
| 基类类型 | 普通类 | 允许子类只重写关心的方法 |
| 参数兜底 | `**kwargs` | 未来扩展不破坏兼容 |
| `run_id` 类型 | `UUID` | 全局唯一，支持嵌套追踪 |
| `response` 类型 | `Any` | 不同 LLM 返回不同结构 |
| 错误类型 | `BaseException` | 捕获所有异常包括 KeyboardInterrupt |

### 9.2 CallbackManager._trigger 逐行注释

```python
def _trigger(self, method_name: str, *args: Any, **kwargs: Any) -> None:
    """转发事件给所有 handler 的内部辅助方法。"""

    # method_name: 字符串形式的方法名，如 "on_llm_start"
    # *args: 位置参数，如 (serialized, prompts, run_id)
    # **kwargs: 关键字参数，兜底用

    for handler in self.handlers:
        # ↑ 遍历所有注册的 handler
        # 注意：教学版没有 try-except，handler 异常会中断遍历
        # 官方版会用 try-except 隔离 handler 异常

        getattr(handler, method_name)(*args, **kwargs)
        # ↑ getattr 动态获取方法，然后立即调用
        # 等价于：
        #   if method_name == "on_llm_start":
        #       handler.on_llm_start(*args, **kwargs)
        #   elif method_name == "on_llm_end":
        #       handler.on_llm_end(*args, **kwargs)
        #   ...
        # 但用 getattr 避免了 8 个 if-elif 分支

        # 代价：失去静态类型检查，IDE 无法提示
        # 收益：代码量从 8×N 行减少到 2 行
```

### 9.3 ensure_callback_manager 逐行注释

```python
def ensure_callback_manager(
    config: dict[str, Any] | None,   # 可能包含 callbacks 的配置字典
) -> CallbackManager | None:
    """从 config 字典中提取 CallbackManager。"""

    # ─── 防御性编程：处理 None 输入 ───
    if config is None:
        return None
    # 用户可能传 config=None，表示不需要回调

    # ─── 提取 callbacks 字段 ───
    callbacks = config.get("callbacks")
    if callbacks is None:
        return None
    # config 存在但没有 callbacks 键，也不需要回调

    # ─── 情况 1：已经是 CallbackManager ───
    if isinstance(callbacks, CallbackManager):
        return callbacks
    # 直接返回，避免重复包装

    # ─── 情况 2：单个 handler ───
    if isinstance(callbacks, BaseCallbackHandler):
        return CallbackManager([callbacks])
    # 自动包装为 CallbackManager，提升用户体验

    # ─── 情况 3：handler 列表 ───
    if isinstance(callbacks, list):
        return CallbackManager(callbacks)
    # 假设列表元素都是 handler，直接构造 CallbackManager

    # ─── 情况 4：未知类型 ───
    return None
    # 静默返回 None 而非抛异常，因为回调是可选的
    # 这种"宽容"设计降低了使用门槛
```

---

## 十、更多应用场景

### 10.1 场景八：Sentry 集成

将 LLM 调用错误上报到 Sentry：

```python
import sentry_sdk
from mini_langchain.schema import BaseCallbackHandler


class SentryErrorHandler(BaseCallbackHandler):
    """将执行错误上报到 Sentry。"""

    def on_error(self, error, run_id, **kwargs):
        # 捕获异常并上报到 Sentry
        sentry_sdk.capture_exception(
            error,
            extra={"run_id": str(run_id)},
        )


class SentryPerformanceHandler(BaseCallbackHandler):
    """用 Sentry 追踪 LLM 调用性能。"""

    def __init__(self):
        self._transactions = {}

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        # 开始一个 Sentry transaction
        transaction = sentry_sdk.start_transaction(
            name=f"llm_call_{serialized.get('name', 'unknown')}",
            op="llm",
        )
        self._transactions[run_id] = transaction

    def on_llm_end(self, response, run_id, **kwargs):
        # 结束 transaction
        if transaction := self._transactions.pop(run_id, None):
            transaction.finish()

    def on_error(self, error, run_id, **kwargs):
        # 标记 transaction 为失败
        if transaction := self._transactions.pop(run_id, None):
            transaction.set_status("internal_error")
            transaction.finish()
```

### 10.2 场景九：流式回调模拟

虽然教学版不支持真正的流式回调，但可以模拟逐 token 输出：

```python
import time
from mini_langchain.schema import BaseCallbackHandler


class StreamingSimulatorHandler(BaseCallbackHandler):
    """模拟流式输出：逐字打印 LLM 响应。"""

    def __init__(self, delay: float = 0.02):
        self.delay = delay
        self._current_response = ""

    def on_llm_end(self, response, run_id, **kwargs):
        text = str(response)
        for char in text:
            print(char, end="", flush=True)
            time.sleep(self.delay)
        print()  # 换行


# 使用
handler = StreamingSimulatorHandler(delay=0.01)
llm.invoke("讲一个长故事", config={"callbacks": CallbackManager([handler])})
# 逐字打印效果
```

### 10.3 场景十：审计日志

记录所有 LLM 调用，满足合规要求：

```python
import json
import time
from pathlib import Path


class AuditLogHandler(BaseCallbackHandler):
    """审计日志：记录所有 LLM 调用到文件。"""

    def __init__(self, log_path: str = "audit.log"):
        self.log_path = Path(log_path)
        self._pending = {}  # run_id → 开始时间

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self._pending[run_id] = {
            "timestamp": time.time(),
            "model": serialized.get("name"),
            "prompts": prompts,
        }

    def on_llm_end(self, response, run_id, **kwargs):
        if start_info := self._pending.pop(run_id, None):
            entry = {
                "event": "llm_call",
                "start_time": start_info["timestamp"],
                "end_time": time.time(),
                "duration": time.time() - start_info["timestamp"],
                "model": start_info["model"],
                "prompts": start_info["prompts"],
                "response": str(response),
                "run_id": str(run_id),
            }
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def on_error(self, error, run_id, **kwargs):
        if start_info := self._pending.pop(run_id, None):
            entry = {
                "event": "llm_error",
                "timestamp": time.time(),
                "model": start_info["model"],
                "error": str(error),
                "run_id": str(run_id),
            }
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
```

### 10.4 场景十一：成本估算

根据模型和 token 数估算调用成本：

```python
class CostEstimatorHandler(BaseCallbackHandler):
    """估算 LLM 调用成本。"""

    # 模型定价（每 1K token 的美元价格）
    PRICING = {
        "gpt-4": {"input": 0.03, "output": 0.06},
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        "fakellm": {"input": 0.0, "output": 0.0},
    }

    def __init__(self):
        self.total_cost = 0.0
        self._input_tokens = 0

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        # 粗算输入 token 数（4 字符 ≈ 1 token）
        self._input_tokens = sum(len(p) // 4 for p in prompts)

    def on_llm_end(self, response, run_id, **kwargs):
        model_name = "fakellm"  # 实际从 serialized 获取
        output_tokens = len(str(response)) // 4
        pricing = self.PRICING.get(model_name, {"input": 0, "output": 0})
        cost = (
            self._input_tokens / 1000 * pricing["input"]
            + output_tokens / 1000 * pricing["output"]
        )
        self.total_cost += cost
        print(f"本次调用成本: ${cost:.4f}, 累计: ${self.total_cost:.4f}")
```

### 10.5 场景十二：Prometheus 指标导出

```python
class PrometheusHandler(BaseCallbackHandler):
    """导出 Prometheus 指标。"""

    def __init__(self):
        self.llm_calls_total = 0
        self.llm_errors_total = 0
        self._start_times = {}

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self.llm_calls_total += 1
        self._start_times[run_id] = time.time()

    def on_llm_end(self, response, run_id, **kwargs):
        # 实际中用 prometheus_client 的 Histogram
        duration = time.time() - self._start_times.pop(run_id, time.time())
        print(f"llm_duration_seconds: {duration}")

    def on_error(self, error, run_id, **kwargs):
        self.llm_errors_total += 1

    def export_metrics(self):
        return {
            "llm_calls_total": self.llm_calls_total,
            "llm_errors_total": self.llm_errors_total,
        }
```

### 10.6 场景十三：执行树可视化

```python
class ExecutionTreeHandler(BaseCallbackHandler):
    """构建并打印执行树。"""

    def __init__(self):
        self.events = []
        self._depth = 0

    def on_chain_start(self, serialized, inputs, run_id, **kwargs):
        self.events.append(("  " * self._depth + f"├─ Chain 开始: {serialized.get('name', '?')}"))
        self._depth += 1

    def on_chain_end(self, outputs, run_id, **kwargs):
        self._depth -= 1
        self.events.append(("  " * self._depth + f"└─ Chain 结束"))

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self.events.append(("  " * self._depth + f"├─ LLM 开始: {serialized.get('name', '?')}"))
        self._depth += 1

    def on_llm_end(self, response, run_id, **kwargs):
        self._depth -= 1
        self.events.append(("  " * self._depth + f"└─ LLM 结束"))

    def print_tree(self):
        for event in self.events:
            print(event)
```

---

## 十一、设计模式深入分析

### 11.1 观察者模式（Observer Pattern）

回调系统是观察者模式的经典实现：

```mermaid
graph LR
    S[Subject<br/>组件] -->|attach| H1[Observer 1<br/>日志]
    S -->|attach| H2[Observer 2<br/>监控]
    S -->|attach| H3[Observer 3<br/>审计]
    S -->|notify| CM[CallbackManager]
    CM --> H1
    CM --> H2
    CM --> H3
```

**观察者模式的三要素**：

1. **Subject（主题）**：被观察的对象，即 LLM、Chain 等组件
2. **Observer（观察者）**：即 `BaseCallbackHandler` 的子类
3. **通知机制**：即 `CallbackManager._trigger`

**与经典观察者的差异**：

| 维度 | 经典观察者 | 回调系统 |
|------|-----------|----------|
| 通知方式 | 单一 `update` 方法 | 多个具名钩子 |
| 数据传递 | 推模型或拉模型 | 推模型（参数直接传入） |
| 观察者注册 | `attach/detach` | `add_handler` 或 config |
| 事件类型 | 单一事件 | 8 种不同事件 |

### 11.2 中介者模式（Mediator Pattern）

`CallbackManager` 充当组件与 handler 之间的中介者：

```
没有中介者：                    有中介者：
组件 → Handler1                 组件 → CallbackManager → Handler1
组件 → Handler2                       ↓ → Handler2
组件 → Handler3                       ↓ → Handler3
组件需要知道所有 handler        组件只需知道 CallbackManager
```

**中介者的职责**：

1. **转发**：将组件的事件转发给所有 handler
2. **隔离**：handler 之间互不感知
3. **简化**：组件只需与一个对象交互

### 11.3 依赖注入（Dependency Injection）

回调通过 `config` 参数注入，而非硬编码：

```python
# ❌ 硬编码：组件内部直接创建 handler
class BadLLM:
    def invoke(self, prompt):
        handler = LoggingCallbackHandler()  # 硬编码
        handler.on_llm_start(...)
        result = self._generate(prompt)
        handler.on_llm_end(...)
        return result

# ✅ 依赖注入：通过 config 注入
class GoodLLM:
    def invoke(self, prompt, config=None):
        manager = ensure_callback_manager(config)  # 从外部注入
        if manager:
            manager.on_llm_start(...)
        result = self._generate(prompt)
        if manager:
            manager.on_llm_end(...)
        return result
```

**依赖注入的好处**：

1. **可测试**：测试时可以不传 config（无回调）或传 mock handler
2. **可配置**：不同环境注入不同 handler（开发用日志，生产用监控）
3. **松耦合**：组件不依赖具体 handler 实现

### 11.4 模板方法模式

`BaseLLM.invoke` 是模板方法，定义了"回调 + 执行"的骨架：

```python
def invoke(self, prompt, config=None):
    # 骨架步骤 1：触发开始回调
    manager = ensure_callback_manager(config)
    if manager:
        manager.on_llm_start(...)

    try:
        # 骨架步骤 2：实际执行（可变部分，由子类实现）
        result = self._generate(prompt)

        # 骨架步骤 3：触发结束回调
        if manager:
            manager.on_llm_end(...)
        return result
    except Exception as e:
        # 骨架步骤 4：触发错误回调
        if manager:
            manager.on_error(...)
        raise
```

`_generate` 是抽象方法，由 `FakeLLM`、`OpenAI` 等子类实现。模板方法保证了回调始终在正确时机触发，子类无需关心回调逻辑。

---

## 十二、性能分析与优化建议

### 12.1 回调系统的性能开销

```python
# 无回调
result = llm.invoke("你好")
# 开销：仅 LLM 调用时间

# 有回调
result = llm.invoke("你好", config={"callbacks": manager})
# 开销：LLM 调用时间 + 回调处理时间
```

**各部分开销估算**：

| 操作 | 耗时 | 说明 |
|------|------|------|
| `ensure_callback_manager` | ~1μs | 字典查找 + isinstance 检查 |
| `on_llm_start` 转发 | ~5μs | 遍历 handler + getattr |
| `LoggingCallbackHandler.on_llm_start` | ~10μs | print 格式化 |
| `StatsHandler.on_llm_start` | ~1μs | time.time() |
| `on_llm_end` 转发 | ~5μs | 同上 |
| LLM 调用 | ~500ms-5s | 网络请求 |
| **回调总开销** | **~20-50μs** | **占 LLM 调用的 0.01%** |

**结论**：回调开销远小于 LLM 调用，通常可忽略。

### 12.2 优化建议

#### 优化 1：批量事件处理

```python
class BatchHandler(BaseCallbackHandler):
    """批量处理事件，减少 I/O 次数。"""

    def __init__(self, batch_size=100):
        self.batch_size = batch_size
        self.buffer = []

    def on_llm_end(self, response, run_id, **kwargs):
        self.buffer.append({"response": response, "run_id": run_id})
        if len(self.buffer) >= self.batch_size:
            self._flush()

    def _flush(self):
        # 批量写入，如数据库批量插入
        for event in self.buffer:
            ...  # 处理
        self.buffer.clear()
```

#### 优化 2：异步回调

```python
import asyncio


class AsyncHandler(BaseCallbackHandler):
    """将耗时回调放入异步任务。"""

    def __init__(self):
        self.loop = asyncio.get_event_loop()

    def on_llm_end(self, response, run_id, **kwargs):
        # 不阻塞主流程，异步处理
        self.loop.create_task(self._async_log(response, run_id))

    async def _async_log(self, response, run_id):
        await asyncio.sleep(0)  # 让出控制权
        # 实际的异步日志写入
        ...
```

#### 优化 3：条件回调

```python
class ConditionalHandler(BaseCallbackHandler):
    """只在满足条件时处理事件。"""

    def __init__(self, condition_func, inner_handler):
        self.condition_func = condition_func
        self.inner_handler = inner_handler

    def on_llm_end(self, response, run_id, **kwargs):
        if self.condition_func(response):
            self.inner_handler.on_llm_end(response, run_id, **kwargs)

# 只记录超过 1000 字符的响应
handler = ConditionalHandler(
    condition_func=lambda r: len(str(r)) > 1000,
    inner_handler=LoggingCallbackHandler(),
)
```

### 12.3 性能基准测试

```python
import timeit
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

llm = FakeLLM()
manager = CallbackManager([LoggingCallbackHandler(verbose=False)])

# 无回调
t1 = timeit.timeit(lambda: llm.invoke("测试"), number=10000)

# 有回调
t2 = timeit.timeit(
    lambda: llm.invoke("测试", config={"callbacks": manager}),
    number=10000,
)

print(f"无回调: {t1:.3f}s")
print(f"有回调: {t2:.3f}s")
print(f"回调开销: {(t2-t1)/10000*1000:.1f}μs/次")
```

---

## 十三、安全考虑

### 13.1 敏感信息泄露

回调可能记录敏感信息（PII、密钥等）：

```python
# ❌ 危险：日志中可能包含用户敏感信息
class UnsafeLoggingHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        print(f"Prompt: {prompts}")  # 可能包含用户隐私

# ✅ 安全：脱敏后记录
class SafeLoggingHandler(BaseCallbackHandler):
    SENSITIVE_KEYS = ["password", "token", "ssn", "credit_card"]

    def _redact(self, text: str) -> str:
        for key in self.SENSITIVE_KEYS:
            text = text.replace(key, "***REDACTED***")
        return text

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        safe_prompts = [self._redact(p) for p in prompts]
        print(f"Prompt: {safe_prompts}")
```

### 13.2 Handler 异常隔离

教学版中 handler 异常会中断主流程，这是安全隐患：

```python
# 教学版：handler 异常会中断执行
class BadHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        raise RuntimeError("handler 出错")

# llm.invoke("你好", config={"callbacks": CallbackManager([BadHandler()])})
# ↑ 这会抛 RuntimeError，LLM 调用被中断

# 改进版：异常隔离的 CallbackManager
class SafeCallbackManager(CallbackManager):
    def _trigger(self, method_name, *args, **kwargs):
        for handler in self.handlers:
            try:
                getattr(handler, method_name)(*args, **kwargs)
            except Exception as e:
                # 记录但不中断
                import logging
                logging.warning(f"Handler {handler} 出错: {e}")
```

### 13.3 回调注入攻击

`config` 来自用户输入时，需验证 handler 类型：

```python
# ❌ 危险：接受任意 config
def process(user_input, user_config):
    return llm.invoke(user_input, config=user_config)

# ✅ 安全：验证 config
def safe_process(user_input, user_config):
    if user_config and "callbacks" in user_config:
        callbacks = user_config["callbacks"]
        if isinstance(callbacks, list):
            for h in callbacks:
                if not isinstance(h, BaseCallbackHandler):
                    raise ValueError(f"非法 handler: {type(h)}")
    return llm.invoke(user_input, config=user_config)
```

---

## 十四、历史演进时间线

```mermaid
timeline
    title 回调系统历史演进
    2022 Q1 : LangChain v0.0
            : 简单 print 回调
            : BaseCallbackHandler 诞生

    2022 Q3 : LangChain v0.0.200+
            : 完整回调系统
            : 8 个同步钩子

    2023 Q1 : LangChain v0.0.300+
            : 异步回调支持
            : async on_llm_start 等

    2023 Q2 : LangSmith 发布
            : 原生集成回调
            : 可视化执行树

    2023 Q4 : LangChain v0.1
            : Run Tree 支持
            : 嵌套追踪
            : Tag/Metadata 过滤

    2024 Q1 : LangChain v0.2
            : 流式回调 on_llm_new_token
            : 自定义事件 ad_hoc_event

    2024 Q3 : LangGraph 发布
            : 基于图的事件系统
            : 状态机回调

    2025 : LangChain v0.3+
          : 回调系统重构
          : 与 LangGraph 深度整合
```

**关键里程碑详解**：

| 时间 | 事件 | 意义 |
|------|------|------|
| 2022 Q1 | BaseCallbackHandler 诞生 | 回调系统起点 |
| 2022 Q3 | 完整回调系统 | 8 个钩子覆盖核心场景 |
| 2023 Q1 | 异步回调 | 支持异步 LLM 调用 |
| 2023 Q2 | LangSmith 集成 | 可观测性达到生产级 |
| 2023 Q4 | Run Tree | 嵌套调用可视化 |
| 2024 Q1 | 流式回调 | 逐 token 监控 |
| 2024 Q3 | LangGraph | 图编排的事件系统 |

---

## 十五、与其他框架回调系统对比

### 15.1 与 PyTorch Hook 对比

PyTorch 的 hook 系统用于深度学习的梯度追踪：

```python
# PyTorch 的 hook
import torch

layer = torch.nn.Linear(10, 5)

# 注册 forward hook
def forward_hook(module, input, output):
    print(f"Layer output shape: {output.shape}")

layer.register_forward_hook(forward_hook)

# 注册 backward hook
def backward_hook(module, grad_input, grad_output):
    print(f"Gradient shape: {grad_output[0].shape}")

layer.register_full_backward_hook(backward_hook)
```

| 维度 | LangChain 回调 | PyTorch Hook |
|------|---------------|--------------|
| 领域 | LLM 应用 | 深度学习 |
| 钩子类型 | 8 个执行事件 | forward/backward |
| 注册方式 | config 注入 | register_*_hook |
| 作用 | 观察执行流程 | 观察梯度流 |
| 可修改性 | 只读 | 可修改梯度 |
| 移除 | 自动（随 config） | 显式 remove |

### 15.2 与 Django Signal 对比

Django 的 signal 系统用于模型事件的广播：

```python
# Django 的 signal
from django.db.models.signals import post_save
from django.dispatch import receiver

@receiver(post_save, sender=User)
def user_created_handler(sender, instance, created, **kwargs):
    if created:
        print(f"新用户创建: {instance.username}")
```

| 维度 | LangChain 回调 | Django Signal |
|------|---------------|---------------|
| 领域 | LLM 应用 | Web 框架 |
| 注册方式 | config 注入 | @receiver 装饰器 |
| 作用域 | 单次调用 | 全局 |
| 解耦程度 | 中（需传 config） | 高（完全解耦） |
| 事件类型 | 执行事件 | 模型 CRUD 事件 |
| 异步支持 | ✅ | ❌（Django 4.0+ 部分） |

### 15.3 与 Flask Hook 对比

```python
# Flask 的 hook
from flask import Flask

app = Flask(__name__)

@app.before_request
def before_request_handler():
    print("请求开始")

@app.after_request
def after_request_handler(response):
    print(f"请求结束: {response.status_code}")
    return response
```

| 维度 | LangChain 回调 | Flask Hook |
|------|---------------|------------|
| 领域 | LLM 应用 | Web 框架 |
| 钩子类型 | 执行事件 | 请求生命周期 |
| 注册方式 | config 注入 | 装饰器 |
| 作用 | 观察执行 | 修改请求/响应 |
| 可修改性 | 只读 | 可修改 |

### 15.4 与 TensorFlow Callback 对比

```python
# TensorFlow 的 callback
import tensorflow as tf

class CustomCallback(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        print(f"Epoch {epoch} 开始")

    def on_epoch_end(self, epoch, logs=None):
        print(f"Epoch {epoch} 结束, loss: {logs['loss']}")

model.fit(x, y, callbacks=[CustomCallback()])
```

| 维度 | LangChain 回调 | TF Callback |
|------|---------------|-------------|
| 领域 | LLM 应用 | 深度学习训练 |
| 钩子类型 | 执行事件 | 训练生命周期 |
| 注册方式 | config 注入 | callbacks 列表 |
| 作用 | 观察执行 | 观察/控制训练 |
| 可修改性 | 只读 | 可修改训练状态 |

---

## 十六、更多面试题与练习

### 16.1 进阶面试题

**Q5: 如何实现一个"只记录第 N 次调用"的 handler？**

A: 用计数器实现：

```python
class NthCallHandler(BaseCallbackHandler):
    def __init__(self, n: int):
        self.n = n
        self.count = 0

    def on_llm_end(self, response, run_id, **kwargs):
        self.count += 1
        if self.count == self.n:
            print(f"第 {self.n} 次调用: {response}")
```

**Q6: 回调系统如何支持"取消执行"？**

A: 教学版不支持。取消需要 handler 能中断主流程，这超出了"只读观察者"的设计。官方 LangChain 通过 `RunnableConfig` 的 `max_concurrency` 和信号机制实现。如果要实现，需要让 handler 能抛出特定异常（如 `CancelExecutionError`），组件捕获后提前返回。

**Q7: 为什么 `run_id` 用 UUID 而非自增整数？**

A: 三个原因：

1. **全局唯一**：UUID 保证跨进程、跨机器唯一
2. **无需协调**：多线程并发执行时，自增整数需要锁，UUID 不需要
3. **可序列化**：UUID 可以安全地序列化为字符串，用于分布式追踪

**Q8: 回调系统能否实现 AOP（面向切面编程）？**

A: 回调系统是 AOP 的简化版。完整 AOP 支持"前置、后置、环绕"通知，且能修改执行流程。回调系统只有"前置、后置"通知，且不能修改执行流程。如果需要环绕通知（如缓存命中时跳过执行），应该用装饰器或中间件。

### 16.2 进阶练习

**练习 6**：实现一个 `RateLimitHandler`，限制每秒最多 N 次 LLM 调用。

**练习 7**：实现一个 `ChainDepthHandler`，追踪嵌套调用的最大深度。

**练习 8**：实现一个 `DuplicateDetectionHandler`，检测并记录重复的 LLM 调用（相同 prompt）。

**练习 9**：实现一个 `TimeoutHandler`，如果 LLM 调用超过指定时间则记录警告。

**练习 10**：思考题——如果要让回调系统能"修改"执行结果（如缓存命中时返回缓存），需要怎样改造设计？这种改造会带来什么问题？

---

## 十七、回调系统速查表

### 17.1 钩子速查

| 钩子 | 触发时机 | 必须参数 | 可选参数 |
|------|----------|----------|----------|
| `on_chain_start` | Chain 执行前 | `serialized`, `inputs`, `run_id` | `**kwargs` |
| `on_chain_end` | Chain 执行后 | `outputs`, `run_id` | `**kwargs` |
| `on_llm_start` | LLM 调用前 | `serialized`, `prompts`, `run_id` | `**kwargs` |
| `on_llm_end` | LLM 调用后 | `response`, `run_id` | `**kwargs` |
| `on_tool_start` | Tool 执行前 | `serialized`, `input_str`, `run_id` | `**kwargs` |
| `on_tool_end` | Tool 执行后 | `output`, `run_id` | `**kwargs` |
| `on_text` | 任意文本事件 | `text`, `run_id` | `**kwargs` |
| `on_error` | 执行出错时 | `error`, `run_id` | `**kwargs` |

### 17.2 使用模式速查

```python
# 1. 单个 handler
llm.invoke("你好", config={"callbacks": MyHandler()})

# 2. 多个 handler
llm.invoke("你好", config={"callbacks": [handler1, handler2]})

# 3. CallbackManager
llm.invoke("你好", config={"callbacks": CallbackManager([handler1, handler2])})

# 4. 条件回调
config = {"callbacks": CallbackManager([handler])} if DEBUG else None
llm.invoke("你好", config=config)

# 5. 环境变量控制
import os
handlers = []
if os.environ.get("DEBUG"):
    handlers.append(LoggingCallbackHandler())
if os.environ.get("MONITOR"):
    handlers.append(StatsHandler())
config = {"callbacks": CallbackManager(handlers)} if handlers else None
```

---

## 十八、扩展阅读

- [观察者模式 - Refactoring.Guru](https://refactoring.guru/design-patterns/observer)
- [中介者模式 - Refactoring.Guru](https://refactoring.guru/design-patterns/mediator)
- [LangChain 回调系统官方文档](https://python.langchain.com/docs/modules/callbacks/)
- [LangSmith 可观测性平台](https://docs.smith.langchain.com/)
- [Python 上下文管理器与回调的对比](https://docs.python.org/3/reference/datamodel.html#with-statement-context-managers)
