# 第六章 · 工具与代理

> 让 LLM 学会"使用工具"——ReAct 推理-行动循环与 AgentExecutor 的完整实现。

---

## 一、设计动机

### 1.1 问题：LLM 只会"说"不会"做"

大语言模型（LLM）本质是一个**文本到文本的函数**：输入文本，输出文本。它能推理、能写文章、能写代码，但有几个根本性限制：

- **无法执行计算**：能"说"出 `2 + 3 = 5`，但大数运算可能出错
- **无法访问实时数据**：不知道今天天气、最新股价
- **无法操作外部系统**：不能发邮件、不能查数据库、不能调 API
- **无法验证自己的答案**：不知道自己说的对不对

来看几个典型场景：

```python
# 场景1：数学计算
llm.invoke("12345 * 67890 等于多少？")
# → "让我算一下... 12345 * 67890 = 838102050"
# 实际: 838102050（这次对了），但大数常出错

# 场景2：实时信息
llm.invoke("今天北京天气怎么样？")
# → "我无法访问实时数据"  ← 缺乏外部信息

# 场景3：外部操作
llm.invoke("帮我给张三发一封邮件，主题是项目进度")
# → "我无法发送邮件"  ← 无法执行操作

# 场景4：知识验证
llm.invoke("LangChain 0.3 的 AgentExecutor 还存在吗？")
# → 可能瞎编一个答案  ← 无法查证
```

**核心矛盾**：LLM 有**推理能力**但无**执行能力**。它能告诉你"应该查一下天气"，但自己查不了。

### 1.2 解决方案：ReAct (Reasoning + Acting)

ReAct（Reasoning + Acting）是 2022 年 Yao 等人提出的范式，让 LLM 交替进行**推理**和**行动**：

```mermaid
flowchart LR
    Q[问题] --> T1[Thought: 我需要搜索]
    T1 --> A1[Action: search[天气]]
    A1 --> O1[Observation: 晴天 25°C]
    O1 --> T2[Thought: 得到答案了]
    T2 --> FA[Final Answer: 今天晴天 25°C]

    style T1 fill:#e1f5fe
    style T2 fill:#e1f5fe
    style A1 fill:#fff3e0
    style O1 fill:#c8e6c9
    style FA fill:#c8e6c9
```

**关键洞察**：LLM 通过文本"决定"调用哪个工具，框架解析文本并执行工具，将结果反馈给 LLM 继续推理。

#### ReAct 的三段式循环

```
Thought: 我需要先搜索苹果的价格        ← 推理（LLM 生成）
Action: search[苹果价格]              ← 行动（LLM 生成，框架执行）
Observation: 5元/个                   ← 观察（工具返回，反馈给 LLM）

Thought: 3个苹果就是 5 * 3 = 15 元    ← 推理（LLM 生成）
Action: calculator[5 * 3]             ← 行动（LLM 生成，框架执行）
Observation: 15                       ← 观察（工具返回，反馈给 LLM）

Thought: 现在我知道答案了             ← 推理（LLM 生成）
Final Answer: 3个苹果共15元           ← 最终答案（LLM 生成，框架返回）
```

### 1.3 为什么不直接用 Function Calling？

Function Calling（函数调用）是 OpenAI 等模型的原生能力，让 LLM 直接输出结构化 JSON 调用函数。那为什么还要学 ReAct？

| 维度 | ReAct | Function Calling |
|------|-------|------------------|
| 通用性 | 任何 LLM 都能用（只需文本能力） | 需模型支持 |
| 可解释性 | Thought 可见，过程透明 | 黑盒 |
| 灵活性 | 自由格式推理 | 结构化 schema |
| 可靠性 | 依赖正则解析 | 原生结构化，更可靠 |
| 历史地位 | 2022 年提出，经典 | 2023 年后普及 |

**学习 ReAct 的价值**：

1. **理解 Agent 本质**：ReAct 把"推理-行动"循环暴露得最清晰
2. **兼容任何 LLM**：开源模型、本地模型都支持
3. **可解释性**：Thought 链可审计、可调试
4. **Function Calling 的前身**：理解 ReAct 才能理解 Function Calling 的设计

### 1.4 ReAct 的本质：文本即程序

ReAct 的精妙之处在于：**用自然语言文本作为"程序"**，LLM 是"程序员"，框架是"解释器"。

- LLM 输出 `Action: calculator[2+3]` —— 这是"代码"
- 框架用正则解析出 `tool=calculator, input=2+3` —— 这是"解析"
- 框架执行 `calculator("2+3")` 得到 `"5"` —— 这是"执行"
- 框架把 `Observation: 5` 反馈给 LLM —— 这是"状态更新"

这相当于用 LLM 的语言能力来"写程序"，用框架来"跑程序"。这种**文本即程序**的思想是 Agent 的核心。

---

## 二、架构设计

### 2.1 Agent / Executor 分离

```mermaid
graph TB
    subgraph "决策层"
        RA[ReActAgent]
        RA --> BP[build_prompt<br/>构建提示词]
        RA --> PO[parse_output<br/>解析 LLM 输出]
        RA --> GT[get_tool<br/>获取工具]
    end

    subgraph "执行层"
        AE[AgentExecutor]
        AE --> LOOP[ReAct 循环]
        LOOP --> |调用| RA
        LOOP --> |执行| T[Tools]
        AE --> IS[intermediate_steps<br/>中间步骤]
    end

    subgraph "工具层"
        T[BaseTool]
        T --> CALC[Calculator]
        T --> SEARCH[FakeSearch]
        T --> TOOL[Tool<br/>从函数构建]
    end

    AE --> |最终答案| R[结果]

    style RA fill:#e1f5fe
    style AE fill:#fff3e0
    style T fill:#c8e6c9
```

**为什么分离？**

- **Agent**（决策者）：知道如何决定下一步（构建提示词、解析输出）
- **Executor**（执行者）：知道如何驱动循环（迭代、异常处理、限制次数）

这种分离的好处：

1. **同一 Agent 可以用不同 Executor 执行**（同步/异步/分布式）
2. **同一 Executor 可以驱动不同 Agent**（ReAct/Structured/Plan-and-Execute）
3. **职责单一**：Agent 不关心循环控制，Executor 不关心决策逻辑

### 2.2 ReAct 提示词模板

```
请回答以下问题。你可以使用以下工具:

{tools_description}

使用格式:
Thought: 你的推理
Action: 工具名[工具输入]
Observation: 工具返回的结果
... (Thought/Action/Observation 可重复多次)
Thought: 我现在知道答案了
Final Answer: 最终答案

开始!

问题: {question}
{scratchpad}
```

**三个关键占位符**：

- `{tools_description}`：列出可用工具及描述，让 LLM 知道有什么工具
- `{question}`：用户问题
- `{scratchpad}`：之前的 Thought/Action/Observation 历史，让 LLM 知道已经做了什么

**提示词设计原则**：

1. **明确格式**：给出 Thought/Action/Observation 的格式示例
2. **说明可重复**：明确 "可重复多次"
3. **明确终止**：给出 "Final Answer" 的格式
4. **少样本示例**：复杂场景可加几个完整示例

### 2.3 类层次图

```mermaid
classDiagram
    class Runnable~str,str~ {
        +invoke(input) str
        +ainvoke(input) str
    }

    class BaseTool {
        +name str
        +description str
        +_run(input) str
        +invoke(input) str
    }

    class Tool {
        -_func Callable
    }

    class Calculator {
        +_run(expr) str
    }

    class FakeSearch {
        -_results dict
        +_run(query) str
    }

    class ReActAgent {
        +llm BaseLLM
        +tools list~BaseTool~
        +build_prompt() str
        +parse_output() AgentAction
        +get_tool() BaseTool
    }

    class AgentExecutor {
        +agent ReActAgent
        +max_iterations int
        +invoke(question) str
        +intermediate_steps list
    }

    class AgentAction {
        +tool_name str
        +tool_input str
        +final_answer str
        +thought str
    }

    Runnable <|-- BaseTool
    BaseTool <|-- Tool
    BaseTool <|-- Calculator
    BaseTool <|-- FakeSearch
    Runnable <|-- AgentExecutor
    ReActAgent --> BaseTool : uses
    ReActAgent --> AgentAction : produces
    AgentExecutor --> ReActAgent : drives
```

### 2.4 数据流图

```mermaid
sequenceDiagram
    participant U as 用户
    participant AE as AgentExecutor
    participant RA as ReActAgent
    participant L as LLM
    participant T as Tool

    U->>AE: invoke("3个苹果多少钱？")
    loop ReAct 循环 (最多 max_iterations 次)
        AE->>RA: build_prompt(question, scratchpad)
        RA-->>AE: prompt
        AE->>L: invoke(prompt)
        L-->>AE: "Thought: ...\nAction: search[苹果价格]"
        AE->>RA: parse_output(llm_output)
        RA-->>AE: AgentAction(tool_name="search", ...)
        alt 是最终答案
            AE-->>U: final_answer
        else 是工具调用
            AE->>RA: get_tool("search")
            RA-->>AE: tool
            AE->>T: invoke("苹果价格")
            T-->>AE: "5元"
            AE->>AE: scratchpad += "Observation: 5元"
        end
    end
    AE-->>U: 超过最大迭代次数时的状态
```

---

## 三、关键源码解析

### 3.1 BaseTool —— 工具抽象

```python
class BaseTool(Runnable[str, str]):
    """工具抽象基类。

    子类需实现 _run 方法，并提供 name 和 description 属性。
    """

    @property
    def name(self) -> str:
        """工具名称，LLM 通过它引用此工具。"""
        return type(self).__name__

    @property
    def description(self) -> str:
        """工具描述，LLM 通过它理解工具用途。"""
        return ""

    def _run(self, input: str) -> str:
        """实际执行工具逻辑，子类必须实现。"""
        raise NotImplementedError

    def invoke(self, input: str, config=None) -> str:
        """执行工具。"""
        return self._run(input)
```

**设计要点**：

1. **统一接口 `str → str`**：所有工具输入输出都是字符串。这让 LLM 可以通过文本引用任何工具，无需结构化 schema。
2. **`name` + `description`**：LLM 通过这两个属性理解工具用途。`name` 是引用名（如 `calculator`），`description` 是功能说明。
3. **模板方法模式**：`invoke` 调用 `_run`，子类只实现 `_run`。这为未来加回调、重试、日志留了扩展点。
4. **继承 Runnable**：Tool 本身是 Runnable，可以和其他 Runnable 组合。

#### Tool：从函数便捷构建

```python
class Tool(BaseTool):
    """从函数便捷构建工具。"""

    def __init__(self, name, description, func):
        self._name = name
        self._description = description
        self._func = func

    def _run(self, input: str) -> str:
        return self._func(input)
```

**用法**：

```python
def search_func(query: str) -> str:
    return f"搜索结果: {query}"

search_tool = Tool(name="search", description="搜索引擎", func=search_func)
result = search_tool.invoke("天气")
```

`Tool` 适配了**函数到工具**的转换，让任何 `str → str` 函数都能成为工具。

#### Calculator：安全评估数学表达式

```python
class Calculator(BaseTool):
    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "数学计算器。输入数学表达式，返回计算结果。如: 2 + 3 * 4"

    def _run(self, input: str) -> str:
        """安全评估数学表达式。"""
        expr = input.strip()

        # 1. 只允许数字和基本运算符
        if not re.match(r"^[\d\s+\-*/().,%^]+$", expr):
            return f"错误: 表达式包含非法字符: {expr}"

        try:
            # 2. 替换 ^ 为 **，% 为 /100*
            expr_py = expr.replace("^", "**").replace("%", "/100*")
            # 3. 安全 eval（禁用 builtins）
            result = eval(expr_py, {"__builtins__": {}}, {})
            if isinstance(result, float) and result.is_integer():
                return str(int(result))
            return str(result)
        except Exception as e:
            return f"错误: {e}"
```

**安全措施**：

1. **正则白名单**：只允许数字、空格、基本运算符，阻止注入
2. **禁用 builtins**：`eval(expr, {"__builtins__": {}}, {})` 阻止 `__import__` 等
3. **异常捕获**：语法错误、除零等返回错误信息而非崩溃

**注意**：`eval` 即使禁用 builtins 也不是绝对安全（有绕过技巧）。生产环境应改用 `ast.literal_eval` 或专门的数学解析库。

#### FakeSearch：模拟搜索引擎

```python
class FakeSearch(BaseTool):
    """模拟搜索引擎工具。"""

    def __init__(self, results: dict[str, str] | None = None):
        self._results = results or {}

    @property
    def name(self) -> str:
        return "search"

    @property
    def description(self) -> str:
        return "搜索引擎。输入搜索关键词，返回搜索结果。"

    def _run(self, input: str) -> str:
        query = input.strip()
        if query in self._results:
            return self._results[query]
        return f"搜索结果: {query}"
```

**设计**：预设结果字典，命中则返回预设，未命中则回显。这让测试可复现，无需真实搜索 API。

### 3.2 ReActAgent —— 决策者

```python
REACT_PROMPT_TEMPLATE = """请回答以下问题。你可以使用以下工具:

{tools_description}

使用格式:
Thought: 你的推理
Action: 工具名[工具输入]
Observation: 工具返回的结果
... (Thought/Action/Observation 可重复多次)
Thought: 我现在知道答案了
Final Answer: 最终答案

开始!

问题: {question}
{scratchpad}"""


@dataclass
class AgentAction:
    """Agent 的下一步行动。"""
    tool_name: str | None = None      # None 表示给出最终答案
    tool_input: str = ""
    final_answer: str | None = None   # None 表示需要继续执行工具
    thought: str = ""


class ReActAgent:
    def __init__(self, llm: BaseLLM, tools: list[BaseTool]):
        self.llm = llm
        self.tools = tools
        self._tool_map = {tool.name: tool for tool in tools}

    @property
    def tools_description(self) -> str:
        """生成工具描述文本。"""
        lines = []
        for tool in self.tools:
            lines.append(f"- {tool.name}: {tool.description}")
        return "\n".join(lines)

    def build_prompt(self, question: str, scratchpad: str = "") -> str:
        """构建 ReAct 提示词。"""
        return REACT_PROMPT_TEMPLATE.format(
            tools_description=self.tools_description,
            question=question,
            scratchpad=scratchpad,
        )

    def parse_output(self, text: str) -> AgentAction:
        """解析 LLM 输出，确定下一步行动。"""
        # 1. 优先查找 Final Answer
        final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if final_match:
            thought_match = re.search(r"Thought:\s*(.+?)(?:\nAction:|$)", text, re.DOTALL)
            return AgentAction(
                final_answer=final_match.group(1).strip(),
                thought=thought_match.group(1).strip() if thought_match else "",
            )

        # 2. 查找 Action: tool[input]
        action_match = re.search(r"Action:\s*(\w+)\s*\[(.+?)\]", text, re.DOTALL)
        if action_match:
            tool_name = action_match.group(1).strip()
            tool_input = action_match.group(2).strip()
            thought_match = re.search(r"Thought:\s*(.+?)(?:\nAction:|$)", text, re.DOTALL)
            return AgentAction(
                tool_name=tool_name,
                tool_input=tool_input,
                thought=thought_match.group(1).strip() if thought_match else "",
            )

        # 3. 都找不到 → 直接返回原文
        return AgentAction(
            final_answer=text.strip(),
            thought="无法解析 LLM 输出，直接返回",
        )

    def get_tool(self, name: str) -> BaseTool | None:
        """按名称获取工具。"""
        return self._tool_map.get(name)
```

#### parse_output 的正则解析详解

这是 ReAct 的核心解析逻辑，把 LLM 的自由文本输出转为结构化的 `AgentAction`：

**正则一：`Final Answer:\s*(.+)`**

- 匹配 `Final Answer:` 后的任意文本
- `\s*` 跳过空白
- `(.+)` 捕获答案内容
- `re.DOTALL` 让 `.` 匹配换行（答案可能多行）

**正则二：`Action:\s*(\w+)\s*\[(.+?)\]`**

- `(\w+)` 捕获工具名（字母数字下划线）
- `\[(.+?)\]` 捕获方括号内的输入（非贪婪，避免跨多个 Action）

**正则三：`Thought:\s*(.+?)(?:\nAction:|$)`**

- 捕获 Thought 内容，到 `Action:` 或行尾停止
- 非贪婪 `.+?` 避免跨多步

**解析优先级**：

1. 优先找 `Final Answer` —— 如果有最终答案，直接返回
2. 其次找 `Action` —— 如果是工具调用，返回工具名和输入
3. 都找不到 —— 把原文作为答案返回（容错）

**为什么优先 Final Answer？**

LLM 可能在同一段输出中既有 Action 又有 Final Answer（如 "Thought: 我算出来了，Action: calculator[2+3], Final Answer: 6"）。优先 Final Answer 避免多余的工具调用。

### 3.3 AgentExecutor —— 执行者

```python
class AgentExecutor(Runnable[str, str]):
    """代理执行器，驱动 ReAct 循环。"""

    def __init__(self, agent: ReActAgent, max_iterations: int = 5):
        self.agent = agent
        self.max_iterations = max_iterations
        self._intermediate_steps: list[tuple[str, str, str]] = []

    def invoke(self, input: str, config=None) -> str:
        """驱动 ReAct 循环。"""
        scratchpad = ""
        self._intermediate_steps = []

        for _iteration in range(self.max_iterations):
            # 1. 构建提示词
            prompt = self.agent.build_prompt(input, scratchpad)
            # 2. 调用 LLM
            llm_output = self.agent.llm.invoke(prompt, config)
            # 3. 解析输出
            action = self.agent.parse_output(llm_output)

            # 4. 如果是最终答案，返回
            if action.final_answer is not None:
                return action.final_answer

            # 5. 如果是工具调用，执行工具
            if action.tool_name is not None:
                tool = self.agent.get_tool(action.tool_name)
                if tool is None:
                    observation = f"错误: 未知工具 '{action.tool_name}'"
                else:
                    try:
                        observation = tool.invoke(action.tool_input, config)
                    except Exception as e:
                        observation = f"错误: {e}"

                # 6. 拼接 Observation 到 scratchpad
                scratchpad += f"Thought: {action.thought}\n"
                scratchpad += f"Action: {action.tool_name}[{action.tool_input}]\n"
                scratchpad += f"Observation: {observation}\n"

                self._intermediate_steps.append(
                    (action.thought, action.tool_name, observation)
                )
            else:
                return "错误: 无法解析 Agent 输出"

        return f"超过最大迭代次数 ({self.max_iterations})，最后状态:\n{scratchpad}"
```

**核心循环（6 步）**：

1. **构建提示词**：`build_prompt(question, scratchpad)` 把历史拼进提示词
2. **调用 LLM**：让 LLM 决定下一步
3. **解析输出**：`parse_output` 把文本转为 `AgentAction`
4. **判断终止**：如果是 `Final Answer`，返回
5. **执行工具**：如果是 `Action`，执行工具得到 `Observation`
6. **更新历史**：把 `Thought/Action/Observation` 拼到 scratchpad，继续循环

**容错设计**：

- **未知工具**：返回错误信息而非崩溃
- **工具异常**：`try/except` 捕获，错误信息作为 Observation 反馈给 LLM
- **无法解析**：直接返回原文
- **超过迭代**：返回当前 scratchpad，便于调试

**`intermediate_steps`**：记录每一步的 `(thought, tool_name, observation)`，便于审计和调试。

---

## 四、实际应用场景

### 场景一：纯计算 Agent

最简单的 Agent——只用计算器工具。

```python
from mini_langchain.llms import FakeLLM
from mini_langchain.tools import Calculator
from mini_langchain.agents import ReActAgent, AgentExecutor

# FakeLLM 按顺序返回预设回复
responses = [
    "Thought: 我需要计算\nAction: calculator[2 + 3]",
    "Thought: 答案是5\nFinal Answer: 5",
]

agent = ReActAgent(llm=FakeLLM(responses=responses), tools=[Calculator()])
executor = AgentExecutor(agent)
result = executor.invoke("2 + 3 = ?")
# → "5"

# 查看中间步骤
print(executor.intermediate_steps)
# [("我需要计算", "calculator", "5")]
```

**执行流程**：

```
迭代1:
  prompt = "...问题: 2 + 3 = ?\n"
  llm_output = "Thought: 我需要计算\nAction: calculator[2 + 3]"
  action = AgentAction(tool_name="calculator", tool_input="2 + 3")
  observation = Calculator().invoke("2 + 3") = "5"
  scratchpad = "Thought: 我需要计算\nAction: calculator[2 + 3]\nObservation: 5\n"

迭代2:
  prompt = "...问题: 2 + 3 = ?\nThought: 我需要计算\nAction: calculator[2 + 3]\nObservation: 5\n"
  llm_output = "Thought: 答案是5\nFinal Answer: 5"
  action = AgentAction(final_answer="5")
  return "5"
```

### 场景二：搜索 + 计算多工具协作

```python
from mini_langchain.tools import Calculator, FakeSearch

responses = [
    "Thought: 先搜索苹果价格\nAction: search[苹果价格]",
    "Thought: 再计算总价\nAction: calculator[5 * 3]",
    "Thought: 总价15元\nFinal Answer: 15元",
]

agent = ReActAgent(
    llm=FakeLLM(responses=responses),
    tools=[
        Calculator(),
        FakeSearch(results={"苹果价格": "5元"}),
    ],
)
executor = AgentExecutor(agent, max_iterations=5)
result = executor.invoke("3个苹果多少钱？")
# → "15元"

print(executor.intermediate_steps)
# [
#   ("先搜索苹果价格", "search", "5元"),
#   ("再计算总价", "calculator", "15"),
# ]
```

**多工具协作的关键**：LLM 在 Thought 中推理"先做什么再做什么"，框架按顺序执行。

### 场景三：从函数构建自定义工具

```python
from mini_langchain.tools import Tool

# 自定义工具：数据库查询
def query_db(sql: str) -> str:
    # 模拟数据库查询
    if "count" in sql.lower():
        return "42"
    return "查询结果: ..."

db_tool = Tool(
    name="database",
    description="查询公司数据库。输入SQL语句，返回查询结果。",
    func=query_db,
)

# 自定义工具：发邮件
def send_email(params: str) -> str:
    # params 格式: "to|subject|body"
    to, subject, body = params.split("|")
    return f"已发送邮件给 {to}"

email_tool = Tool(
    name="email",
    description="发送邮件。输入格式: 收件人|主题|正文",
    func=send_email,
)

agent = ReActAgent(
    llm=llm,
    tools=[db_tool, email_tool, Calculator()],
)
```

**`Tool` 类的价值**：任何 `str → str` 函数都能成为工具，无需继承 `BaseTool`。这极大降低了工具开发门槛。

### 场景四：直接回答（无需工具）

```python
responses = [
    "Thought: 这个问题我知道答案\nFinal Answer: 巴黎是法国首都",
]

agent = ReActAgent(llm=FakeLLM(responses=responses), tools=[Calculator()])
executor = AgentExecutor(agent)
result = executor.invoke("法国首都是哪里？")
# → "巴黎是法国首都"

# 没有工具调用，intermediate_steps 为空
print(executor.intermediate_steps)  # []
```

LLM 判断无需工具时直接给出 Final Answer，循环只执行一次。

### 场景五：超过最大迭代次数

```python
responses = [
    "Thought: 我需要搜索\nAction: search[xxx]",
    "Thought: 还需要再搜索\nAction: search[yyy]",
    "Thought: 继续搜索\nAction: search[zzz]",
    "Thought: 再搜一次\nAction: search[www]",
    "Thought: 不死心\nAction: search[vvv]",
    # 永远不给出 Final Answer
]

agent = ReActAgent(
    llm=FakeLLM(responses=responses),
    tools=[FakeSearch()],
)
executor = AgentExecutor(agent, max_iterations=3)
result = executor.invoke("无法回答的问题")
# → "超过最大迭代次数 (3)，最后状态:\nThought: ...\nAction: ...\nObservation: ..."
```

**`max_iterations` 的作用**：防止 LLM 陷入无限循环（如反复调用工具却不下结论）。默认 5 次，复杂任务可调高。

### 场景六：错误处理

```python
# 场景6a：LLM 调用不存在的工具
responses = [
    "Thought: 我用翻译工具\nAction: translator[hello]",  # translator 不存在
    "Thought: 那我直接回答\nFinal Answer: 你好",
]

agent = ReActAgent(llm=FakeLLM(responses=responses), tools=[Calculator()])
executor = AgentExecutor(agent)
result = executor.invoke("translate hello to Chinese")
# → "你好"（LLM 收到错误后改用直接回答）
```

```python
# 场景6b：工具执行抛异常
class BuggyTool(BaseTool):
    @property
    def name(self): return "buggy"

    @property
    def description(self): return "会出错的工具"

    def _run(self, input: str) -> str:
        raise RuntimeError("工具内部错误")

responses = [
    "Thought: 调用 buggy\nAction: buggy[test]",
    "Thought: 工具出错了，我直接回答\nFinal Answer: 不知道",
]

agent = ReActAgent(llm=FakeLLM(responses=responses), tools=[BuggyTool()])
executor = AgentExecutor(agent)
result = executor.invoke("测试")
# → "不知道"（LLM 收到错误信息后改用直接回答）
```

**错误反馈机制**：工具错误作为 `Observation: 错误: xxx` 反馈给 LLM，让 LLM 自主决定下一步（换工具、重试、或直接回答）。这是 ReAct 的自我修复能力。

### 场景七：异步执行

```python
import asyncio

async def async_agent_query(executor: AgentExecutor, questions: list[str]):
    """并发处理多个问题。"""
    tasks = [executor.ainvoke(q) for q in questions]
    return await asyncio.gather(*tasks)

# 使用
questions = ["1+1=?", "2*3=?", "10-5=?"]
results = asyncio.run(async_agent_query(executor, questions))
```

`AgentExecutor.ainvoke` 用 `asyncio.to_thread` 包装同步循环，避免阻塞事件循环。

### 场景八：查看中间步骤用于调试

```python
executor = AgentExecutor(agent, max_iterations=10)
result = executor.invoke("复杂问题")

# 查看每一步的推理和工具调用
for i, (thought, tool, obs) in enumerate(executor.intermediate_steps, 1):
    print(f"--- 步骤 {i} ---")
    print(f"Thought: {thought}")
    print(f"Action: {tool}")
    print(f"Observation: {obs}")
    print()

print(f"Final Answer: {result}")
```

**调试价值**：`intermediate_steps` 完整记录推理链，便于：

- **审计**：检查 LLM 的决策是否合理
- **调试**：定位哪一步出错
- **优化**：分析工具调用模式，改进提示词
- **可解释性**：向用户展示推理过程

---

## 五、优势与局限

### 5.1 对比官方实现

/// comparison | 对比官方实现
| 维度 | 本教学版 | 官方 LangChain |
|------|----------|----------------|
| Agent 类型 | ReAct | ReAct, Structured, OpenAI Functions, Plan-and-Execute, Self-Ask... |
| 输出解析 | 正则 | Pydantic schema, JSON, XML, Regex, Custom |
| 工具参数 | str | Pydantic model (结构化) |
| 异常处理 | 基础 try/except | 完整重试、fallback、人工审批、错误修正 |
| 回调集成 | 无 | 完整回调链（start/end/error/token） |
| 异步 | 基础 (to_thread) | 完整异步（原生 asyncio） |
| 中间步骤 | 列表 | 完整事件流 + 流式 |
| 最大迭代 | 固定上限 | 动态 + early stopping + 超时 |
| 记忆集成 | 无 | 完整 Memory 集成 |
| 工具数量限制 | 无 | 自动截断 + 工具检索 |
| 多 Agent | 不支持 | LangGraph 多 Agent 协作 |
///

### 5.2 教学版的设计取舍

**保留的（讲清本质）**：

- ✅ **ReAct 三段式循环**：Thought + Action + Observation
- ✅ **Agent/Executor 分离**：对齐官方核心架构
- ✅ **工具统一接口**：`str → str` 简化设计
- ✅ **正则解析**：暴露解析逻辑，可调试
- ✅ **错误反馈**：工具错误作为 Observation 反馈
- ✅ **中间步骤记录**：可审计推理链

**裁剪的（生产特性）**：

- ❌ **无结构化工具参数**：官方用 Pydantic schema 定义工具入参，类型安全
- ❌ **无错误恢复策略**：官方有完整重试、fallback、人工审批
- ❌ **无回调集成**：无法监控 token 消耗、延迟
- ❌ **无流式输出**：无法实时显示 Thought
- ❌ **无多 Agent 协作**：官方用 LangGraph 支持多 Agent

### 5.3 教学价值

尽管功能简化，教学版清晰展示了 Agent 的**核心抽象**：

1. **Agent = 决策者**：构建提示词 + 解析输出
2. **Executor = 执行者**：驱动循环 + 异常处理
3. **Tool = 接口**：`str → str` 的统一抽象
4. **ReAct = 文本即程序**：LLM 用文本"编程"，框架"执行"
5. **错误反馈 = 自我修复**：工具错误让 LLM 自主调整

这些抽象在官方版中完全一致，理解了教学版就理解了 Agent 的骨架。

---

## 六、延伸思考

### 6.1 ReAct vs Function Calling

| 维度 | ReAct (文本推理) | Function Calling (结构化) |
|------|------------------|--------------------------|
| 原理 | LLM 输出文本，正则解析 | LLM 直接输出 JSON |
| 可靠性 | 依赖正则解析，可能失败 | 原生结构化，更可靠 |
| 可解释性 | Thought 可见，过程透明 | 黑盒，只输出调用 |
| 通用性 | 任何 LLM 都能用 | 需模型支持 |
| 工具参数 | 字符串，需自行解析 | JSON schema，类型安全 |
| 多工具 | 文本描述，LLM 自选 | parallel_calls 原生支持 |
| 适合场景 | 教学、轻量、开源模型 | 生产、闭源模型 |

**演进关系**：ReAct (2022) → Function Calling (2023) → LangGraph (2024)。Function Calling 是 ReAct 的"结构化升级"，LangGraph 是"图结构泛化"。

### 6.2 从 ReAct 到 LangGraph

官方 LangChain 已将 Agent 迁移到 **LangGraph**（基于图的状态机）：

```python
# LangGraph 风格（未来方向）
from langgraph.graph import StateGraph, END

graph = StateGraph(AgentState)
graph.add_node("agent", call_model)        # LLM 决策节点
graph.add_node("tools", call_tools)        # 工具执行节点
graph.add_edge("agent", "tools")           # agent → tools
graph.add_conditional_edges("tools", should_continue)  # tools → agent or END

app = graph.compile()
result = app.invoke({"question": "..."})
```

**LangGraph 的优势**：

- **图结构**：任意复杂的流程（循环、分支、并行）
- **多 Agent**：多个 Agent 节点协作
- **人工干预**：节点可暂停等待人工输入
- **状态管理**：显式状态对象，可持久化
- **可视化**：图结构可渲染

**ReAct 在 LangGraph 中的位置**：

```mermaid
graph LR
    A[agent] -->|有工具调用| T[tools]
    T -->|继续| A
    A -->|无工具调用| END[END]

    style A fill:#e1f5fe
    style T fill:#fff3e0
    style END fill:#c8e6c9
```

本教学版的 `AgentExecutor` 是这个图结构的**线性特例**：`agent → tools → agent → ... → END`。

### 6.3.1 LangGraph vs AgentExecutor 对比

| 维度 | AgentExecutor (教学版) | LangGraph (官方未来) |
|------|----------------------|---------------------|
| 结构 | 线性循环 | 任意有向图 |
| 状态 | 隐式 (scratchpad 字符串) | 显式 (State 对象) |
| 分支 | 无 (只能继续或终止) | 条件边，多路分支 |
| 并行 | 不支持 | 节点可并行 |
| 持久化 | 无 | State 可持久化、恢复 |
| 人工干预 | 不支持 | 节点可暂停等待人工输入 |
| 多 Agent | 不支持 | 多节点协作 |
| 可视化 | 无 | 图结构可渲染 |

**演进逻辑**：AgentExecutor 把 Agent 限制为"单循环"结构，但实际任务可能需要更复杂的流程（如先调研再规划再执行再审核）。LangGraph 用图结构解放了这个限制。

### 6.3 Agent 的可靠性挑战

ReAct Agent 在生产中面临几个可靠性挑战：

#### 挑战一：解析失败

LLM 输出可能不符合格式：

```
# 期望: Action: calculator[2+3]
# 实际: 我要用计算器算 2+3  ← 无法解析
```

**解决**：

- 用 Function Calling 替代正则解析
- 用更强大的解析器（Pydantic + retry）
- 提示词中加更多示例

#### 挑战二：工具选择错误

LLM 可能选错工具：

```
# 问题: 今天天气
# 错误: Action: calculator[今天天气]  ← 应该用 search
```

**解决**：

- 工具描述写得更清晰
- 用 Few-shot 示例展示正确选择
- 限制工具数量（太多会混淆）

#### 挑战三：无限循环

LLM 可能反复调用工具不下结论：

```
Thought: 再查一次
Action: search[xxx]
Observation: ...
Thought: 再查一次
Action: search[xxx]
...
```

**解决**：

- `max_iterations` 强制终止
- 检测重复 Action 并提示 LLM
- 用 Plan-and-Execute 替代 ReAct

#### 挑战四：参数错误

LLM 可能传入错误参数：

```
Action: calculator[两加三]  ← 应该是 2+3
```

**解决**：

- 用 Pydantic schema 验证参数
- 错误反馈让 LLM 修正
- 提示词中说明参数格式

### 6.4 面试题

**Q1: ReAct 和 Function Calling 的本质区别？**

A: ReAct 用**文本**编码工具调用（`Action: tool[input]`），需正则解析；Function Calling 用**结构化 JSON** 原生编码，无需解析。ReAct 任何 LLM 都能用但可靠性低，Function Calling 需模型支持但可靠性高。

**Q2: 为什么 Agent/Executor 要分离？**

A: 单一职责。Agent 负责"决策"（构建提示词、解析输出），Executor 负责"执行"（驱动循环、异常处理）。分离后同一 Agent 可用不同 Executor 执行（同步/异步/分布式），同一 Executor 可驱动不同 Agent（ReAct/Structured/Plan-and-Execute）。

**Q3: max_iterations 应该设多少？**

A: 取决于任务复杂度。简单计算 3-5 次够用，复杂研究可能需要 10-20 次。设太小会过早终止，设太大可能浪费 token。生产中可结合超时和 early stopping 动态调整。

**Q4: 工具的 description 怎么写效果好？**

A: 包含三点：(1) 功能说明（做什么）、(2) 输入格式（怎么调）、(3) 使用示例。如 `"数学计算器。输入数学表达式，返回结果。如: 2 + 3 * 4"`。描述不清会导致 LLM 选错工具或传错参数。

**Q5: ReAct 的 Thought 有什么用？**

A: 三大作用：(1) **可解释性**——展示推理过程便于审计；(2) **自我引导**——LLM 通过写 Thought 理清思路（Chain-of-Thought 效应）；(3) **调试**——定位哪一步推理出错。Function Calling 没有 Thought，可解释性差。

### 6.5 Agent 的类型谱系

除了 ReAct，还有多种 Agent 范式，各有适用场景：

| Agent 类型 | 原理 | 适合场景 | 优势 |
|-----------|------|---------|------|
| ReAct | Thought-Action-Observation 循环 | 通用、教学 | 可解释、通用 |
| Function Calling | LLM 原生输出 JSON 调用 | 生产、闭源模型 | 可靠、结构化 |
| Plan-and-Execute | 先制定计划再逐步执行 | 复杂多步任务 | 全局规划、省 token |
| Self-Ask | 自我提问分解问题 | 多跳推理 | 适合链式推理 |
| Tree-of-Thought | 树状探索多条推理路径 | 博弈、创意 | 探索多方案 |
| Reflexion | 失败后反思并重试 | 自我改进 | 从错误中学习 |

#### Plan-and-Execute 示例

```python
# Plan-and-Execute: 先规划再执行
plan_prompt = """把以下问题分解为多个子步骤:
问题: {question}
请输出步骤列表，每步说明要做什么。
"""

# 1. 规划
plan = llm.invoke(plan_prompt.format(question=question))
# "1. 搜索苹果价格\n2. 计算总价\n3. 格式化答案"

# 2. 逐步执行
for step in parse_steps(plan):
    step_result = executor.invoke(step)
    # 把结果加入上下文，继续下一步
```

**对比 ReAct**：ReAct 是"边想边做"，Plan-and-Execute 是"先想好再做"。后者全局规划更好，但前期 token 消耗大。

### 6.6 练习题

1. **实现一个 WikipediaSearch 工具**：继承 BaseTool，调用 wikipedia API 搜索。

2. **实现一个 PythonREPL 工具**：执行 Python 代码，注意安全限制。

3. **实现一个带记忆的 Agent**：让 Agent 能记住之前的对话上下文。

4. **实现 Plan-and-Execute Agent**：先让 LLM 制定计划，再逐步执行。

5. **对比 ReAct 和 Function Calling**：用相同任务，对比两种方式的 token 消耗、准确率、延迟。

6. **实现工具检索**：当工具很多时，先检索相关工具再调用，避免提示词过长。

7. **实现 early stopping**：检测 LLM 重复调用相同 Action 时提前终止。

8. **思考题**：如果 LLM 输出的 Action 格式错误，应该如何恢复？设计一个容错策略。

9. **实现多 Agent 协作**：两个 Agent 分别擅长数学和搜索，根据问题路由给对应 Agent。

10. **思考题**：为什么 `BaseTool` 继承 `Runnable` 而非独立设计？这样有什么好处？

### 6.7 拓展练习

11. **实现一个带审批流的 Agent**：某些工具调用前需人工确认，用 `input()` 暂停等待。

12. **实现 Agent 的流式输出**：让 Thought 实时打印，而非等完整回复。

13. **对比评估**：构造 20 个需多步推理的问题，对比 ReAct Agent 和直接 LLM 的准确率。

14. **实现工具版本管理**：同一工具有多个版本，Agent 根据任务选择版本。

---

## 七、最佳实践

### 7.1 工具设计

```python
# 好的工具描述
good_tool = Tool(
    name="calculator",
    description="数学计算器。输入数学表达式（支持+-*/^%），返回计算结果。示例: calculator[2 + 3 * 4] → 14",
    func=calc_func,
)

# 差的工具描述
bad_tool = Tool(
    name="calc",
    description="计算",
    func=calc_func,
)
```

**工具设计原则**：

1. **name 简洁明确**：`calculator` 而非 `calc` 或 `math_tool_1`
2. **description 完整**：功能 + 输入格式 + 示例
3. **输入输出明确**：LLM 需知道传什么、返回什么
4. **错误信息友好**：错误时返回可读信息，让 LLM 能修正

### 7.2 提示词优化

```python
# 带示例的 ReAct 提示词
ENHANCED_REACT_PROMPT = """请回答以下问题。你可以使用以下工具:

{tools_description}

使用格式:
Thought: 你的推理
Action: 工具名[工具输入]
Observation: 工具返回的结果
... (Thought/Action/Observation 可重复多次)
Thought: 我现在知道答案了
Final Answer: 最终答案

示例:
问题: 2 + 3 等于多少？
Thought: 这是一个简单加法，我用计算器
Action: calculator[2 + 3]
Observation: 5
Thought: 我现在知道答案了
Final Answer: 5

开始!

问题: {question}
{scratchpad}"""
```

**提示词优化技巧**：

- 加 Few-shot 示例展示正确格式
- 明确说明何时该用工具、何时直接回答
- 对复杂工具，说明参数格式

### 7.3 max_iterations 调优

```python
# 根据任务复杂度调整
max_iterations_map = {
    "simple_calc": 3,        # 简单计算
    "single_search": 5,      # 单次搜索
    "multi_step": 10,        # 多步推理
    "research": 20,          # 深度研究
}

# 动态调整：根据问题长度估计
def estimate_iterations(question: str) -> int:
    word_count = len(question.split())
    if word_count < 10:
        return 5
    elif word_count < 30:
        return 10
    else:
        return 15
```

### 7.4 错误处理策略

```python
class RobustAgentExecutor(AgentExecutor):
    """带完整错误处理的执行器。"""

    def invoke(self, input: str, config=None) -> str:
        try:
            return super().invoke(input, config)
        except Exception as e:
            # 降级：直接用 LLM 回答
            return self.agent.llm.invoke(f"无法使用工具，请直接回答: {input}")

    def _handle_tool_error(self, tool_name: str, error: Exception) -> str:
        # 重试一次
        if self._should_retry(error):
            return "请重试"
        # 降级
        return f"工具 {tool_name} 出错，请换一种方式"
```

### 7.5 监控与可观测性

```python
# 记录每次 Agent 执行的指标
class MonitoredExecutor(AgentExecutor):
    def invoke(self, input: str, config=None) -> str:
        import time
        start = time.time()

        result = super().invoke(input, config)

        metrics = {
            "question": input,
            "answer": result,
            "steps": len(self.intermediate_steps),
            "tools_used": [s[1] for s in self.intermediate_steps],
            "duration": time.time() - start,
        }
        print(f"Agent metrics: {metrics}")
        # 实际生产中发送到 LangSmith / Prometheus / 日志系统
        return result
```

**关键指标**：

- **步数**：平均几步完成（过多可能低效）
- **工具使用分布**：哪些工具最常用
- **延迟**：端到端响应时间
- **错误率**：工具调用失败比例
- **token 消耗**：每次执行的 token 数

### 7.6 工具数量管理

当工具很多时，提示词会过长（每个工具的 description 都要塞进 prompt）：

```python
# 工具检索：先检索相关工具，再只把相关工具放入 prompt
def select_relevant_tools(question: str, all_tools: list, k: int = 3) -> list:
    """用嵌入相似度选择最相关的 k 个工具。"""
    # 把每个工具的 description 嵌入
    # 把 question 嵌入
    # 返回最相似的 k 个工具
    ...

# 使用
relevant_tools = select_relevant_tools(question, all_tools, k=3)
agent = ReActAgent(llm=llm, tools=relevant_tools)
```

**生产建议**：

- 工具 < 5 个：全部放入 prompt
- 工具 5-20 个：按类别分组，先选类别再选工具
- 工具 > 20 个：用工具检索（先检索相关工具）

### 7.7 多 Agent 路由

不同问题路由给不同 Agent：

```python
def route_agent(question: str) -> str:
    """根据问题类型路由给对应 Agent。"""
    if "计算" in question or "数学" in question:
        return calc_agent.invoke(question)
    elif "搜索" in question or "查询" in question:
        return search_agent.invoke(question)
    else:
        return general_agent.invoke(question)
```

更优雅的做法是用 LLM 做路由：

```python
route_prompt = """判断以下问题应该用哪个 Agent:
- calc: 数学计算
- search: 信息搜索
- general: 通用问答

问题: {question}
Agent:"""
route = llm.invoke(route_prompt.format(question=question)).strip()
```

### 7.8 安全考虑

```python
# 1. 工具白名单：只允许特定工具
SAFE_TOOLS = ["calculator", "search"]  # 不允许 "execute_code"

# 2. 输入验证：检查工具输入
def validate_tool_input(tool_name: str, tool_input: str) -> bool:
    if tool_name == "calculator":
        return bool(re.match(r"^[\d\s+\-*/().,%^]+$", tool_input))
    return True

# 3. 输出过滤：防止工具返回敏感信息
def filter_output(output: str) -> str:
    # 脱敏处理
    return re.sub(r'\d{16,}', '[REDACTED]', output)  # 隐藏长数字（如信用卡号）

# 4. 速率限制：防止工具被频繁调用
from functools import lru_cache
@lru_cache(maxsize=100)
def rate_limited_call(tool, input):
    return tool.invoke(input)
```

**安全清单**：

- ✅ 工具白名单
- ✅ 输入验证
- ✅ 输出过滤
- ✅ 速率限制
- ✅ 审计日志
- ✅ 最大迭代次数
- ✅ 敏感操作人工审批

---

## 八、总结

本章完整解析了 Mini-LangChain 的 Agent 实现，覆盖三个核心组件：

| 组件 | 作用 | 核心方法 | 教学实现 |
|------|------|---------|---------|
| `BaseTool` | 工具抽象 | `invoke`, `_run` | `Calculator`, `FakeSearch`, `Tool` |
| `ReActAgent` | 决策者 | `build_prompt`, `parse_output` | ReAct 提示词 + 正则解析 |
| `AgentExecutor` | 执行者 | `invoke` | ReAct 循环 + 错误处理 |

**核心洞察**：

1. **Agent 的本质是文本即程序**：LLM 用文本"编程"，框架"执行"
2. **ReAct = Thought + Action + Observation 循环**：推理-行动-观察
3. **Agent/Executor 分离**：决策与执行解耦
4. **工具统一接口 `str → str`**：简化设计，兼容任何 LLM
5. **错误反馈即自我修复**：工具错误让 LLM 自主调整

**与官方版的差异**：

- 教学版用 3 个类讲清 Agent 骨架，官方版用 50+ 个类覆盖各种 Agent 类型
- 教学版用正则解析，官方版用 Pydantic + Function Calling
- 教学版无 LangGraph，官方版已迁移到图结构
- **但核心抽象完全一致**：理解教学版就理解了 Agent 的骨架

**下一步学习**：

- 99 章：对比官方实现——理解教学版和官方版的取舍
- 延伸：LangGraph——图结构 Agent 编排

**延伸阅读**：

- 原论文：Yao et al. "ReAct: Synergizing Reasoning and Acting in Language Models" (2022)
- 官方文档：LangChain Agents、LangGraph
- Function Calling：OpenAI Function Calling Guide
- Survey：Wang et al. "A Survey on Large Language Model based Autonomous Agents" (2023)

---

/// note | 本章源码索引
- `src/mini_langchain/tools/base.py` — BaseTool, Tool, Calculator, FakeSearch
- `src/mini_langchain/agents/react.py` — ReActAgent, AgentAction, REACT_PROMPT_TEMPLATE
- `src/mini_langchain/agents/agent_executor.py` — AgentExecutor
///
