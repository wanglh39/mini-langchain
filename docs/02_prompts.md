# 2.1 提示词模板

> 变量插值与消息组装——**模板即 Runnable**，这是理解 LCEL 的关键一步。

提示词（Prompt）是大语言模型应用的"接口契约"。同一套模型，不同的提示词会产生截然不同的输出；同一套提示词，不同的变量填充又会得到不同的具体请求。`PromptTemplate` 与 `ChatPromptTemplate` 正是用来管理"模板 + 变量 → 完整提示词"这一关键环节的两个类。

本章节将从设计动机出发，逐步剖析教学版 Mini-LangChain 中提示词模板的实现细节、典型用法、与官方版的差异以及工程实践中的注意事项。读完本章，你应当能够：

- 理解为什么 `PromptTemplate` 被设计为 `Runnable[dict, str]` 而非 `Runnable[str, str]`；
- 熟练使用 `partial` 进行变量预填充，并解释其不可变设计的意义；
- 用 `ChatPromptTemplate.from_messages` 组装多角色消息；
- 在 LCEL 管道中正确串联 `prompt | llm | parser`；
- 识别教学版与官方版的能力边界，避免在生产中误用简化实现。

---

## 一、设计动机

### 1.1 问题：硬编码提示词不可复用

最朴素的调用方式是把提示词直接写死在代码里：

```python
result = llm.invoke("讲一个关于猫的笑话")
```

这种写法看似简单，却隐藏着三个工程问题：

1. **不可复用**：想换主题就要改源码，违反开闭原则；
2. **不可测试**：提示词与业务逻辑耦合，难以单独对"提示词构造"做单元测试；
3. **不可观测**：日志中只能看到最终拼好的字符串，无法分辨"模板"和"变量"的来源，调试困难。

当应用规模变大，提示词会演化出几十甚至上百个变体，硬编码会让维护成本爆炸式增长。

### 1.2 第二个问题：变量与模板混在一起

即使把字符串提取成常量，仍然不够：

```python
JOKE_PROMPT = "讲一个关于{}的笑话"  # 用 {} 占位
result = llm.invoke(JOKE_PROMPT.format("猫"))
```

这里 `format` 调用散落在各处，谁也不知道这个模板需要几个变量、变量叫什么名字。一旦模板改成 `"讲一个关于{topic}的{style}笑话"`，所有调用点都要同步修改，否则运行时才会报 `KeyError`。

我们需要的不仅是"参数化"，更是"**结构化的参数化**"——模板自己声明它需要哪些变量，调用方据此构造输入。

### 1.3 第三个问题：多角色消息的组装

现代对话模型（GPT-4、Claude、Gemini）都采用多角色消息格式：

```python
messages = [
    {"role": "system", "content": "你是一个翻译"},
    {"role": "user", "content": "hello"},
]
```

如果手动拼接这种结构，代码会被 `if role == "system"` 之类的分支填满。我们需要一个**声明式**的方式描述"这个对话由哪些角色消息组成，每条消息里有哪些变量"。

### 1.4 解决方案：PromptTemplate

`PromptTemplate` 把模板字符串和变量分离：

```python
prompt = PromptTemplate("讲一个关于{topic}的笑话")
result = (prompt | llm).invoke({"topic": "猫"})
```

模板与逻辑分离，变量通过字典传入。模板自己用 `string.Formatter` 解析出 `{topic}`，无需手动声明变量列表。

### 1.5 关键洞察：模板即 Runnable

`PromptTemplate` 是 `Runnable[dict, str]`——输入变量字典，输出格式化字符串。这意味着它能**直接参与管道**：

```python
# prompt: dict → str
# llm:    str → str
# parser: str → Any
chain = prompt | llm | parser   # dict → Any
```

类型完美匹配，无需任何适配代码。这是 LCEL（LangChain Expression Language）类型安全的根基：管道中每一步的输出类型必须与下一步的输入类型匹配，而 `dict → str` 正好是提示词到模型的衔接点。

如果 `PromptTemplate` 不是 `Runnable`，我们就得在管道里写 `lambda vars: prompt.invoke(vars)`，或者引入专门的适配函数。把它做成 `Runnable`，让"模板"和"模型"、"解析器"在同一个抽象层级上组合，是 LCEL 简洁性的来源。

### 1.6 为什么是 `dict → str` 而非 `str → str`

一个自然的问题是：为什么不把输入也设计成 `str`？比如 `prompt.invoke("猫")`。

答案在于**结构化语义**。提示词通常有多个变量：

```python
prompt = PromptTemplate("用{language}写关于{topic}的{style}内容")
```

如果输入是 `str`，就无法区分"language=猫, topic=中文"还是"language=中文, topic=猫"——位置参数在变量多时会变得不可维护。`dict` 的键名即变量名，语义自明：

```python
prompt.invoke({"language": "中文", "topic": "猫", "style": "幽默地"})
```

这也是为什么 `PromptTemplate` 的类型签名是 `Runnable[dict[str, Any], str]`——`dict` 精确表达了"多个命名变量"的语义。

---

## 二、架构设计

### 2.1 类图总览

```mermaid
graph LR
    R["Runnable[dict, str]<br/>（LCEL 接口）"]

    subgraph "prompts 模块"
        PT["PromptTemplate<br/>── 单条文本模板 ──<br/>template: str<br/>input_variables: list[str]<br/>partial_variables: dict"]
        CPT["ChatPromptTemplate<br/>── 多角色消息模板 ──<br/>messages: list[MessageTemplate]<br/>partial_variables: dict"]
        MT["MessageTemplate<br/>role: str<br/>template: str"]
        CM["ChatMessage<br/>role: str<br/>content: str"]
    end

    R --> PT
    R --> CPT
    MT --> CM
    CPT --> MT

    style R fill:#e1f5fe,stroke:#01579b
    style PT fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style CPT fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    style MT fill:#c8e6c9,stroke:#388e3c
    style CM fill:#c8e6c9,stroke:#388e3c
```

两个模板类都实现 `Runnable[dict, str]` 接口，因此都可以用 `|` 串联进管道。`ChatPromptTemplate` 内部由若干 `MessageTemplate` 组成，每个 `MessageTemplate` 格式化后产生一条 `ChatMessage`。

### 2.2 PromptTemplate 内部数据流

```mermaid
graph LR
    subgraph "PromptTemplate.invoke({'topic': '猫'})"
        P["模板: '讲一个关于{topic}的笑话'"]
        PV["partial_variables: {}"]
        I["input: {'topic': '猫'}"]
        M["合并: {**partial, **input}"]
        F["str.format(**vars)"]
        O["输出: '讲一个关于猫的笑话'"]
    end

    P --> F
    PV --> M
    I --> M
    M --> F
    F --> O

    style P fill:#e1f5fe
    style O fill:#c8e6c9
    style M fill:#fff3e0
```

关键步骤是 `{**self.partial_variables, **input}`——预填充变量与运行时输入合并，且**输入覆盖预填充**。这允许调用方在运行时临时覆盖 `partial` 设定的值，提供了灵活性。

### 2.3 ChatPromptTemplate 内部数据流

```mermaid
graph LR
    subgraph "ChatPromptTemplate.invoke({'role': '翻译', 'question': 'hello'})"
        M1["MessageTemplate('system', '你是{role}')"]
        M2["MessageTemplate('human', '{question}')"]
        V["合并变量"]
        F1["ChatMessage('system', '你是翻译')"]
        F2["ChatMessage('human', 'hello')"]
        J["'\\n'.join(...)"]
        O["'System: 你是翻译\\nHuman: hello'"]
    end

    M1 --> F1
    M2 --> F2
    V --> F1
    V --> F2
    F1 --> J
    F2 --> J
    J --> O

    style O fill:#c8e6c9
```

每条 `MessageTemplate` 独立格式化，最后用 `\n` 拼接。输出格式 `"Role: content"` 是教学版的约定——`ChatOpenAI` 内部会按行解析、还原为 OpenAI 消息列表。

### 2.4 继承关系与 Runnable 接口

```mermaid
classDiagram
    class Runnable~Input, Output~ {
        +invoke(input, config) Output
        +or(other) Runnable
    }
    class PromptTemplate {
        +str template
        +list~str~ input_variables
        +dict partial_variables
        +invoke(input, config) str
        +partial(**kwargs) PromptTemplate
    }
    class ChatPromptTemplate {
        +list~MessageTemplate~ messages
        +dict partial_variables
        +from_messages(messages) ChatPromptTemplate
        +invoke(input, config) str
        +partial(**kwargs) ChatPromptTemplate
    }

    Runnable <|-- PromptTemplate
    Runnable <|-- ChatPromptTemplate
```

两个模板类都继承自 `Runnable[dict, str]`，但**互不继承**——它们是平行的两种模板形态。`ChatPromptTemplate` 不是 `PromptTemplate` 的子类，因为多角色消息无法用单一 `template: str` 表达。

### 2.5 partial 机制：不可变设计

```python
prompt = PromptTemplate("用{language}写关于{topic}的内容")
chinese = prompt.partial(language="中文")  # 预填充 language
chinese.invoke({"topic": "猫"})             # 只需提供 topic
```

`partial` 返回新实例，原模板不变——这是**不可变设计**，避免副作用。其意义在于：

1. **线程安全**：多个线程可以共享同一个 `prompt`，各自 `partial` 出不同变体，互不影响；
2. **可推理性**：原模板的 `partial_variables` 永远是构造时的值，不会被后续操作偷偷改掉；
3. **可复用**：同一个基础模板可以派生出多个预填充变体，每个变体独立使用。

```python
base = PromptTemplate("{style}地介绍{topic}")
funny = base.partial(style="幽默")
serious = base.partial(style="严肃")
# base / funny / serious 三个独立模板，互不影响
```

### 2.6 两种模板对比

| 类 | 输入 | 输出 | 用途 | 输出格式 |
|----|------|------|------|----------|
| `PromptTemplate` | `dict` | `str` | 单条文本提示 | 直接返回格式化字符串 |
| `ChatPromptTemplate` | `dict` | `str` | 多角色消息 | `"Role: content"` 多行拼接 |

两者输出都是 `str`，因此下游的 `BaseLLM` 不需要区分它们——`ChatOpenAI` 内部通过解析 `"Role: content"` 标记来识别是否为多角色消息。这种"统一输出为字符串"的设计简化了类型系统，是教学版的有意取舍。

---

## 三、关键源码解析

### 3.1 PromptTemplate 完整源码

???+ abstract "src/mini_langchain/prompts/base.py"
    ```python
    class PromptTemplate(Runnable[dict[str, Any], str]):
        """提示词模板：变量插值 → 格式化字符串。"""

        def __init__(
            self,
            template: str,
            input_variables: list[str] | None = None,
            partial_variables: dict[str, Any] | None = None,
        ) -> None:
            self.template = template
            self._formatter = string.Formatter()
            self.input_variables: list[str] = (
                input_variables if input_variables is not None else self._extract_variables(template)
            )
            self.partial_variables: dict[str, Any] = partial_variables or {}

        @staticmethod
        def _extract_variables(template: str) -> list[str]:
            """从模板字符串中自动提取变量名。"""
            formatter = string.Formatter()
            return [field_name for _, field_name, _, _ in formatter.parse(template) if field_name]

        def invoke(
            self,
            input: dict[str, Any],
            config: RunnableConfig | None = None,
        ) -> str:
            """格式化模板：合并 partial_variables 和 input，插值。"""
            variables = {**self.partial_variables, **input}
            return self.template.format(**variables)

        def partial(self, **kwargs: Any) -> PromptTemplate:
            """预填充部分变量，返回新的 PromptTemplate。"""
            new_partial = {**self.partial_variables, **kwargs}
            return PromptTemplate(
                template=self.template,
                input_variables=self.input_variables,
                partial_variables=new_partial,
            )

        @classmethod
        def from_template(cls, template: str) -> PromptTemplate:
            """从模板字符串创建 PromptTemplate（自动提取变量）。"""
            return cls(template=template)
    ```

### 3.2 关键设计点逐行解析

#### 3.2.1 `_extract_variables`：自动提取变量名

```python
@staticmethod
def _extract_variables(template: str) -> list[str]:
    formatter = string.Formatter()
    return [field_name for _, field_name, _, _ in formatter.parse(template) if field_name]
```

`string.Formatter.parse()` 是 Python 标准库的隐藏宝藏。它会解析模板字符串，返回一个迭代器，每个元素是 `(literal_text, field_name, format_spec, conversion)` 四元组。其中 `field_name` 就是 `{...}` 里的变量名。

```python
>>> import string
>>> list(string.Formatter().parse("你好{name}，你{age}岁"))
[('你好', 'name', '', None), ('，你', 'age', '', None), ('岁', None, '', None)]
```

利用这个方法，`PromptTemplate` 能自动从模板提取变量名，无需手动声明：

```python
prompt = PromptTemplate("用{language}写关于{topic}的内容")
prompt.input_variables  # ['language', 'topic']
```

这避免了"模板改了但忘记更新变量列表"的同步问题。

#### 3.2.2 `invoke`：合并变量并插值

```python
def invoke(self, input, config=None):
    variables = {**self.partial_variables, **input}
    return self.template.format(**variables)
```

核心只有两行，但信息量很大：

1. `{**self.partial_variables, **input}` —— 字典合并，**后者覆盖前者**。这意味着运行时 `input` 可以覆盖 `partial` 预设值，提供了"默认值 + 临时覆盖"的语义；
2. `self.template.format(**variables)` —— 用 `str.format` 做插值。这是 Python 原生方法，支持 `{name}`、`{name:>10}`、`{name!r}` 等格式说明符。

注意 `config` 参数被接受但未使用——这是 `Runnable` 接口的要求，便于在管道中统一传递配置。教学版不处理回调，所以忽略它。

#### 3.2.3 `partial`：不可变预填充

```python
def partial(self, **kwargs):
    new_partial = {**self.partial_variables, **kwargs}
    return PromptTemplate(
        template=self.template,
        input_variables=self.input_variables,
        partial_variables=new_partial,
    )
```

注意它**返回新实例**而非修改 `self`。这是函数式编程的不可变思想：

```python
base = PromptTemplate("{a}{b}")
p1 = base.partial(a="x")
p2 = base.partial(a="y")
# base.partial_variables 仍是 {}
# p1 和 p2 互不影响
```

如果 `partial` 修改 `self`，那么 `p1` 和 `p2` 会指向同一个被反复修改的对象，产生难以追踪的 bug。

#### 3.2.4 `from_template`：语义化构造

```python
@classmethod
def from_template(cls, template: str) -> PromptTemplate:
    return cls(template=template)
```

这个类方法等价于直接调用构造函数，但语义更清晰——`PromptTemplate.from_template("...")` 明确表达"从模板字符串创建"，而 `PromptTemplate("...")` 可能让人困惑第一个参数是什么。这是 API 设计中"**显式优于隐式**"的体现。

### 3.3 ChatPromptTemplate 完整源码

???+ abstract "src/mini_langchain/prompts/chat.py"
    ```python
    @dataclass
    class ChatMessage:
        role: str
        content: str

        def __str__(self) -> str:
            return f"{self.role.capitalize()}: {self.content}"

    @dataclass
    class MessageTemplate:
        role: str
        template: str

        def format(self, **kwargs: Any) -> ChatMessage:
            return ChatMessage(role=self.role, content=self.template.format(**kwargs))

        @property
        def input_variables(self) -> list[str]:
            import string
            formatter = string.Formatter()
            return [field_name for _, field_name, _, _ in formatter.parse(self.template) if field_name]

    class ChatPromptTemplate(Runnable[dict[str, Any], str]):
        def __init__(self, messages, partial_variables=None):
            self.messages: list[MessageTemplate] = messages
            self.partial_variables: dict[str, Any] = partial_variables or {}

        @classmethod
        def from_messages(cls, messages, partial_variables=None):
            return cls(
                messages=[MessageTemplate(role, template) for role, template in messages],
                partial_variables=partial_variables,
            )

        @property
        def input_variables(self) -> list[str]:
            seen: set[str] = set()
            result: list[str] = []
            for msg in self.messages:
                for var in msg.input_variables:
                    if var not in seen:
                        seen.add(var)
                        result.append(var)
            return result

        def invoke(self, input, config=None):
            variables = {**self.partial_variables, **input}
            formatted = [msg.format(**variables) for msg in self.messages]
            return "\n".join(str(m) for m in formatted)

        def partial(self, **kwargs):
            new_partial = {**self.partial_variables, **kwargs}
            return ChatPromptTemplate(messages=self.messages, partial_variables=new_partial)
    ```

### 3.4 ChatPromptTemplate 关键设计点

#### 3.4.1 `from_messages`：声明式消息组装

```python
@classmethod
def from_messages(cls, messages, partial_variables=None):
    return cls(
        messages=[MessageTemplate(role, template) for role, template in messages],
        partial_variables=partial_variables,
    )
```

`from_messages` 接收 `[(role, template), ...]` 列表，把每对转换为 `MessageTemplate`。这种声明式 API 让消息结构一目了然：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}，用{language}回答"),
    ("human", "{question}"),
])
```

对比命令式构造：

```python
prompt = ChatPromptTemplate([
    MessageTemplate("system", "你是{role}，用{language}回答"),
    MessageTemplate("human", "{question}"),
])
```

声明式版本更简洁，且不需要用户知道 `MessageTemplate` 的存在——API 把内部实现细节藏了起来。

#### 3.4.2 `input_variables`：跨消息去重

```python
@property
def input_variables(self) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for msg in self.messages:
        for var in msg.input_variables:
            if var not in seen:
                seen.add(var)
                result.append(var)
    return result
```

多个消息可能引用同一个变量（如 `{language}` 同时出现在 system 和 human 消息中）。这里用 `seen` 集合去重，同时保持首次出现的顺序。这是"**有序去重**"的标准写法。

#### 3.4.3 `invoke`：逐条格式化后拼接

```python
def invoke(self, input, config=None):
    variables = {**self.partial_variables, **input}
    formatted = [msg.format(**variables) for msg in self.messages]
    return "\n".join(str(m) for m in formatted)
```

注意所有消息**共享同一份变量**。这意味着 `{role}` 出现在 system 消息里，调用方只需提供一次 `role` 值，所有消息都会被同一个值填充。这是合理的——多角色对话中，变量通常是全局的（如用户语言偏好、角色设定）。

输出格式 `"Role: content"` 用 `\n` 拼接。这个格式是教学版的内部约定，`ChatOpenAI._parse_prompt_to_messages` 会按行解析还原。这种"字符串作为消息载体"的设计简化了类型系统，但牺牲了类型安全——如果用户手动构造了不符合格式的字符串，解析会出错。

#### 3.4.4 `ChatMessage.__str__`：角色标记约定

```python
def __str__(self) -> str:
    return f"{self.role.capitalize()}: {self.content}"
```

`role.capitalize()` 把 `"system"` 转为 `"System"`，`"human"` 转为 `"Human"`。这个大小写约定是解析时的关键——`ChatOpenAI` 按 `"System:"`、`"Human:"`、`"AI:"` 前缀识别角色。如果角色名包含意外字符（如 `"system_v2"`），解析会失败，整行会被当作 `user` 消息兜底。

### 3.5 两个模板的协作

`ChatPromptTemplate` 和 `PromptTemplate` 在管道中可以互换，因为它们都是 `Runnable[dict, str]`：

```python
# 用 PromptTemplate
chain1 = PromptTemplate("翻译: {text}") | llm

# 用 ChatPromptTemplate
chain2 = ChatPromptTemplate.from_messages([
    ("system", "你是翻译"),
    ("human", "{text}"),
]) | llm
```

下游的 `llm` 不关心上游是哪种模板，只关心收到一个 `str`。这种"**输出类型统一**"的设计让组件可以自由组合。

---

## 四、实际应用场景

### 4.1 场景 1：基本插值

最基础的用法——单变量模板：

```python
from mini_langchain import PromptTemplate, FakeLLM

prompt = PromptTemplate("讲一个关于{topic}的笑话")
llm = FakeLLM(response_func=lambda p: f"好的: {p}")

chain = prompt | llm
print(chain.invoke({"topic": "猫"}))
# "好的: 讲一个关于猫的笑话"
```

`prompt` 把 `{"topic": "猫"}` 格式化为 `"讲一个关于猫的笑话"`，`llm` 接收这个字符串并返回。整个管道的类型流是 `dict → str → str`。

### 4.2 场景 2：多变量模板

一个模板可以有多个变量：

```python
prompt = PromptTemplate("用{style}的语气，向{audience}介绍{topic}")

result = prompt.invoke({
    "style": "幽默",
    "audience": "初学者",
    "topic": "Python 装饰器",
})
# "用幽默的语气，向初学者介绍Python 装饰器"
```

变量越多，越能体现 `dict` 输入的优势——位置参数在 4 个变量以上时就难以维护了。

配合 `FakeLLM` 看完整管道：

```python
llm = FakeLLM(response_func=lambda p: f"【回复】{p}")
chain = prompt | llm

print(chain.invoke({
    "style": "幽默",
    "audience": "初学者",
    "topic": "Python 装饰器",
}))
# "【回复】用幽默的语气，向初学者介绍Python 装饰器"
```

### 4.3 场景 3：partial 预填充

当某些变量在构造时已知，另一些在运行时才确定，用 `partial` 分步填充：

```python
prompt = PromptTemplate("{format_instructions}\n\n问题: {question}")

# 部署时：预填充格式说明
json_prompt = prompt.partial(format_instructions="请以 JSON 格式回答，字段为 answer 和 confidence")
yaml_prompt = prompt.partial(format_instructions="请以 YAML 格式回答")

# 运行时：只需提供 question
print(json_prompt.invoke({"question": "猫的寿命"}))
# "请以 JSON 格式回答，字段为 answer 和 confidence\n\n问题: 猫的寿命"

print(yaml_prompt.invoke({"question": "猫的寿命"}))
# "请以 YAML 格式回答\n\n问题: 猫的寿命"
```

典型应用：把"输出格式说明"预填充为不同变体（JSON / YAML / Markdown），运行时只传问题。原 `prompt` 不变，可以反复派生。

### 4.4 场景 4：管道组合

`PromptTemplate` 在管道中的典型位置是**最左端**——它消费 `dict`，产出 `str` 给后续的 `llm`：

```python
from mini_langchain import PromptTemplate, FakeLLM, StrOutputParser

prompt = PromptTemplate("用一句话解释{concept}")
llm = FakeLLM(response_func=lambda p: f"{p}就是这样一个东西")
parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({"concept": "递归"})
# "用一句话解释递归就是这样一个东西"
```

管道类型流：

```
dict ──prompt──→ str ──llm──→ str ──parser──→ str
```

每一步类型匹配，无需适配代码。这是 LCEL 的核心价值。

### 4.5 场景 5：聊天模板

多角色消息用 `ChatPromptTemplate`：

```python
from mini_langchain.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，请用{language}回答"),
    ("human", "{question}"),
])

result = chat_prompt.invoke({
    "role": "翻译",
    "language": "中文",
    "question": "hello",
})
# "System: 你是一个翻译，请用中文回答\nHuman: hello"
```

输出是 `"Role: content"` 多行字符串。当这个字符串传给 `ChatOpenAI` 时，它会被解析回消息列表：

```python
[
    {"role": "system", "content": "你是一个翻译，请用中文回答"},
    {"role": "user", "content": "hello"},
]
```

### 4.6 场景 6：多轮对话模板

在 few-shot 学习中，模板会包含若干 `("ai", ...)` 消息作为示例：

```python
few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是情感分析助手，输出 positive 或 negative"),
    # few-shot 示例
    ("human", "这个产品太棒了！"),
    ("ai", "positive"),
    ("human", "完全浪费时间"),
    ("ai", "negative"),
    # 真实问题
    ("human", "{input}"),
])

result = few_shot_prompt.invoke({"input": "还不错，勉强能用"})
```

输出会包含所有示例消息和真实问题，模型据此学习输出格式。注意 few-shot 部分没有变量，只有最后的 `"{input}"` 需要填充——`invoke` 会对无变量的消息安全地 `format()`（相当于原样返回）。

### 4.7 场景 7：动态模板

有时模板字符串本身需要运行时构造。可以用 `from_template` 配合变量：

```python
def build_prompt(task: str) -> PromptTemplate:
    """根据任务类型动态构造模板。"""
    templates = {
        "translate": "请将以下文本翻译为{language}: {text}",
        "summarize": "请用{language}总结以下文本: {text}",
        "expand": "请用{language}扩写以下文本: {text}",
    }
    return PromptTemplate(templates[task])

# 运行时选择任务
prompt = build_prompt("translate")
print(prompt.invoke({"language": "英文", "text": "你好世界"}))
# "请将以下文本翻译为英文: 你好世界"
```

更动态的场景——模板字符串来自配置文件：

```python
import json

config = json.loads('{"template": "以{tone}口吻回答: {question}"}')
prompt = PromptTemplate.from_template(config["template"])
```

这把提示词从代码中解耦，可以不重新部署就修改提示词。生产中常配合版本控制管理提示词（如 LangSmith Hub）。

### 4.8 场景 8：partial 链式预填充

`partial` 可以链式调用，逐步填充变量：

```python
base = PromptTemplate("{language} {domain} {topic}")

# 第一步：固定语言
in_chinese = base.partial(language="用中文")
# 第二步：固定领域
chinese_tech = in_chinese.partial(domain="介绍技术话题")
# 第三步：运行时提供主题
print(chinese_tech.invoke({"topic": "量子计算"}))
# "用中文 介绍技术话题 量子计算"
```

每一步都返回新模板，原模板不变。这种"**柯里化**"式的逐步填充在需要分阶段构造提示词时很有用——比如先按用户语言分叉，再按任务类型分叉，最后填入具体内容。

### 4.9 场景 9：模板与回调

虽然教学版 `PromptTemplate` 不触发回调，但在管道中它可以配合 `llm` 的回调使用：

```python
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler

prompt = PromptTemplate("回答: {question}")
llm = FakeLLM(response_func=str.upper)

manager = CallbackManager([LoggingCallbackHandler()])
chain = prompt | llm

result = chain.invoke(
    {"question": "hello"},
    config={"callbacks": manager},
)
# [回调] LLM开始 | prompts=['回答: hello']
# [回调] LLM结束 | response=回答: HELLO
```

`config` 通过管道传递，`prompt` 忽略它，`llm` 使用它触发回调。这种"**配置穿透**"机制让回调只在实际计算发生时触发，模板格式化不产生回调噪声。

### 4.10 场景 10：混合使用两种模板

在同一个应用中，不同任务可以用不同模板：

```python
# 简单任务用 PromptTemplate
simple_prompt = PromptTemplate("翻译为英文: {text}")

# 复杂任务用 ChatPromptTemplate
complex_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是专业翻译，擅长{domain}领域"),
    ("human", "请翻译: {text}"),
    ("ai", "好的，以下是{domain}领域的专业翻译:"),
    ("human", "{text}"),
])

# 两者都可以接入同一个 llm
llm = FakeLLM(response_func=lambda p: f"→ {p}")
chain1 = simple_prompt | llm
chain2 = complex_prompt | llm
```

选择依据：需要角色分离（system 设定、few-shot 示例）时用 `ChatPromptTemplate`，简单文本插值用 `PromptTemplate`。

---

## 五、优势与局限

### 5.1 与官方 LangChain 对比

/// comparison | 对比官方实现

| 特性 | 官方 | 教学版 | 说明 |
|------|:----:|:------:|------|
| `str.format` 插值 | ✅ | ✅ | 基础变量插值 |
| `partial` 预填充 | ✅ | ✅ | 不可变设计 |
| 自动提取变量 | ✅ | ✅ | `string.Formatter` |
| `ChatPromptTemplate` | ✅ | ✅ | 多角色消息 |
| `from_template` / `from_messages` | ✅ | ✅ | 语义化构造 |
| jinja2 模板引擎 | ✅ | ❌ | 复杂模板逻辑（条件/循环） |
| `MessagesPlaceholder` | ✅ | ❌ | 动态消息插入 |
| 变量验证 | ✅ | ❌ | 检查所有变量已提供 |
| 返回 `BaseMessage` 对象 | ✅ | ❌ | 返回格式化字符串 |
| `format_messages()` 单独方法 | ✅ | ❌ | 统一在 `invoke` 中 |
| 模板持久化 | ✅ | ❌ | `save` / `load` |
| LangSmith 集成 | ✅ | ❌ | 提示词版本管理 |

教学版用 `str.format` 足够大多数场景。jinja2 在需要条件/循环时才有优势。

///

### 5.2 教学版的优势

1. **零依赖**：不需要安装 jinja2，`string.Formatter` 是标准库；
2. **可读性**：整个 `PromptTemplate` 只有 130 行，官方版数千行；
3. **类型清晰**：`Runnable[dict, str]` 一目了然，官方版有复杂的泛型约束；
4. **开箱即跑**：所有示例不需要 API Key，用 `FakeLLM` 即可演示。

### 5.3 教学版的局限

1. **无 jinja2 支持**：不能写 `{% if condition %}...{% endif %}`，复杂模板逻辑需要用 Python 代码预处理；
2. **无变量验证**：调用时少传变量会在 `str.format` 时抛 `KeyError`，而非构造时提前检查；
3. **无 `MessagesPlaceholder`**：不能在消息列表中插入动态数量的消息（如从记忆中插入历史）；
4. **输出为字符串**：官方版返回 `BaseMessage` 对象列表，类型更安全；教学版用 `"Role: content"` 约定，解析时可能出错；
5. **无持久化**：模板不能保存到文件或从 Hub 加载。

### 5.4 何时应该升级到官方版

- 需要条件/循环逻辑的模板 → 用 jinja2；
- 需要动态插入消息列表 → 用 `MessagesPlaceholder`；
- 需要提示词版本管理 → 用 LangSmith Hub；
- 需要严格的变量检查 → 官方版在构造时验证；
- 需要返回结构化消息对象 → 官方版返回 `BaseMessage`。

教学版的定位是"理解原理"，官方版的定位是"生产可用"。理解了教学版，迁移到官方版几乎是零成本——API 形状一致，只是多了能力。

---

## 六、延伸思考

### 6.1 模板引擎选择：str.format vs jinja2

`str.format` 和 jinja2 是两种不同的模板哲学：

| 维度 | `str.format` | jinja2 |
|------|--------------|--------|
| 语法 | `{variable}` | `{{ variable }}` |
| 条件 | ❌ | `{% if x %}...{% endif %}` |
| 循环 | ❌ | `{% for item in items %}...{% endfor %}` |
| 过滤器 | `!r` `!s` | `{{ x | upper }}` |
| 性能 | 快（标准库） | 略慢（需编译） |
| 学习成本 | 零（Python 自带） | 需学 jinja2 语法 |
| 适用场景 | 简单插值 | 复杂模板逻辑 |

教学版选择 `str.format` 是因为提示词工程中**简单插值占 90%**。需要条件/循环的场景，通常说明模板过于复杂——更好的做法是用 Python 代码预处理，把结果作为变量传入：

```python
# 不推荐：用 jinja2 在模板里写条件
template = "{% if advanced %}技术解释{% else %}通俗解释{% endif %}: {topic}"

# 推荐：用 Python 预处理
def build_prompt(advanced: bool, topic: str) -> str:
    style = "技术解释" if advanced else "通俗解释"
    return PromptTemplate("{style}: {topic}").invoke({"style": style, "topic": topic})
```

把逻辑留在 Python 里，模板只做插值，更易测试和维护。

### 6.2 为什么 PromptTemplate 是 Runnable[dict, str]

<details>
<summary>展开详细分析</summary>

如果 `PromptTemplate` 是 `Runnable[str, str]`，那么调用方式会是：

```python
prompt.invoke("猫")  # 但多个变量怎么办？
```

要么用位置参数（不可扩展），要么用约定分隔符（如 `"language=中文;topic=猫"`，脆弱）。`dict` 是表达"命名变量集合"的最自然方式：

```python
prompt.invoke({"language": "中文", "topic": "猫"})  # 语义自明
```

而输出是 `str` 而非 `dict`，因为下游的 `llm` 接收的是完整提示词文本。`dict → str` 的类型签名精确表达了"**多个变量 → 一段文本**"的语义。

这也是 LCEL 类型安全的体现：管道中每一步的输入输出类型必须匹配。如果 `prompt` 输出 `dict`，`llm` 就得改成接收 `dict`，整个类型链都会变。`str` 是"提示词"的自然载体，所以输出选 `str`。

</details>

### 6.3 partial 与柯里化的关系

`partial` 是函数式编程中**柯里化**（currying）的变体。原函数 `f(a, b, c)` 接收三个参数，`partial` 把它变成 `f_a = f.partial(a=1)`，`f_a` 只需接收 `b, c`。

在提示词场景下，这对应"**分阶段构造**"：

```python
# 阶段 1：按语言分叉
in_chinese = base.partial(language="中文")
in_english = base.partial(language="英文")

# 阶段 2：按领域分叉
chinese_tech = in_chinese.partial(domain="技术")
chinese_legal = in_chinese.partial(domain="法律")

# 阶段 3：运行时填入具体问题
chinese_tech.invoke({"question": "什么是递归？"})
```

每个 `partial` 调用都减少一个自由变量，最终 `invoke` 填入最后一个。这种构造方式让"配置树"清晰可见——语言 → 领域 → 具体问题。

### 6.4 面试题

<details>
<summary>Q1: PromptTemplate 为什么用 str.format 而不用 % 或 f-string？</summary>

- `%` 格式化是老式语法，不支持命名参数的字典展开 `%(name)s` 需要特殊语法；
- f-string 在定义时求值，不能把模板存为字符串后延迟格式化；
- `str.format` 支持 `{name}` 命名占位符，且模板可以是任意字符串（包括从文件加载的），最符合"模板"语义。

</details>

<details>
<summary>Q2: partial 为什么返回新实例而不是修改 self？</summary>

不可变设计避免共享状态导致的副作用。如果 `partial` 修改 `self`，多个地方共享同一个基础模板时，一个地方的 `partial` 会影响所有其他地方。返回新实例让每个 `partial` 派生独立模板，线程安全且可推理。

</details>

<details>
<summary>Q3: ChatPromptTemplate 为什么输出字符串而不是消息列表？</summary>

教学版为了简化类型系统。官方版返回 `BaseMessage` 对象列表，类型更安全但需要更多类定义。教学版用 `"Role: content"` 约定，`ChatOpenAI` 内部解析还原。代价是解析可能失败（如果用户手动构造了不符合格式的字符串），但教学场景下这个风险可接受。

</details>

<details>
<summary>Q4: 如果模板里有个变量没传，会发生什么？</summary>

`str.format` 会抛 `KeyError`：

```python
PromptTemplate("你好{name}").invoke({})
# KeyError: 'name'
```

教学版不做前置检查。官方版在构造时会验证 `input_variables`，并在 `invoke` 时检查所有变量已提供，给出更友好的错误信息。

</details>

<details>
<summary>Q5: 能不能用 PromptTemplate 实现 ChatPromptTemplate 的功能？</summary>

可以，但会丢失角色结构。比如：

```python
prompt = PromptTemplate("System: 你是{role}\nHuman: {question}")
```

这能产生相同格式的输出，但角色信息是硬编码在模板字符串里的，不能用 `from_messages` 声明式构造。`ChatPromptTemplate` 的价值在于把角色结构提升为一等公民，便于程序化操作（如动态插入消息）。

</details>

### 6.5 练习题

<details>
<summary>练习 1：实现一个支持默认值的 PromptTemplate</summary>

**题目**：扩展 `PromptTemplate`，使变量可以有默认值。未提供时用默认值，提供了用提供的值。

**参考答案**：

```python
class PromptTemplateWithDefaults(Runnable[dict, Any], str):
    def __init__(self, template, defaults=None):
        self.template = template
        self.defaults = defaults or {}

    def invoke(self, input, config=None):
        # 用 defaults 初始化，再用 input 覆盖
        variables = {**self.defaults, **input}
        return self.template.format(**variables)

prompt = PromptTemplateWithDefaults(
    "用{style}介绍{topic}",
    defaults={"style": "幽默"},  # style 有默认值
)
prompt.invoke({"topic": "Python"})  # "用幽默介绍Python"
prompt.invoke({"style": "严肃", "topic": "Python"})  # "用严肃介绍Python"
```

</details>

<details>
<summary>练习 2：实现 MessagesPlaceholder</summary>

**题目**：实现一个占位符，能在 `ChatPromptTemplate` 中动态插入消息列表（如从记忆中加载的历史）。

**参考答案**：

```python
class MessagesPlaceholder:
    def __init__(self, variable_name: str):
        self.variable_name = variable_name

    def format(self, **kwargs):
        messages = kwargs[self.variable_name]  # 期望是 list[ChatMessage]
        return messages  # 返回多条消息，而非一条

class ChatPromptTemplate:
    def invoke(self, input, config=None):
        variables = {**self.partial_variables, **input}
        result_lines = []
        for msg in self.messages:
            if isinstance(msg, MessagesPlaceholder):
                # 展开占位符为多条消息
                for m in msg.format(**variables):
                    result_lines.append(str(m))
            else:
                result_lines.append(str(msg.format(**variables)))
        return "\n".join(result_lines)
```

</details>

<details>
<summary>练习 3：实现模板验证</summary>

**题目**：在 `invoke` 前验证所有 `input_variables` 都已提供（在 `partial_variables` 或 `input` 中）。

**参考答案**：

```python
def invoke(self, input, config=None):
    provided = set(self.partial_variables.keys()) | set(input.keys())
    required = set(self.input_variables)
    missing = required - provided
    if missing:
        raise ValueError(f"缺少变量: {missing}")
    variables = {**self.partial_variables, **input}
    return self.template.format(**variables)
```

</details>

---

## 七、最佳实践

### 7.1 模板设计原则

1. **单一职责**：一个模板只做一件事。不要写 `"翻译或总结: {text}"`，而是分成 `translate_prompt` 和 `summarize_prompt`；
2. **变量名自明**：用 `{question}` 而非 `{q}`，用 `{target_language}` 而非 `{lang}`。变量名是模板的"文档"；
3. **避免魔法字符串**：模板字符串提取为常量或配置文件，不要散落在函数内部；
4. **保持模板简单**：如果模板需要条件/循环，考虑用 Python 预处理。模板只做插值，逻辑留在代码里。

### 7.2 变量命名规范

| 推荐 | 不推荐 | 原因 |
|------|--------|------|
| `{question}` | `{q}` | 完整词更易读 |
| `{target_language}` | `{lang}` | 消歧义 |
| `{user_input}` | `{input}` | `input` 是 Python 内建 |
| `{num_examples}` | `{n}` | 语义明确 |
| `{document_content}` | `{doc}` | 完整词 |

### 7.3 复杂度控制

当模板变量超过 5 个，考虑拆分：

```python
# 不推荐：一个模板 7 个变量
prompt = PromptTemplate("{a}{b}{c}{d}{e}{f}{g}")

# 推荐：拆分为多个小模板，分阶段组合
base = PromptTemplate("{a}{b}{c}").partial(a=..., b=...)
detail = PromptTemplate("{d}{e}{f}{g}")
# 用 Python 代码拼接两者的输出
```

### 7.4 partial 的使用时机

- **配置时已知**的变量用 `partial`（如输出格式、角色设定）；
- **运行时才知道**的变量用 `invoke` 传入（如用户问题）；
- **不要**用 `partial` 传运行时变量——那会让模板带有状态，破坏不可变性。

```python
# 不推荐：用 partial 传运行时变量
prompt = base.partial(question=user_input)  # question 是运行时的
prompt.invoke({})

# 推荐：直接 invoke
base.invoke({"question": user_input})
```

### 7.5 ChatPromptTemplate 的角色使用

- **system**：设定角色、能力、约束（如"你是翻译，只输出译文"）；
- **human**：用户输入；
- **ai**：模型回复，用于 few-shot 示例或多轮对话历史；
- **不要**在 system 消息里放用户输入——那会让模型混淆输入来源。

### 7.6 测试模板

模板应该被单元测试覆盖：

```python
def test_translate_prompt():
    prompt = PromptTemplate("翻译为{language}: {text}")
    assert prompt.invoke({"language": "英文", "text": "你好"}) == "翻译为英文: 你好"

def test_chat_prompt_variables():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是{role}"),
        ("human", "{question}"),
    ])
    assert set(prompt.input_variables) == {"role", "question"}
```

测试要点：变量提取正确、格式化结果符合预期、partial 不影响原模板。

### 7.7 模板与可观测性

在生产中，记录每次 `invoke` 的输入和输出：

```python
def invoke_with_logging(prompt, variables):
    result = prompt.invoke(variables)
    logger.info({
        "template": prompt.template,
        "input": variables,
        "output": result,
    })
    return result
```

这让你能看到"哪个模板 + 哪些变量 → 哪个提示词"，便于调试和优化。LangSmith 等工具提供了更完善的版本管理和 A/B 测试能力。

---

## 八、总结

`PromptTemplate` 和 `ChatPromptTemplate` 是 LLM 应用的"接口契约层"。它们把"模板 + 变量 → 提示词"这一关键环节封装为 `Runnable[dict, str]`，使得提示词构造能够无缝接入 LCEL 管道。

核心要点回顾：

1. **模板即 Runnable**：`Runnable[dict, str]` 的类型签名让模板能直接用 `|` 串联进管道，这是 LCEL 类型安全的根基；
2. **自动提取变量**：`string.Formatter.parse()` 让模板自己声明所需变量，避免手动维护变量列表；
3. **partial 不可变**：返回新实例而非修改 self，保证线程安全和可推理性；
4. **dict 输入**：结构化的变量字典比位置参数更安全、更可读；
5. **两种模板分工**：`PromptTemplate` 处理单条文本，`ChatPromptTemplate` 处理多角色消息，两者输出都是 `str`，下游无需区分；
6. **教学版取舍**：用 `str.format` 替代 jinja2，用字符串约定替代 `BaseMessage` 对象，简化了类型系统但牺牲了部分类型安全。

理解了这两个类，你就理解了 LCEL 管道的"入口"——所有 LLM 应用的起点都是把结构化变量格式化为提示词文本。下一章我们将看到管道的"中段"——`BaseLLM` 如何抽象不同的模型。

---

/// note | 下一步
阅读 [2.2 LLM 封装](02_llms.md) 了解如何抽象不同的模型，或跳到 [3.1 LCEL 详解](03_lcel.md) 深入管道机制。
///
