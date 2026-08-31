# 输出解析器

> 将 LLM 的自由文本结构化——Str / List / Json / Pydantic 四种解析器的设计、源码与应用。

---

## 一、设计动机

### 1.1 问题：LLM 输出是非结构化文本

大语言模型（LLM）的本质是一个**文本到文本**的函数：

```
LLM: str → str
```

无论你问它什么，它返回的都是一段字符串。然而，真实应用中我们几乎从不直接消费这段字符串——我们需要的是**结构化数据**：

```python
# 场景 1：需要一个列表
llm.invoke("列出三种水果")
# → "苹果, 香蕉, 橙子"           ← 字符串
# 但应用需要: ["苹果", "香蕉", "橙子"]  ← 列表

# 场景 2：需要一个对象
llm.invoke("描述一个叫小明的人，25岁")
# → "小明今年25岁"               ← 字符串
# 但应用需要: Person(name="小明", age=25)  ← 对象

# 场景 3：需要一个决策
llm.invoke("这句话是正面还是负面？'这部电影太棒了'")
# → "正面"                       ← 字符串
# 但应用需要: "positive" 或 Sentiment.POSITIVE  ← 枚举
```

如果每次调用 LLM 后都要手写正则、字符串切分、`json.loads`，代码会变得：

- **重复**：每个调用点都写一遍解析逻辑
- **脆弱**：LLM 输出格式稍有变化就崩溃
- **不可组合**：解析逻辑无法和 LLM 调用无缝串联

### 1.2 解决方案：OutputParser

`OutputParser`（输出解析器）将"LLM 的文本输出 → 结构化数据"这一步**封装为可复用、可组合的组件**：

```python
from mini_langchain.schema import CommaSeparatedListOutputParser

chain = prompt | llm | CommaSeparatedListOutputParser()
result = chain.invoke({"topic": "水果"})
# result = ["苹果", "香蕉", "橙子"]  ← 自动解析
```

关键设计决策：**解析器也是 `Runnable`**。这意味着：

1. 解析器可以用 `|` 管道与 prompt、llm 无缝连接
2. 解析器有统一的 `invoke` 接口，可以独立测试
3. 解析器可以出现在管道的任意位置，甚至多次出现

### 1.3 双重职责：解析 + 格式指导

一个完整的输出解析器有**两个职责**：

| 职责 | 方法 | 作用 |
|------|------|------|
| 解析 | `parse(text)` | 将 LLM 输出的文本转为结构化数据 |
| 格式指导 | `get_format_instructions()` | 生成一段文本，告诉 LLM 应该按什么格式输出 |

第二个职责常被忽视，但它至关重要。如果你不告诉 LLM "请输出 JSON"，它可能返回：

```
好的，这是一个 JSON：
```json
{"name": "小明", "age": 25}
```
希望对你有帮助！
```

而不是干净的 JSON。`get_format_instructions()` 让你把格式要求**嵌入提示词**：

```python
parser = PydanticOutputParser(pydantic_object=Person)

prompt = PromptTemplate(
    template="描述一个人。\n{format_instructions}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)
# 提示词变成：
# "描述一个人。
#  请以 JSON 格式输出，包含以下字段:
#    - name: string
#    - age: integer
#  示例: {"name": "<值>", "age": "<值>"}"
```

这样 LLM 就知道要输出符合 schema 的 JSON，解析器的 `parse` 才能正确工作。**两个职责形成闭环**：格式指导 → LLM 输出合规文本 → 解析器解析。

### 1.4 为什么不用 function calling / tools？

现代 LLM（如 OpenAI 的 function calling）可以直接返回结构化输出，为什么还需要 OutputParser？

| 方案 | 优点 | 缺点 |
|------|------|------|
| Function calling | 原生支持，可靠 | 绑定特定 API，非所有模型支持 |
| OutputParser | 模型无关，通用 | 依赖提示词工程，可能失败 |
| 两者结合 | 最可靠 | 实现复杂 |

OutputParser 的价值在于**模型无关**——同一套解析器可以用于 FakeLLM、OpenAI、Anthropic、本地模型。教学项目中我们用 FakeLLM 演示，解析器逻辑完全一致。

### 1.5 历史背景

在 LangChain 早期（2022 年），输出解析器是**唯一**的结构化输出方案。直到 2023 年 OpenAI 推出 function calling，才有了原生结构化输出的替代方案。但 OutputParser 至今仍是 LangChain 的核心组件，因为：

1. 它是模型无关的
2. 它可以处理 LLM 的各种"不规范"输出（代码块包裹、前后多余文本等）
3. 它与 LCEL 管道天然集成

---

## 二、架构设计

### 2.1 类层次图

```mermaid
classDiagram
    class Runnable~Input, Output~ {
        +invoke(input, config) Output
        +ainvoke(input, config) Output
        +__or__(other) Runnable
    }

    class BaseOutputParser~T~ {
        +parse(text) T
        +invoke(input, config) T
        +get_format_instructions() str
    }

    class StrOutputParser {
        +parse(text) str
    }

    class CommaSeparatedListOutputParser {
        +parse(text) list~str~
        +get_format_instructions() str
    }

    class JsonOutputParser~T~ {
        +parse(text) dict
        -_extract_json(text) str
        +get_format_instructions() str
    }

    class PydanticOutputParser {
        -pydantic_object: type~BaseModel~
        +parse(text) BaseModel
        +get_format_instructions() str
    }

    Runnable <|-- BaseOutputParser
    BaseOutputParser <|-- StrOutputParser
    BaseOutputParser <|-- CommaSeparatedListOutputParser
    BaseOutputParser <|-- JsonOutputParser
    BaseOutputParser <|-- PydanticOutputParser
```

### 2.2 四种解析器对比表

| 解析器 | 输入 | 输出 | `get_format_instructions` | 典型用途 | 复杂度 |
|--------|------|------|:---:|------|:---:|
| `StrOutputParser` | `str` | `str` | `""`（空） | 原样返回，显式标注"不解析" | ★ |
| `CommaSeparatedListOutputParser` | `str` | `list[str]` | `"请返回逗号分隔列表"` | 列表生成（标签、关键词、选项） | ★★ |
| `JsonOutputParser` | `str` | `dict[str, Any]` | `"请以 JSON 格式输出"` | 任意结构化数据 | ★★★ |
| `PydanticOutputParser` | `str` | `BaseModel` 实例 | 从 schema 自动生成 | 类型安全的结构化数据 | ★★★★ |

### 2.3 UML 时序图：`chain.invoke()` 的执行流程

以 `prompt | llm | PydanticOutputParser(Person)` 为例：

```mermaid
sequenceDiagram
    participant U as 用户
    participant S as RunnableSequence
    participant P as PromptTemplate
    participant L as LLM
    participant O as PydanticOutputParser

    U->>S: invoke({"topic": "小明"})
    S->>P: invoke({"topic": "小明"})
    P-->>S: "描述小明..."
    S->>L: invoke("描述小明...")
    L-->>S: '{"name": "小明", "age": 25}'
    S->>O: invoke('{"name": "小明", "age": 25}')
    O->>O: _extract_json(text)
    O->>O: json.loads(json_str)
    O->>O: Person.model_validate(data)
    O-->>S: Person(name="小明", age=25)
    S-->>U: Person(name="小明", age=25)
```

### 2.4 核心设计原则

1. **单一职责**：每个解析器只负责一种解析逻辑
2. **开闭原则**：新增解析器只需继承 `BaseOutputParser`，无需修改现有代码
3. **里氏替换**：所有解析器都遵守 `Runnable[str, T]` 契约，可互相替换
4. **依赖倒置**：管道依赖 `Runnable` 抽象，不依赖具体解析器

### 2.5 泛型设计

`BaseOutputParser` 使用泛型 `T` 表示输出类型：

```python
class BaseOutputParser(Runnable[str, T], Generic[T]):
    def parse(self, text: str) -> T: ...
```

这让类型检查器能推断出管道的输出类型：

```python
chain: Runnable[dict, list[str]] = prompt | llm | CommaSeparatedListOutputParser()
# 类型检查器知道 chain.invoke() 返回 list[str]
```

---

## 三、关键源码解析

### 3.1 BaseOutputParser —— 基类

```python
T = TypeVar("T")


class BaseOutputParser(Runnable[str, T], Generic[T]):
    """输出解析器基类。

    继承 ``Runnable[str, T]``，输入是字符串，输出是泛型 ``T``。
    子类只需实现 :meth:`parse` 方法。
    """

    def parse(self, text: str) -> T:
        """将文本解析为目标类型。子类必须实现。"""
        raise NotImplementedError(f"{type(self).__name__} 未实现 parse 方法")

    def invoke(self, input: str, config: RunnableConfig | None = None) -> T:
        """Runnable 接口：直接调用 parse。"""
        return self.parse(input)

    def get_format_instructions(self) -> str:
        """返回格式说明字符串，用于嵌入提示词。

        例如 ``"请以 JSON 格式输出，包含 name 和 age 字段"``。
        不需要格式说明的解析器返回空字符串。
        """
        return ""
```

**逐行解析**：

- **`Runnable[str, T]`**：继承 Runnable，固定输入类型为 `str`（LLM 输出），输出类型为泛型 `T`
- **`Generic[T]`**：声明这是泛型类，子类通过 `BaseOutputParser[list[str]]` 指定具体 T
- **`parse`**：抽象方法，子类必须实现。基类抛出 `NotImplementedError`
- **`invoke`**：Runnable 接口实现，直接委托给 `parse`。这是**适配器模式**——把 `parse` 接口适配为 `invoke` 接口
- **`get_format_instructions`**：默认返回空字符串，表示"不需要格式指导"。需要格式指导的子类重写此方法

**为什么 `invoke` 不做更多事？**

因为解析器的逻辑很简单：拿到文本，返回结构化数据。复杂度在 `parse` 里。`invoke` 只是让解析器能接入 Runnable 管道。这种"薄适配层"是优秀设计的标志。

### 3.2 StrOutputParser —— 恒等解析器

```python
class StrOutputParser(BaseOutputParser[str]):
    """最简单的解析器：原样返回字符串。

    虽然看起来"什么都没做"，但它的价值在于：
    在管道中显式标注"这一步不解析"::

        chain = prompt | llm | StrOutputParser()
    """

    def parse(self, text: str) -> str:
        return text

    def __repr__(self) -> str:
        return "StrOutputParser()"
```

**为什么需要一个"什么都不做"的解析器？**

这是**空对象模式**（Null Object Pattern）的体现。没有它，你面临两个选择：

```python
# 选项 A：不写解析器
chain = prompt | llm
# 问题：chain 的输出是 str，但读者不确定"是故意不解析还是忘了"

# 选项 B：用 StrOutputParser 显式标注
chain = prompt | llm | StrOutputParser()
# 好处：明确表达"我考虑过解析，这里就是需要字符串"
```

此外，`StrOutputParser` 是其他解析器的**基线**。教学上，先理解"不解析"的解析器，再理解"真解析"的解析器，认知曲线更平缓。

### 3.3 CommaSeparatedListOutputParser —— 列表解析器

```python
class CommaSeparatedListOutputParser(BaseOutputParser[list[str]]):
    """逗号分隔列表解析器。

    将 ``"a, b, c"`` 解析为 ``["a", "b", "c"]``。

    用法::

        parser = CommaSeparatedListOutputParser()
        parser.parse("苹果, 香蕉, 橘子")
        # ["苹果", "香蕉", "橘子"]
    """

    def parse(self, text: str) -> list[str]:
        return [item.strip() for item in text.split(",") if item.strip()]

    def get_format_instructions(self) -> str:
        return "请返回一个逗号分隔的列表，例如: '苹果, 香蕉, 橘子'"

    def __repr__(self) -> str:
        return "CommaSeparatedListOutputParser()"
```

**逐行解析 `parse`**：

```python
[item.strip() for item in text.split(",") if item.strip()]
```

这一行做了四件事：

1. `text.split(",")` —— 按逗号切分，得到 `["苹果", " 香蕉", " 橘子"]`
2. `item.strip()` —— 去除每项首尾空格，得到 `["苹果", "香蕉", "橘子"]`
3. `if item.strip()` —— 过滤空字符串（处理 `"a,,b"` 这种情况）
4. 列表推导式 —— 组合以上步骤

**边界情况处理**：

| 输入 | 输出 | 说明 |
|------|------|------|
| `"a, b, c"` | `["a", "b", "c"]` | 正常 |
| `"a,b,c"` | `["a", "b", "c"]` | 无空格 |
| `"a, , b"` | `["a", "b"]` | 过滤空项 |
| `""` | `[]` | 空字符串 |
| `"单个"` | `["单个"]` | 无逗号 |

**局限性**：

- 不支持 `"a, b\n c, d"`（换行分隔）
- 不支持 `"a; b; c"`（分号分隔）
- 不支持带逗号的内容（如 `"你好,世界, 1,2,3"` 会被切成 6 段）

官方 LangChain 的 `ListOutputParser` 支持自定义分隔符，教学版简化了。

### 3.4 JsonOutputParser —— JSON 解析器

```python
class JsonOutputParser(BaseOutputParser[dict[str, Any]], Generic[T]):
    """JSON 解析器：将文本解析为 Python 字典。

    能处理 LLM 常见的不规范输出：
    - JSON 被 markdown 代码块包裹 (```json ... ```)
    - JSON 前后有多余文本

    用法::

        parser = JsonOutputParser()
        parser.parse('```json\\n{"name": "猫", "age": 3}\\n```')
        # {"name": "猫", "age": 3}
    """

    def parse(self, text: str) -> dict[str, Any]:
        cleaned = self._extract_json(text)
        return json.loads(cleaned)

    @staticmethod
    def _extract_json(text: str) -> str:
        """从文本中提取 JSON 字符串。

        处理三种常见情况:
        1. 纯 JSON: ``{"a": 1}``
        2. 代码块包裹: `` ```json\\n{"a": 1}\\n``` ``
        3. 混杂文本: ``结果如下: {"a": 1} 完成``
        """
        # 情况 2: markdown 代码块
        code_block_pattern = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)
        match = code_block_pattern.search(text)
        if match:
            return match.group(1).strip()

        # 情况 3: 从文本中提取最外层 { ... }
        brace_pattern = re.compile(r"\{.*\}", re.DOTALL)
        match = brace_pattern.search(text)
        if match:
            return match.group(0).strip()

        # 情况 1: 假定是纯 JSON
        return text.strip()

    def get_format_instructions(self) -> str:
        return "请以 JSON 格式输出结果。"

    def __repr__(self) -> str:
        return "JsonOutputParser()"
```

**核心方法 `_extract_json` 的三段式策略**：

LLM 输出的 JSON 常常不"干净"。`_extract_json` 按优先级尝试三种提取方式：

**策略 1：markdown 代码块**

```python
code_block_pattern = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)
```

匹配 `` ```json ... ``` `` 或 `` ``` ... ``` ``。`re.DOTALL` 让 `.` 匹配换行符。

```python
# 输入
text = '好的，结果如下：\n```json\n{"name": "猫", "age": 3}\n```\n希望有帮助！'
# 提取后
'{"name": "猫", "age": 3}'
```

**策略 2：花括号包围**

```python
brace_pattern = re.compile(r"\{.*\}", re.DOTALL)
```

当没有代码块时，尝试提取最外层 `{ ... }`。

```python
# 输入
text = '结果如下: {"name": "猫", "age": 3} 完成'
# 提取后
'{"name": "猫", "age": 3}'
```

**策略 3：假定纯 JSON**

如果前两种都不匹配，假定整个文本就是 JSON（可能前后有空格）。

```python
# 输入
text = '  {"name": "猫", "age": 3}  '
# 提取后
'{"name": "猫", "age": 3}'
```

**为什么按这个顺序？**

代码块是最明确的信号——LLM 显式标注了"这是 JSON"。花括号次之。最后才假定纯 JSON，因为这是最不确定的情况（文本可能根本不是 JSON）。

**局限性**：

- `brace_pattern` 用贪婪匹配 `\{.*\}`，如果有多个 JSON 对象会出错
- 不支持 JSON 数组 `[1, 2, 3]`（只找花括号）
- 不支持嵌套代码块

官方 LangChain 有更完善的 `PartialJsonParser` 处理流式 JSON 和各种边界情况。

### 3.5 PydanticOutputParser —— 类型安全解析器

```python
class PydanticOutputParser(BaseOutputParser[BaseModel]):
    """Pydantic 模型解析器：将文本解析为 Pydantic 模型实例。

    用法::

        from pydantic import BaseModel

        class Person(BaseModel):
            name: str
            age: int

        parser = PydanticOutputParser(pydantic_object=Person)
        result = parser.parse('{"name": "小明", "age": 18}')
        # Person(name="小明", age=18)

    格式说明会自动从 Pydantic 模型的 JSON Schema 生成，
    嵌入提示词中指导 LLM 输出正确格式。
    """

    def __init__(self, pydantic_object: type[BaseModel]) -> None:
        self.pydantic_object = pydantic_object

    def parse(self, text: str) -> BaseModel:
        json_str = JsonOutputParser._extract_json(text)
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"无法将 LLM 输出解析为 JSON: {e}\n原始文本: {text}") from e

        try:
            return self.pydantic_object.model_validate(data)
        except ValidationError as e:
            raise ValueError(f"JSON 数据不符合 {self.pydantic_object.__name__} 模型: {e}") from e

    def get_format_instructions(self) -> str:
        """从 Pydantic 模型生成格式说明。"""
        schema = self.pydantic_object.model_json_schema()
        properties = schema.get("properties", {})
        fields_desc = "\n".join(
            f"  - {name}: {info.get('type', 'any')}" for name, info in properties.items()
        )
        return (
            f"请以 JSON 格式输出，包含以下字段:\n{fields_desc}\n"
            f"示例: {json.dumps(dict.fromkeys(properties, '<值>'), ensure_ascii=False)}"
        )

    def __repr__(self) -> str:
        return f"PydanticOutputParser({self.pydantic_object.__name__})"
```

**`parse` 方法的两阶段解析**：

```python
# 阶段 1：文本 → dict
json_str = JsonOutputParser._extract_json(text)  # 复用 JsonOutputParser 的提取逻辑
data = json.loads(json_str)                       # JSON 字符串 → dict

# 阶段 2：dict → Pydantic 实例
return self.pydantic_object.model_validate(data)  # dict → Person(...)
```

**复用 `JsonOutputParser._extract_json`**：这是**代码复用**的体现。`PydanticOutputParser` 不重新实现 JSON 提取，而是复用 `JsonOutputParser` 的静态方法。

**两层错误处理**：

```python
try:
    data = json.loads(json_str)
except json.JSONDecodeError as e:
    raise ValueError(f"无法将 LLM 输出解析为 JSON: {e}\n原始文本: {text}") from e

try:
    return self.pydantic_object.model_validate(data)
except ValidationError as e:
    raise ValueError(f"JSON 数据不符合 {self.pydantic_object.__name__} 模型: {e}") from e
```

- 第一层：JSON 解析失败（文本不是合法 JSON）
- 第二层：Schema 验证失败（JSON 合法但不符合同模型定义）

两层都包装为 `ValueError` 并附带原始文本，方便调试。

**`get_format_instructions` 的自动生成**：

```python
schema = self.pydantic_object.model_json_schema()
```

Pydantic 的 `model_json_schema()` 自动生成 JSON Schema：

```python
class Person(BaseModel):
    name: str
    age: int

Person.model_json_schema()
# {
#     "properties": {
#         "name": {"type": "string", "title": "Name"},
#         "age": {"type": "integer", "title": "Age"}
#     },
#     "required": ["name", "age"],
#     "title": "Person",
#     "type": "object"
# }
```

然后格式化为人类可读的指令：

```
请以 JSON 格式输出，包含以下字段:
  - name: string
  - age: integer
示例: {"name": "<值>", "age": "<值>"}
```

**这是"schema-driven prompting"的雏形**——从数据模型自动生成提示词，而非手写。官方 LangChain 的 `PydanticOutputParser` 做得更完善，包括嵌套模型、枚举、描述等。

---

## 四、实际应用场景

### 场景 1：文本分类（StrOutputParser）

最简单的场景——只需要 LLM 的文本输出，不做结构化解析。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import StrOutputParser

prompt = PromptTemplate("判断以下文本的情感倾向（正面/负面/中性）：\n{text}")
llm = FakeLLM(response_func=lambda p: "正面" if "好" in p else "负面")

chain = prompt | llm | StrOutputParser()

result = chain.invoke({"text": "这部电影太好了"})
print(result)  # "正面"

result = chain.invoke({"text": "服务很差"})
print(result)  # "负面"
```

**何时用 `StrOutputParser`**：

- LLM 输出就是最终结果，不需要后续处理
- 在管道末尾显式标注"输出是字符串"
- 作为其他解析器的对比基准

### 场景 2：关键词提取（CommaSeparatedListOutputParser）

提取文本中的关键词列表。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import CommaSeparatedListOutputParser

parser = CommaSeparatedListOutputParser()
prompt = PromptTemplate(
    "从以下文本提取关键词，{format_instructions}\n文本：{text}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# FakeLLM 模拟返回逗号分隔的关键词
llm = FakeLLM(response_func=lambda p: "人工智能, 机器学习, 深度学习")

chain = prompt | llm | parser

keywords = chain.invoke({"text": "人工智能和机器学习是深度学习的基础"})
print(keywords)      # ["人工智能", "机器学习", "深度学习"]
print(type(keywords))  # <class 'list'>
```

**完整流程**：

1. `prompt.invoke({"text": "..."})` → 生成提示词，包含格式指令
2. `llm.invoke(prompt_text)` → LLM 返回 `"人工智能, 机器学习, 深度学习"`
3. `parser.invoke(llm_output)` → 解析为 `["人工智能", "机器学习", "深度学习"]`

### 场景 3：信息抽取（JsonOutputParser）

从非结构化文本中抽取结构化信息。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import JsonOutputParser

parser = JsonOutputParser()
prompt = PromptTemplate(
    "从以下产品评论中提取信息（产品名、评分、优缺点）。\n{format_instructions}\n评论：{review}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# 模拟 LLM 返回 JSON（可能被代码块包裹）
llm = FakeLLM(response_func=lambda p: '''```json
{"product": "iPhone 15", "rating": 4, "pros": ["拍照好", "速度快"], "cons": ["价格贵"]}
```''')

chain = prompt | llm | parser

info = chain.invoke({"review": "iPhone 15 拍照很好，速度也快，就是太贵了，给4星"})
print(info)
# {'product': 'iPhone 15', 'rating': 4, 'pros': ['拍照好', '速度快'], 'cons': ['价格贵']}
print(info["product"])  # 'iPhone 15'
print(info["rating"])   # 4
```

**`JsonOutputParser` 自动处理了代码块包裹**——这是它的核心价值。如果用 `json.loads` 直接解析，会因为 ```` ```json ```` 包裹而失败。

### 场景 4：类型安全的数据抽取（PydanticOutputParser）

需要类型保证时，用 Pydantic 模型。

```python
from pydantic import BaseModel, Field
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import PydanticOutputParser


class Person(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    occupation: str = Field(description="职业")


parser = PydanticOutputParser(pydantic_object=Person)
prompt = PromptTemplate(
    "从文本中提取人物信息。\n{format_instructions}\n文本：{text}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

print(parser.get_format_instructions())
# 请以 JSON 格式输出，包含以下字段:
#   - name: string
#   - age: integer
#   - occupation: string
# 示例: {"name": "<值>", "age": "<值>", "occupation": "<值>"}

llm = FakeLLM(response_func=lambda p: '{"name": "小明", "age": 25, "occupation": "工程师"}')

chain = prompt | llm | parser

person = chain.invoke({"text": "小明，25岁，是一名工程师"})
print(person)
# Person(name='小明', age=25, occupation='工程师')
print(person.name)       # '小明'
print(person.age + 1)    # 26 ← age 是 int，可以直接运算
```

**Pydantic 的类型保证**：

```python
# 如果 LLM 返回的 age 是字符串
llm = FakeLLM(response_func=lambda p: '{"name": "小明", "age": "25", "occupation": "工程师"}')
# Pydantic 会自动将 "25" 转为 int 25

# 如果 age 无法转为 int
llm = FakeLLM(response_func=lambda p: '{"name": "小明", "age": "不知道", "occupation": "工程师"}')
# 抛出 ValueError: JSON 数据不符合 Person 模型
```

### 场景 5：多步骤管道中的解析器组合

解析器可以出现在管道的**中间**，而非只在末尾。

```python
from mini_langchain.prompts import PromptTemplate
from mini_langchain.llms import FakeLLM
from mini_langchain.schema import (
    JsonOutputParser,
    CommaSeparatedListOutputParser,
    RunnableLambda,
)

# 场景：LLM 生成 JSON 配置 → 解析为 dict → 提取其中的 tags 字段 → 再用 LLM 扩展每个 tag

json_parser = JsonOutputParser()
list_parser = CommaSeparatedListOutputParser()

prompt1 = PromptTemplate("生成一个包含 title 和 tags 的配置：{topic}")
llm1 = FakeLLM(response_func=lambda p: '{"title": "AI配置", "tags": "AI,ML,DL"}')

# 从 JSON 中提取 tags 字段（返回字符串）
extract_tags = RunnableLambda(lambda data: data["tags"])

# 用第二个 LLM 扩展每个 tag
prompt2 = PromptTemplate("为以下标签生成描述：{tags}")
llm2 = FakeLLM(response_func=lambda p: f"描述: {p}")

chain = prompt1 | llm1 | json_parser | extract_tags | list_parser | prompt2 | llm2

result = chain.invoke({"topic": "人工智能"})
print(result)
# "描述: 为以下标签生成描述：AI,ML,DL"
```

**管道中解析器的作用**：

```
prompt1 → llm1 → json_parser → extract_tags → list_parser → prompt2 → llm2
                   ↑                              ↑
              JSON → dict                  str → list[str]
```

解析器在中间将数据从一种结构转为另一种，让后续步骤能以正确格式接收。

### 场景 6：错误处理与重试

LLM 输出不可控，解析可能失败。实际应用需要错误处理。

```python
from mini_langchain.schema import PydanticOutputParser, JsonOutputParser
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


parser = PydanticOutputParser(pydantic_object=Person)

# 情况 1：LLM 返回的不是 JSON
try:
    parser.parse("小明今年25岁")
except ValueError as e:
    print(f"解析失败: {e}")
    # 解析失败: 无法将 LLM 输出解析为 JSON: ...

# 情况 2：JSON 不符合 schema
try:
    parser.parse('{"name": "小明"}')  # 缺少 age
except ValueError as e:
    print(f"验证失败: {e}")
    # 验证失败: JSON 数据不符合 Person 模型: ...

# 情况 3：类型不匹配
try:
    parser.parse('{"name": "小明", "age": "不是数字"}')
except ValueError as e:
    print(f"类型错误: {e}")
```

**生产环境的重试模式**（教学版未实现，但可手动实现）：

```python
def parse_with_retry(parser, llm, prompt_text, max_retries=3):
    for attempt in range(max_retries):
        output = llm.invoke(prompt_text)
        try:
            return parser.parse(output)
        except ValueError as e:
            if attempt == max_retries - 1:
                raise
            # 在提示词中加入错误信息，让 LLM 修正
            prompt_text = f"上次的输出格式有误：{e}\n请重新输出。"
    raise RuntimeError("不应到达此处")
```

官方 LangChain 的 `parse_with_retry` 方法封装了这种模式。

### 场景 7：动态选择解析器

根据运行时条件选择不同的解析器。

```python
from mini_langchain.schema import (
    StrOutputParser,
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    RunnableLambda,
)


def select_parser(output_format: str):
    """根据目标格式选择解析器。"""
    parsers = {
        "text": StrOutputParser(),
        "list": CommaSeparatedListOutputParser(),
        "json": JsonOutputParser(),
    }
    return parsers.get(output_format, StrOutputParser())


# 根据用户需求动态构建管道
def build_chain(output_format: str):
    parser = select_parser(output_format)
    return prompt | llm | parser

# 用户 A 想要列表
chain_a = build_chain("list")
result_a = chain_a.invoke({"topic": "水果"})  # → ["苹果", "香蕉", "橙子"]

# 用户 B 想要 JSON
chain_b = build_chain("json")
result_b = chain_b.invoke({"topic": "人物"})  # → {"name": "...", "age": ...}
```

---

## 五、优势与局限

### 5.1 教学版 vs 官方版对比

/// comparison | 对比官方实现

| 维度 | 本教学版 | 官方 LangChain | 说明 |
|------|----------|----------------|------|
| 解析器数量 | 4 种 | 15+ 种 | 官方有 Enum/Datetime/Boolean/Dict/Fix 等 |
| 自动重试 | ❌ 不支持 | ✅ `parse_with_retry` | 解析失败时自动重试 |
| 流式解析 | ❌ 不支持 | ✅ `parse_partial` | 流式输出时部分解析 |
| 部分解析 | ❌ 不支持 | ✅ `PartialJsonParser` | 不完整 JSON 的渐进解析 |
| Pydantic v1/v2 | ✅ 仅 v2 | ✅ 双版本 | 教学版只支持 Pydantic v2 |
| 嵌套模型 | ⚠️ 基础支持 | ✅ 完整支持 | 教学版的 schema 生成较简单 |
| 自定义分隔符 | ❌ 固定逗号 | ✅ 可配置 | ListOutputParser |
| Fix 解析器 | ❌ 无 | ✅ `FixOutputParser` | 自动修复格式错误 |
| 输出修复 | ❌ 无 | ✅ `OutputFixingParser` | 用 LLM 修复格式 |

///

### 5.2 教学版的优势

1. **可读性**：每个解析器 < 50 行，核心逻辑一目了然
2. **可教学**：从恒等解析器到 Pydantic 解析器，复杂度渐进
3. **无依赖**：除 Pydantic 外无外部依赖
4. **可调试**：错误信息包含原始文本，方便定位问题

### 5.3 教学版的局限

1. **无重试**：解析失败就抛异常，生产环境需要手动包装
2. **无流式**：不支持流式输出场景
3. **JSON 提取不完善**：正则表达式可能误匹配
4. **格式指令简单**：不如官方版详细，LLM 可能不理解

### 5.4 何时用教学版 / 官方版

| 场景 | 推荐 |
|------|------|
| 学习 LCEL 原理 | 教学版 |
| 原型开发 | 教学版 |
| 生产环境 | 官方版 |
| 需要流式输出 | 官方版 |
| 需要高可靠性 | 官方版（含重试） |

---

## 六、延伸思考

### 6.1 涉及的设计模式

#### 策略模式

`BaseOutputParser` 定义接口，不同子类提供不同解析策略：

```python
# 同一个管道，换不同解析器（策略）
strategies = {
    "text": StrOutputParser(),
    "list": CommaSeparatedListOutputParser(),
    "json": JsonOutputParser(),
}

for name, parser in strategies.items():
    chain = prompt | llm | parser
    result = chain.invoke(input)
    # 同样的 LLM 输出，不同解析器产生不同结构
```

#### 模板方法模式

`BaseOutputParser.invoke` 是模板方法，调用 `parse` 这个"钩子"：

```python
class BaseOutputParser:
    def invoke(self, input, config=None):  # 模板方法
        return self.parse(input)            # 钩子，子类实现

    def parse(self, text):                  # 默认实现：抛异常
        raise NotImplementedError
```

#### 空对象模式

`StrOutputParser` 是空对象——提供"什么都不做"的默认行为，避免 `None` 检查。

#### 适配器模式

`BaseOutputParser.invoke` 把 `parse` 接口适配为 `Runnable.invoke` 接口：

```python
# parse 接口：text → T
# Runnable 接口：input → output
# invoke 把 parse 适配为 Runnable 接口
def invoke(self, input, config=None):
    return self.parse(input)  # input 就是 text
```

### 6.2 历史演进

```
2022 初  LangChain 首次发布，OutputParser 是唯一结构化方案
         ├── StrOutputParser
         ├── ListOutputParser
         ├── JsonOutputParser
         └── PydanticOutputParser (v1)

2023 中  OpenAI 推出 function calling，原生结构化输出
         OutputParser 的地位从"唯一方案"变为"通用方案"

2023 末  LangChain 引入 LCEL，OutputParser 成为 Runnable
         可以用 | 管道组合

2024 初  Pydantic v2 支持，OutputParser 重构
         官方推荐 function calling + Pydantic

2024 末  LangGraph 成为主流，结构化输出有更多选择
         但 OutputParser 仍是基础组件
```

### 6.3 与 function calling 的对比

```python
# 方式 1：OutputParser（提示词工程）
parser = PydanticOutputParser(pydantic_object=Person)
prompt = PromptTemplate("描述一个人。{format_instructions}", ...)
chain = prompt | llm | parser
result = chain.invoke({})  # Person 实例

# 方式 2：function calling（原生支持）
result = llm.invoke(
    "描述一个人",
    functions=[{
        "name": "create_person",
        "parameters": Person.model_json_schema()
    }]
)
# result 直接是结构化数据
```

| 维度 | OutputParser | Function Calling |
|------|:---:|:---:|
| 模型支持 | 通用 | 特定 API |
| 可靠性 | 中（依赖提示词） | 高（原生支持） |
| 灵活性 | 高 | 中 |
| 可组合性 | 高（LCEL） | 中 |

### 6.4 面试题

**Q1：为什么 `StrOutputParser` 存在？它什么都不做。**

A：它是**空对象模式**的体现。价值有三：

1. 在管道中显式标注"这一步不解析"（vs. 忘了写解析器）
2. 作为其他解析器的基线和对比基准
3. 让管道末尾总是有解析器，统一代码风格

**Q2：`JsonOutputParser._extract_json` 为什么按"代码块 → 花括号 → 纯 JSON"的顺序？**

A：按**信号明确度**排序。代码块是最明确的信号（LLM 显式标注"这是 JSON"），花括号次之，纯 JSON 最不确定。先尝试最明确的，失败才回退到次明确的。

**Q3：`PydanticOutputParser` 为什么复用 `JsonOutputParser._extract_json`？**

A：**DRY 原则**。Pydantic 解析器需要先从文本提取 JSON，这和 `JsonOutputParser` 的逻辑完全相同。复用静态方法避免代码重复。这也体现了"组合优于继承"——这里用组合（调用静态方法）而非继承（`PydanticOutputParser` 不继承 `JsonOutputParser`）。

**Q4：解析器为什么继承 `Runnable` 而不是独立接口？**

A：为了**可组合性**。继承 `Runnable` 让解析器能用 `|` 管道与 prompt、llm 无缝连接。如果解析器是独立接口，就需要适配层转换。继承 `Runnable` 让"解析"成为管道的一等公民。

**Q5：`get_format_instructions` 为什么是解析器的方法，而非独立函数？**

A：因为格式说明**依赖于解析器的具体实现**。`PydanticOutputParser` 的格式说明需要从 Pydantic schema 生成，`CommaSeparatedListOutputParser` 的格式说明是固定的。把格式说明绑定到解析器，保证两者一致——换解析器自动换格式说明。

### 6.5 练习题

**练习 1**：实现一个 `BooleanOutputParser`，将 "是/否"、"true/false"、"yes/no" 等解析为 `bool`。

```python
class BooleanOutputParser(BaseOutputParser[bool]):
    def parse(self, text: str) -> bool:
        text = text.strip().lower()
        if text in ("是", "true", "yes", "y", "1", "对"):
            return True
        if text in ("否", "false", "no", "n", "0", "错"):
            return False
        raise ValueError(f"无法解析为布尔值: {text}")

    def get_format_instructions(self) -> str:
        return "请回答'是'或'否'。"
```

**练习 2**：实现一个 `EnumOutputParser`，将文本解析为枚举值。

```python
from enum import Enum

class EnumOutputParser(BaseOutputParser[Enum]):
    def __init__(self, enum_class: type[Enum]):
        self.enum_class = enum_class

    def parse(self, text: str) -> Enum:
        text = text.strip()
        for member in self.enum_class:
            if member.name == text or member.value == text:
                return member
        raise ValueError(f"无法解析为 {self.enum_class.__name__}: {text}")

    def get_format_instructions(self) -> str:
        members = ", ".join(m.name for m in self.enum_class)
        return f"请输出以下之一: {members}"
```

**练习 3**：实现一个带重试的解析器包装器。

```python
class RetryOutputParser(BaseOutputParser):
    def __init__(self, parser: BaseOutputParser, llm, prompt, max_retries=3):
        self.parser = parser
        self.llm = llm
        self.prompt = prompt
        self.max_retries = max_retries

    def parse(self, text: str):
        for attempt in range(self.max_retries):
            try:
                return self.parser.parse(text)
            except ValueError as e:
                if attempt == self.max_retries - 1:
                    raise
                # 用 LLM 修复格式
                fix_prompt = f"以下输出格式有误：{e}\n原始：{text}\n请修正格式。"
                text = self.llm.invoke(fix_prompt)
```

**练习 4**：为什么 `CommaSeparatedListOutputParser.parse` 中有 `if item.strip()` 过滤？试说明去掉它会怎样。

A：为了过滤空项。如果输入是 `"a,,b"`，`split(",")` 得到 `["a", "", "b"]`。没有过滤会返回 `["a", "", "b"]`，包含空字符串，通常不是用户想要的。

**练习 5**：`PydanticOutputParser.get_format_instructions` 生成的指令中，`info.get('type', 'any')` 为什么有 `'any'` 默认值？

A：因为不是所有 Pydantic 字段都能映射到 JSON Schema 的 `type`。例如 `Any` 类型、复杂的嵌套模型、自定义类型等，schema 中可能没有 `type` 字段。用 `'any'` 作为默认值，至少给出一个占位说明。

---

## 七、最佳实践

### 7.1 何时用哪种解析器

```
需要结构化输出？
├── 否 → StrOutputParser（或不用解析器）
└── 是 → 需要类型安全？
    ├── 是 → PydanticOutputParser
    └── 否 → 输出是列表？
        ├── 是 → CommaSeparatedListOutputParser
        └── 否 → JsonOutputParser
```

| 需求 | 推荐解析器 | 理由 |
|------|-----------|------|
| 只需要文本 | `StrOutputParser` | 最简单，无开销 |
| 需要列表 | `CommaSeparatedListOutputParser` | 列表场景最自然 |
| 需要任意结构 | `JsonOutputParser` | 灵活，但无类型保证 |
| 需要类型安全 | `PydanticOutputParser` | 编译时类型检查 |
| 需要枚举 | 自定义 `EnumOutputParser` | 限制输出范围 |
| 需要布尔 | 自定义 `BooleanOutputParser` | 二分类场景 |

### 7.2 常见陷阱

#### 陷阱 1：忘记加格式指令

```python
# ❌ 错误：没有告诉 LLM 输出 JSON
parser = JsonOutputParser()
chain = prompt | llm | parser
# LLM 可能返回 "好的，结果是：..." 而非 JSON

# ✅ 正确：在提示词中加入格式指令
prompt = PromptTemplate(
    "做某事。{format_instructions}\n输入：{input}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)
```

#### 陷阱 2：Pydantic 模型过于复杂

```python
# ❌ 过于复杂的嵌套模型
class ComplexModel(BaseModel):
    a: NestedModel1
    b: list[NestedModel2]
    c: dict[str, NestedModel3]

# LLM 很难稳定输出符合复杂 schema 的 JSON
# 建议拆分为多个简单解析步骤
```

#### 陷阱 3：解析器复用问题

```python
# ❌ 解析器是有状态对象（PydanticOutputParser 持有 pydantic_object）
# 但在多线程中使用同一个解析器实例是安全的（只读属性）
parser = PydanticOutputParser(pydantic_object=Person)
# 多线程共享 parser 是 OK 的
```

#### 陷阱 4：错误信息丢失

```python
# ❌ 捕获异常后丢失原始信息
try:
    result = parser.parse(text)
except ValueError:
    pass  # 丢失了调试信息

# ✅ 保留原始文本和错误信息
try:
    result = parser.parse(text)
except ValueError as e:
    logger.error(f"解析失败: {e}\n原始文本: {text}")
    raise
```

### 7.3 调试技巧

#### 技巧 1：先测试解析器，再接入管道

```python
# 先独立测试解析器
parser = PydanticOutputParser(pydantic_object=Person)
test_output = '{"name": "小明", "age": 25}'
result = parser.parse(test_output)
assert result.name == "小明"

# 确认解析器工作正常后，再接入管道
chain = prompt | llm | parser
```

#### 技巧 2：打印中间结果

```python
from mini_langchain.schema import RunnableLambda

# 在管道中插入调试节点
debug = RunnableLambda(lambda x: (print(f"中间结果: {x}"), x)[1])
chain = prompt | llm | debug | parser
```

#### 技巧 3：检查格式指令

```python
parser = PydanticOutputParser(pydantic_object=Person)
print(parser.get_format_instructions())
# 检查生成的指令是否清晰、完整
# 如果指令不清晰，LLM 可能无法输出正确格式
```

#### 技巧 4：用 FakeLLM 测试

```python
from mini_langchain.llms import FakeLLM

# 用 FakeLLM 返回固定的"正确"输出，测试解析器
llm = FakeLLM(response_func=lambda p: '{"name": "测试", "age": 20}')
chain = prompt | llm | parser
result = chain.invoke({})  # 应该成功解析

# 再用 FakeLLM 返回"错误"输出，测试错误处理
llm_bad = FakeLLM(response_func=lambda p: "这不是 JSON")
chain_bad = prompt | llm_bad | parser
try:
    chain_bad.invoke({})
except ValueError as e:
    print(f"预期内的错误: {e}")
```

### 7.4 性能考虑

- `StrOutputParser`：零开销
- `CommaSeparatedListOutputParser`：字符串切分，微秒级
- `JsonOutputParser`：正则 + `json.loads`，微秒级
- `PydanticOutputParser`：正则 + `json.loads` + Pydantic 验证，毫秒级

解析器的开销远小于 LLM 调用（秒级），通常不需要优化。

---

## 八、总结

输出解析器是 LLM 应用从"玩具"到"工程"的关键一环。它解决的核心问题是：

> **LLM 输出是非结构化文本，而应用需要结构化数据。**

Mini-LangChain 实现了 4 种解析器，覆盖最常见场景：

| 解析器 | 一句话总结 |
|--------|-----------|
| `StrOutputParser` | 什么都不做，但显式标注"不解析" |
| `CommaSeparatedListOutputParser` | 逗号分隔文本 → 列表 |
| `JsonOutputParser` | 容错地提取 JSON → 字典 |
| `PydanticOutputParser` | JSON → 类型安全的 Pydantic 实例 |

核心设计决策：

1. **解析器是 Runnable**——可以用 `|` 管道组合
2. **双重职责**——`parse` 解析 + `get_format_instructions` 指导 LLM
3. **泛型输出**——`BaseOutputParser[T]` 让类型检查器推断输出类型
4. **容错提取**——`_extract_json` 处理 LLM 的不规范输出

理解了输出解析器，你就理解了 LLM 应用中"驯化非结构化输出"的核心模式。无论是用教学版还是官方版，无论是用 OutputParser 还是 function calling，这个模式都成立。

---

/// note | 下一步
阅读 [3.1 LCEL 详解](03_lcel.md) 了解解析器如何用 `|` 管道与 LLM 组合，或前往 [第二章 · 提示词](02_prompts.md)。
///

---

## 九、更多解析器应用场景

### 9.1 场景 8：多语言情感分析

结合 `EnumOutputParser` 实现多语言情感分类：

```python
from enum import Enum
from mini_langchain.schema import BaseOutputParser, PydanticOutputParser
from pydantic import BaseModel


class Sentiment(str, Enum):
    POSITIVE = "正面"
    NEGATIVE = "负面"
    NEUTRAL = "中性"


class SentimentResult(BaseModel):
    text: str
    sentiment: Sentiment
    confidence: float


class SentimentParser(BaseOutputParser[SentimentResult]):
    """情感分析结果解析器。"""

    def parse(self, text: str) -> SentimentResult:
        import json
        json_str = JsonOutputParser._extract_json(text)
        data = json.loads(json_str)
        # 将字符串转为枚举
        data["sentiment"] = Sentiment(data["sentiment"])
        return SentimentResult.model_validate(data)

    def get_format_instructions(self) -> str:
        return (
            "请以 JSON 格式输出，包含以下字段:\n"
            "  - text: string (原始文本)\n"
            "  - sentiment: '正面' | '负面' | '中性'\n"
            "  - confidence: float (0.0-1.0)\n"
            '示例: {"text": "...", "sentiment": "正面", "confidence": 0.95}'
        )


# 使用
parser = SentimentParser()
prompt = PromptTemplate(
    "分析以下文本的情感。\n{format_instructions}\n文本：{text}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)
llm = FakeLLM(response_func=lambda p: '{"text": "太好用了", "sentiment": "正面", "confidence": 0.9}')

chain = prompt | llm | parser
result = chain.invoke({"text": "太好用了"})
print(result.sentiment)  # Sentiment.POSITIVE
print(result.confidence)  # 0.9
```

### 9.2 场景 9：结构化数据提取流水线

从非结构化文档中提取多个实体：

```python
from pydantic import BaseModel, Field
from typing import Optional


class Entity(BaseModel):
    name: str = Field(description="实体名称")
    entity_type: str = Field(description="实体类型（人/组织/地点）")
    confidence: float = Field(description="置信度 0-1")


class ExtractionResult(BaseModel):
    entities: list[Entity] = Field(description="提取的实体列表")
    source_text: str = Field(description="源文本摘要")


parser = PydanticOutputParser(pydantic_object=ExtractionResult)

# LLM 返回嵌套 JSON
llm = FakeLLM(response_func=lambda p: '''{
    "entities": [
        {"name": "张三", "entity_type": "人", "confidence": 0.95},
        {"name": "华为", "entity_type": "组织", "confidence": 0.9},
        {"name": "深圳", "entity_type": "地点", "confidence": 0.85}
    ],
    "source_text": "张三在华为深圳工作"
}''')

chain = prompt | llm | parser
result = chain.invoke({"text": "张三在华为深圳工作"})

for entity in result.entities:
    print(f"{entity.name} ({entity.entity_type}): {entity.confidence}")
```

### 9.3 场景 10：代码生成与验证

解析 LLM 生成的代码并验证语法：

```python
import ast


class CodeParser(BaseOutputParser[dict]):
    """解析并验证 Python 代码。"""

    def parse(self, text: str) -> dict:
        # 提取代码块
        import re
        code_match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
        if not code_match:
            code_match = re.search(r"```\n(.*?)```", text, re.DOTALL)

        code = code_match.group(1) if code_match else text

        # 验证语法
        try:
            ast.parse(code)
            is_valid = True
            error = None
        except SyntaxError as e:
            is_valid = False
            error = str(e)

        return {
            "code": code,
            "is_valid": is_valid,
            "error": error,
        }

    def get_format_instructions(self) -> str:
        return "请用 ```python 代码块包裹 Python 代码。"
```

### 9.4 场景 11：表格数据解析

将 LLM 输出解析为表格结构：

```python
class TableParser(BaseOutputParser[list[dict]]):
    """将 Markdown 表格解析为字典列表。"""

    def parse(self, text: str) -> list[dict]:
        lines = text.strip().split("\n")
        # 找到表格行（以 | 开头）
        table_lines = [l for l in lines if l.strip().startswith("|")]

        if len(table_lines) < 2:
            raise ValueError("未找到有效表格")

        # 解析表头
        headers = [h.strip() for h in table_lines[0].split("|")[1:-1]]

        # 跳过分隔行（|---|---|）
        data_lines = table_lines[2:] if table_lines[1].contains("---") else table_lines[1:]

        rows = []
        for line in data_lines:
            values = [v.strip() for v in line.split("|")[1:-1]]
            rows.append(dict(zip(headers, values)))

        return rows

    def get_format_instructions(self) -> str:
        return "请以 Markdown 表格格式输出，例如:\n| 列1 | 列2 |\n|-----|-----|\n| 值1 | 值2 |"
```

### 9.5 场景 12：配置生成与验证

```python
from pydantic import BaseModel, Field, validator


class AppConfig(BaseModel):
    name: str = Field(description="应用名称")
    port: int = Field(description="端口号", ge=1, le=65535)
    debug: bool = Field(description="是否调试模式")
    database_url: str = Field(description="数据库连接字符串")

    @validator("database_url")
    def validate_db_url(cls, v):
        if not v.startswith(("postgresql://", "mysql://", "sqlite://")):
            raise ValueError("不支持的数据库类型")
        return v


parser = PydanticOutputParser(pydantic_object=AppConfig)

# LLM 生成的配置会自动验证端口范围和数据库 URL 格式
llm = FakeLLM(response_func=lambda p: '{"name": "myapp", "port": 8080, "debug": false, "database_url": "postgresql://localhost/mydb"}')

chain = prompt | llm | parser
config = chain.invoke({"requirements": "一个 Web 应用"})
# config 是经过验证的 AppConfig 实例
```

---

## 十、解析器与其他组件的组合

### 10.1 解析器 + Retriever

```python
from mini_langchain.schema import RunnableLambda, JsonOutputParser

# 场景：检索文档 → LLM 提取信息 → 解析为结构化
retriever = RunnableLambda(lambda q: "相关文档内容...")
prompt = PromptTemplate("基于以下文档回答问题。\n文档：{context}\n问题：{question}")
llm = FakeLLM(response_func=lambda p: '{"answer": "...", "source": "..."}')
parser = JsonOutputParser()

chain = (
    RunnableLambda(lambda q: {"context": retriever(q), "question": q})
    | prompt
    | llm
    | parser
)

result = chain.invoke("什么是回调系统？")
# {"answer": "...", "source": "..."}
```

### 10.2 解析器 + Memory

```python
from mini_langchain.schema import RunnableLambda

# 场景：将对话历史加入 prompt，解析 LLM 输出
memory = []

def add_memory(input):
    history = "\n".join(memory[-5:])  # 最近 5 轮
    return {"question": input, "history": history}

def save_to_memory(result):
    memory.append(f"Q: {result}")
    return result

prompt = PromptTemplate("历史：{history}\n问题：{question}")
llm = FakeLLM(response_func=lambda p: f"回答：{p}")
parser = StrOutputParser()

chain = (
    RunnableLambda(add_memory)
    | prompt
    | llm
    | parser
    | RunnableLambda(save_to_memory)
)

chain.invoke("你好")
chain.invoke("再见")
# memory 中保存了对话历史
```

### 10.3 多解析器级联

```python
# 场景：LLM 输出 JSON → 解析为 dict → 提取字段 → 解析为列表
from mini_langchain.schema import JsonOutputParser, CommaSeparatedListOutputParser

json_parser = JsonOutputParser()
list_parser = CommaSeparatedListOutputParser()

llm = FakeLLM(response_func=lambda p: '{"items": "a, b, c", "count": 3}')

chain = (
    prompt
    | llm
    | json_parser                                    # str → dict
    | RunnableLambda(lambda d: d["items"])           # dict → str
    | list_parser                                    # str → list[str]
)

result = chain.invoke({"topic": "测试"})
# ["a", "b", "c"]
```

### 10.4 解析器 + 回调系统

```python
from mini_langchain.schema import CallbackManager, BaseCallbackHandler


class ParserTraceHandler(BaseCallbackHandler):
    """追踪解析过程的回调。"""

    def on_chain_end(self, outputs, run_id, **kwargs):
        if hasattr(outputs, "__class__"):
            print(f"解析结果类型: {type(outputs).__name__}")


# 将回调注入含解析器的管道
manager = CallbackManager([ParserTraceHandler()])
chain = prompt | llm | parser
result = chain.invoke({"input": "数据"}, config={"callbacks": manager})
# 回调会打印解析结果的类型
```

---

## 十一、错误处理与重试策略深入

### 11.1 解析错误的分类

```python
# 错误类型 1：JSON 语法错误
try:
    parser.parse("这不是 JSON")
except json.JSONDecodeError as e:
    # 文本根本不是 JSON
    pass

# 错误类型 2：Schema 验证错误
try:
    parser.parse('{"name": "小明"}')  # 缺少 age 字段
except ValidationError as e:
    # JSON 合法但不符合模型
    pass

# 错误类型 3：类型转换错误
try:
    parser.parse('{"name": "小明", "age": "不是数字"}')
except ValidationError as e:
    # 类型不匹配
    pass

# 错误类型 4：提取失败
try:
    parser.parse("完全无法提取的内容")
except ValueError as e:
    # 正则匹配失败
    pass
```

### 11.2 重试策略详解

```python
def parse_with_retry(
    parser,
    llm,
    prompt_text,
    max_retries=3,
    retry_on_error=True,
):
    """带重试的解析，支持错误反馈。"""
    last_error = None

    for attempt in range(max_retries):
        try:
            output = llm.invoke(prompt_text)
            return parser.parse(output)
        except (ValueError, json.JSONDecodeError, ValidationError) as e:
            last_error = e
            if attempt == max_retries - 1:
                raise ValueError(
                    f"解析失败（重试 {max_retries} 次）:\n"
                    f"最后一次错误: {e}\n"
                    f"最后一次输出: {output}"
                ) from e

            if retry_on_error:
                # 将错误信息反馈给 LLM，让它修正
                prompt_text = (
                    f"你上次的输出格式有误，请修正。\n"
                    f"错误信息: {e}\n"
                    f"格式要求: {parser.get_format_instructions()}\n"
                    f"请重新输出。"
                )

    raise RuntimeError("不应到达此处")


# 使用
parser = PydanticOutputParser(pydantic_object=Person)
result = parse_with_retry(parser, llm, "描述一个人", max_retries=3)
```

### 11.3 优雅降级策略

```python
def parse_with_fallback(parser, text, fallback_value=None):
    """解析失败时返回默认值。"""
    try:
        return parser.parse(text)
    except (ValueError, json.JSONDecodeError, ValidationError) as e:
        import logging
        logging.warning(f"解析失败，使用降级值: {e}")
        return fallback_value


# 使用：解析失败时返回空字典而非抛异常
result = parse_with_fallback(JsonOutputParser(), llm_output, fallback_value={})
```

### 11.4 多解析器容错

```python
def parse_with_multi_strategy(text, parsers: list):
    """依次尝试多个解析器，第一个成功的胜出。"""
    errors = []
    for parser in parsers:
        try:
            return parser.parse(text)
        except Exception as e:
            errors.append((type(parser).__name__, str(e)))

    raise ValueError(
        f"所有解析器都失败:\n" +
        "\n".join(f"  {name}: {err}" for name, err in errors)
    )


# 使用：先尝试严格解析，失败则用宽松解析
result = parse_with_multi_strategy(text, [
    PydanticOutputParser(pydantic_object=Person),  # 严格
    JsonOutputParser(),                             # 宽松
])
```

---

## 十二、自定义解析器实现指南

### 12.1 实现步骤

实现一个自定义解析器的标准步骤：

1. **确定输出类型**：解析器输出什么类型？（`str`, `list`, `dict`, `BaseModel`...）
2. **继承 BaseOutputParser**：`class MyParser(BaseOutputParser[MyType])`
3. **实现 parse 方法**：`def parse(self, text: str) -> MyType`
4. **实现 get_format_instructions**：告诉 LLM 应该输出什么格式
5. **实现 __repr__**：方便调试
6. **处理边界情况**：空输入、错误输入等
7. **编写测试**：覆盖正常和异常情况

### 12.2 完整示例：YAML 解析器

```python
import re
from typing import Any


class YamlOutputParser(BaseOutputParser[dict[str, Any]]):
    """YAML 解析器：将文本解析为 Python 字典。

    支持从 markdown 代码块中提取 YAML。
    """

    def parse(self, text: str) -> dict[str, Any]:
        cleaned = self._extract_yaml(text)
        return self._simple_yaml_parse(cleaned)

    @staticmethod
    def _extract_yaml(text: str) -> str:
        """从文本中提取 YAML 字符串。"""
        # 尝试代码块
        code_block = re.search(r"```(?:yaml)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if code_block:
            return code_block.group(1).strip()
        return text.strip()

    @staticmethod
    def _simple_yaml_parse(yaml_str: str) -> dict[str, Any]:
        """简化的 YAML 解析（仅支持 key: value 格式）。"""
        result = {}
        for line in yaml_str.split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            # 尝试类型推断
            if value.lower() in ("true", "false"):
                result[key] = value.lower() == "true"
            elif value.isdigit():
                result[key] = int(value)
            elif value.replace(".", "").isdigit():
                result[key] = float(value)
            else:
                result[key] = value
        return result

    def get_format_instructions(self) -> str:
        return "请以 YAML 格式输出，例如:\nname: 小明\nage: 25\nactive: true"

    def __repr__(self) -> str:
        return "YamlOutputParser()"


# 使用
parser = YamlOutputParser()
result = parser.parse("""
```yaml
name: 小明
age: 25
active: true
score: 95.5
```
""")
# {"name": "小明", "age": 25, "active": True, "score": 95.5}
```

### 12.3 完整示例：CSV 解析器

```python
import csv
import io


class CsvOutputParser(BaseOutputParser[list[dict[str, str]]]):
    """CSV 解析器：将 CSV 文本解析为字典列表。"""

    def __init__(self, delimiter: str = ","):
        self.delimiter = delimiter

    def parse(self, text: str) -> list[dict[str, str]]:
        reader = csv.DictReader(io.StringIO(text), delimiter=self.delimiter)
        return list(reader)

    def get_format_instructions(self) -> str:
        return f"请以 CSV 格式输出（分隔符为 '{self.delimiter}'），包含表头。"

    def __repr__(self) -> str:
        return f"CsvOutputParser(delimiter={self.delimiter!r})"


# 使用
parser = CsvOutputParser()
result = parser.parse("name,age\n小明,25\n小红,30")
# [{"name": "小明", "age": "25"}, {"name": "小红", "age": "30"}]
```

### 12.4 解析器测试模板

```python
import pytest

def test_yaml_parser_basic():
    parser = YamlOutputParser()
    result = parser.parse("name: 小明\nage: 25")
    assert result == {"name": "小明", "age": 25}

def test_yaml_parser_code_block():
    parser = YamlOutputParser()
    result = parser.parse("```yaml\nname: 小明\n```")
    assert result["name"] == "小明"

def test_yaml_parser_type_inference():
    parser = YamlOutputParser()
    result = parser.parse("active: true\ncount: 42\nrate: 3.14")
    assert result["active"] is True
    assert result["count"] == 42
    assert result["rate"] == 3.14

def test_yaml_parser_empty():
    parser = YamlOutputParser()
    result = parser.parse("")
    assert result == {}

def test_yaml_parser_comments():
    parser = YamlOutputParser()
    result = parser.parse("# 注释\nname: 小明")
    assert result == {"name": "小明"}
```

---

## 十三、解析器性能分析

### 13.1 各解析器性能对比

```python
import timeit

text = '{"name": "小明", "age": 25, "occupation": "工程师}'

# StrOutputParser
t1 = timeit.timeit(lambda: StrOutputParser().parse(text), number=100000)

# CommaSeparatedListOutputParser
t2 = timeit.timeit(lambda: CommaSeparatedListOutputParser().parse("a, b, c"), number=100000)

# JsonOutputParser
t3 = timeit.timeit(lambda: JsonOutputParser().parse(text), number=100000)

# PydanticOutputParser
parser = PydanticOutputParser(pydantic_object=Person)
t4 = timeit.timeit(lambda: parser.parse(text), number=100000)

print(f"StrOutputParser: {t1:.3f}s")
print(f"ListOutputParser: {t2:.3f}s")
print(f"JsonOutputParser: {t3:.3f}s")
print(f"PydanticOutputParser: {t4:.3f}s")
```

**预期结果**：

| 解析器 | 10 万次耗时 | 单次耗时 | 说明 |
|--------|------------|----------|------|
| `StrOutputParser` | ~0.01s | ~0.1μs | 零开销 |
| `CommaSeparatedListOutputParser` | ~0.05s | ~0.5μs | 字符串切分 |
| `JsonOutputParser` | ~0.15s | ~1.5μs | 正则 + json.loads |
| `PydanticOutputParser` | ~0.50s | ~5μs | 正则 + json.loads + 验证 |

### 13.2 性能优化建议

1. **缓存格式指令**：`get_format_instructions()` 的结果可以缓存
2. **预编译正则**：`re.compile` 放在 `__init__` 中
3. **批量解析**：多个输入一起解析，减少重复初始化
4. **延迟解析**：流式场景中延迟到完整输出再解析

```python
class OptimizedJsonParser(JsonOutputParser):
    """优化版：预编译正则。"""

    def __init__(self):
        # 预编译正则，避免每次 parse 都编译
        self._code_block_pattern = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)
        self._brace_pattern = re.compile(r"\{.*\}", re.DOTALL)
        self._format_instructions = "请以 JSON 格式输出结果。"

    def parse(self, text: str) -> dict[str, Any]:
        match = self._code_block_pattern.search(text)
        if match:
            return json.loads(match.group(1).strip())
        match = self._brace_pattern.search(text)
        if match:
            return json.loads(match.group(0).strip())
        return json.loads(text.strip())

    def get_format_instructions(self) -> str:
        return self._format_instructions  # 缓存
```

---

## 十四、解析器速查表

### 14.1 选择决策树

```
需要结构化输出？
├── 否 → StrOutputParser
└── 是 → 需要什么结构？
    ├── 列表 → CommaSeparatedListOutputParser
    ├── 字典 → JsonOutputParser
    ├── 类型安全对象 → PydanticOutputParser
    ├── 布尔值 → BooleanOutputParser（自定义）
    ├── 枚举 → EnumOutputParser（自定义）
    ├── YAML → YamlOutputParser（自定义）
    ├── CSV → CsvOutputParser（自定义）
    └── 其他 → 继承 BaseOutputParser 自定义
```

### 14.2 方法速查

| 方法 | 作用 | 调用时机 |
|------|------|----------|
| `parse(text)` | 解析文本 | 管道执行时 |
| `invoke(input, config)` | Runnable 接口 | 管道组合时 |
| `get_format_instructions()` | 生成格式指令 | 构造 prompt 时 |
| `__repr__()` | 调试输出 | print/repr 时 |
