"""输出解析器 —— 将 LLM 的自由文本结构化。

设计动机:
    LLM 返回的是纯文本字符串，但应用通常需要结构化数据：
    - 解析为 JSON / Pydantic 模型
    - 解析为列表
    - 解析为枚举

    输出解析器负责这个"驯化"过程。关键设计是：**解析器也是 Runnable**，
    因此可以无缝接入管道::

        chain = prompt | llm | PydanticOutputParser(MyModel)
        result = chain.invoke(input)  # result 是 MyModel 实例，而非 str

    此外，解析器能提供"格式说明"（format_instructions），嵌入提示词中，
    告诉 LLM 应该按什么格式输出::

        prompt = PromptTemplate(
            template="...{format_instructions}",
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

架构设计:
    BaseOutputParser(Runnable[str, T])
        ├── parse(text) → T              # 核心解析方法
        ├── invoke(text) → T             # Runnable 接口
        └── get_format_instructions()    # 格式说明

对比官方 LangChain:
    官方版有 ~30 种解析器（含 Pydantic v1/v2、JSON、CSV、
    Enum、Datetime、Boolean、List、Dict、Fix...）。
    本教学版实现 4 种最常用的。
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    pass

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
        return json.loads(cleaned)  # type: ignore[no-any-return]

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
