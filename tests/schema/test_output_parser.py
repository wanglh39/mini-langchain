"""输出解析器测试。

覆盖:
    - StrOutputParser
    - CommaSeparatedListOutputParser
    - JsonOutputParser (含 markdown 代码块提取)
    - PydanticOutputParser
    - 解析器作为 Runnable 在管道中的行为
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from mini_langchain.schema import (
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
    RunnableLambda,
    StrOutputParser,
)


class TestStrOutputParser:
    """StrOutputParser 测试。"""

    def test_parse(self) -> None:
        parser = StrOutputParser()
        assert parser.parse("hello") == "hello"
        assert parser.parse("  spaced  ") == "  spaced  "

    def test_in_pipe(self) -> None:
        chain = RunnableLambda(str.upper) | StrOutputParser()
        assert chain.invoke("hello") == "HELLO"

    def test_format_instructions(self) -> None:
        parser = StrOutputParser()
        assert parser.get_format_instructions() == ""


class TestCommaSeparatedListOutputParser:
    """CommaSeparatedListOutputParser 测试。"""

    def test_basic_parse(self) -> None:
        parser = CommaSeparatedListOutputParser()
        assert parser.parse("a, b, c") == ["a", "b", "c"]

    def test_chinese(self) -> None:
        parser = CommaSeparatedListOutputParser()
        assert parser.parse("苹果, 香蕉, 橘子") == ["苹果", "香蕉", "橘子"]

    def test_empty_items(self) -> None:
        parser = CommaSeparatedListOutputParser()
        assert parser.parse("a, , b,") == ["a", "b"]

    def test_format_instructions(self) -> None:
        parser = CommaSeparatedListOutputParser()
        instructions = parser.get_format_instructions()
        assert "逗号" in instructions


class TestJsonOutputParser:
    """JsonOutputParser 测试。"""

    def test_plain_json(self) -> None:
        parser = JsonOutputParser()
        result = parser.parse('{"name": "猫", "age": 3}')
        assert result == {"name": "猫", "age": 3}

    def test_markdown_code_block(self) -> None:
        """LLM 常用 markdown 代码块包裹 JSON。"""
        parser = JsonOutputParser()
        text = '```json\n{"name": "猫", "age": 3}\n```'
        result = parser.parse(text)
        assert result == {"name": "猫", "age": 3}

    def test_code_block_without_language(self) -> None:
        parser = JsonOutputParser()
        text = '```\n{"key": "value"}\n```'
        result = parser.parse(text)
        assert result == {"key": "value"}

    def test_json_with_surrounding_text(self) -> None:
        """JSON 前后有多余文本。"""
        parser = JsonOutputParser()
        text = '结果是 {"a": 1} 完毕'
        result = parser.parse(text)
        assert result == {"a": 1}

    def test_format_instructions(self) -> None:
        parser = JsonOutputParser()
        assert "JSON" in parser.get_format_instructions()


class TestPydanticOutputParser:
    """PydanticOutputParser 测试。"""

    class Person(BaseModel):
        name: str
        age: int

    def test_basic_parse(self) -> None:
        parser = PydanticOutputParser(self.Person)
        result = parser.parse('{"name": "小明", "age": 18}')
        assert isinstance(result, self.Person)
        assert result.name == "小明"
        assert result.age == 18

    def test_parse_from_code_block(self) -> None:
        parser = PydanticOutputParser(self.Person)
        text = '```json\n{"name": "小红", "age": 20}\n```'
        result = parser.parse(text)
        assert result.name == "小红"

    def test_invalid_json(self) -> None:
        parser = PydanticOutputParser(self.Person)
        with pytest.raises(ValueError, match="无法将"):
            parser.parse("这不是JSON")

    def test_validation_error(self) -> None:
        """JSON 有效但不满足模型约束。"""
        parser = PydanticOutputParser(self.Person)
        with pytest.raises(ValueError, match="不符合"):
            parser.parse('{"name": "小明"}')  # 缺少 age

    def test_format_instructions(self) -> None:
        parser = PydanticOutputParser(self.Person)
        instructions = parser.get_format_instructions()
        assert "name" in instructions
        assert "age" in instructions
        assert "JSON" in instructions

    def test_in_pipe(self) -> None:
        """解析器在管道中将 str 转为 Pydantic 模型。"""
        parser = PydanticOutputParser(self.Person)

        def fake_llm(prompt: str) -> str:
            return '{"name": "小华", "age": 25}'

        chain = RunnableLambda(fake_llm) | parser
        result = chain.invoke("生成一个人")
        assert isinstance(result, self.Person)
        assert result.name == "小华"
