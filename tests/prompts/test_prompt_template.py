"""PromptTemplate 测试。"""

from __future__ import annotations

from mini_langchain.llms import FakeLLM
from mini_langchain.prompts import PromptTemplate
from mini_langchain.schema import StrOutputParser


class TestPromptTemplate:
    """PromptTemplate 基本功能测试。"""

    def test_basic_format(self) -> None:
        prompt = PromptTemplate("讲一个关于{topic}的笑话")
        result = prompt.invoke({"topic": "猫"})
        assert result == "讲一个关于猫的笑话"

    def test_multiple_variables(self) -> None:
        prompt = PromptTemplate("用{language}写关于{topic}的{style}")
        result = prompt.invoke({"language": "中文", "topic": "猫", "style": "笑话"})
        assert result == "用中文写关于猫的笑话"

    def test_auto_extract_variables(self) -> None:
        prompt = PromptTemplate("你好{name}，你{age}岁")
        assert set(prompt.input_variables) == {"name", "age"}

    def test_explicit_variables(self) -> None:
        prompt = PromptTemplate("你好{name}", input_variables=["name"])
        assert prompt.input_variables == ["name"]

    def test_partial(self) -> None:
        prompt = PromptTemplate("用{language}写关于{topic}的内容")
        chinese = prompt.partial(language="中文")
        result = chinese.invoke({"topic": "猫"})
        assert result == "用中文写关于猫的内容"

    def test_partial_original_unchanged(self) -> None:
        prompt = PromptTemplate("{a}{b}")
        partial = prompt.partial(a="1")
        # 原模板不变
        assert prompt.invoke({"a": "x", "b": "y"}) == "xy"
        # partial 的新模板
        assert partial.invoke({"b": "2"}) == "12"

    def test_from_template(self) -> None:
        prompt = PromptTemplate.from_template("你好{name}")
        assert prompt.invoke({"name": "世界"}) == "你好世界"

    def test_in_pipe(self) -> None:
        """PromptTemplate 在管道中作为第一步。"""
        prompt = PromptTemplate("回复: {question}")
        llm = FakeLLM(response_func=lambda p: f"已收到: {p}")
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"question": "你好"})
        assert result == "已收到: 回复: 你好"

    def test_no_variables(self) -> None:
        """无变量模板。"""
        prompt = PromptTemplate("固定文本")
        assert prompt.invoke({}) == "固定文本"

    def test_repr(self) -> None:
        prompt = PromptTemplate("你好{name}")
        assert "PromptTemplate" in repr(prompt)
