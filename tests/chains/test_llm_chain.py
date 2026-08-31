"""LLMChain 测试。"""

from __future__ import annotations

from mini_langchain.chains import LLMChain
from mini_langchain.llms import FakeLLM
from mini_langchain.prompts import PromptTemplate
from mini_langchain.schema import CommaSeparatedListOutputParser, StrOutputParser


class TestLLMChain:
    """LLMChain 测试。"""

    def test_basic(self) -> None:
        """基本 LLMChain: prompt + llm。"""
        chain = LLMChain(
            prompt=PromptTemplate("讲一个关于{topic}的笑话"),
            llm=FakeLLM(response_func=lambda p: f"笑话关于{p}"),
        )
        result = chain.invoke({"topic": "猫"})
        assert "笑话" in result
        assert "猫" in result

    def test_with_output_parser(self) -> None:
        """带输出解析器的 LLMChain。"""
        chain = LLMChain(
            prompt=PromptTemplate("列出三种{category}"),
            llm=FakeLLM(response_func=lambda p: "猫, 狗, 鸟"),
            output_parser=CommaSeparatedListOutputParser(),
        )
        result = chain.invoke({"category": "动物"})
        assert result == ["猫", "狗", "鸟"]

    def test_default_output_parser(self) -> None:
        """默认输出解析器是 StrOutputParser。"""
        chain = LLMChain(
            prompt=PromptTemplate("回复{question}"),
            llm=FakeLLM(response_func=lambda p: "回复内容"),
        )
        result = chain.invoke({"question": "你好"})
        assert isinstance(result, str)
        assert result == "回复内容"

    def test_equivalent_to_lcel(self) -> None:
        """LLMChain 等价于 prompt | llm | parser。"""
        prompt = PromptTemplate("回复{question}")
        llm = FakeLLM(response_func=lambda p: f"已回复: {p}")

        # LLMChain 方式
        chain1 = LLMChain(prompt=prompt, llm=llm)
        # LCEL 方式
        chain2 = prompt | llm | StrOutputParser()

        input_data = {"question": "你好"}
        assert chain1.invoke(input_data) == chain2.invoke(input_data)

    def test_input_keys(self) -> None:
        chain = LLMChain(
            prompt=PromptTemplate("{a}和{b}"),
            llm=FakeLLM(),
        )
        assert set(chain.input_keys) == {"a", "b"}

    def test_repr(self) -> None:
        chain = LLMChain(
            prompt=PromptTemplate("你好{topic}"),
            llm=FakeLLM(),
        )
        assert "LLMChain" in repr(chain)
