"""ChatPromptTemplate 测试。"""

from __future__ import annotations

from mini_langchain.prompts import ChatPromptTemplate


class TestChatPromptTemplate:
    """ChatPromptTemplate 测试。"""

    def test_from_messages_basic(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是一个助手"),
                ("human", "{question}"),
            ]
        )
        result = prompt.invoke({"question": "你好"})
        assert "System: 你是一个助手" in result
        assert "Human: 你好" in result

    def test_with_variables(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是一个{role}"),
                ("human", "请{action}"),
            ]
        )
        result = prompt.invoke({"role": "翻译", "action": "翻译hello"})
        assert "System: 你是一个翻译" in result
        assert "Human: 请翻译hello" in result

    def test_input_variables(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是{role}"),
                ("human", "{question}"),
            ]
        )
        assert set(prompt.input_variables) == {"role", "question"}

    def test_partial(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是{role}"),
                ("human", "{question}"),
            ]
        )
        translator = prompt.partial(role="翻译")
        result = translator.invoke({"question": "hello"})
        assert "System: 你是翻译" in result

    def test_multi_turn(self) -> None:
        """多轮对话消息。"""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是助手"),
                ("human", "我叫{name}"),
                ("ai", "你好{name}"),
                ("human", "我叫什么？"),
            ]
        )
        result = prompt.invoke({"name": "小明"})
        lines = result.split("\n")
        assert len(lines) == 4
        assert "Human: 我叫小明" in lines[1]
        assert "Ai: 你好小明" in lines[2]

    def test_in_pipe(self) -> None:
        """ChatPromptTemplate 在管道中。"""
        from mini_langchain.llms import FakeLLM
        from mini_langchain.schema import StrOutputParser

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是翻译"),
                ("human", "{text}"),
            ]
        )
        llm = FakeLLM(response_func=lambda p: f"翻译结果: {p}")
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"text": "hello"})
        assert "翻译结果" in result

    def test_repr(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是助手"),
                ("human", "{q}"),
            ]
        )
        assert "ChatPromptTemplate" in repr(prompt)
        assert "2" in repr(prompt)
