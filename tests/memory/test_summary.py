"""ConversationSummaryMemory 测试。"""

from __future__ import annotations

from mini_langchain.llms import FakeLLM
from mini_langchain.memory import ConversationSummaryMemory


class TestConversationSummaryMemory:
    """摘要记忆测试。"""

    def test_initial_summary(self) -> None:
        llm = FakeLLM(response_func=lambda p: "初始摘要")
        memory = ConversationSummaryMemory(llm=llm, initial_summary="用户开始对话")
        result = memory.load_memory_variables({})
        assert result == {"history": "用户开始对话"}

    def test_save_updates_summary(self) -> None:
        """save_context 应调用 LLM 更新摘要。"""
        llm = FakeLLM(response_func=lambda p: "更新后的摘要")
        memory = ConversationSummaryMemory(llm=llm)

        memory.save_context({"input": "我叫小明"}, {"output": "你好小明"})
        assert memory.summary == "更新后的摘要"

    def test_multiple_updates(self) -> None:
        """多次 save_context 应累积更新摘要。"""
        call_count = [0]

        def summary_func(prompt: str) -> str:
            call_count[0] += 1
            return f"摘要v{call_count[0]}"

        llm = FakeLLM(response_func=summary_func)
        memory = ConversationSummaryMemory(llm=llm)

        memory.save_context({"input": "我叫小明"}, {"output": "你好"})
        assert memory.summary == "摘要v1"

        memory.save_context({"input": "我喜欢猫"}, {"output": "猫可爱"})
        assert memory.summary == "摘要v2"

    def test_clear(self) -> None:
        llm = FakeLLM(response_func=lambda p: "新摘要")
        memory = ConversationSummaryMemory(llm=llm, initial_summary="有内容")
        memory.clear()
        assert memory.summary == ""
        assert memory.load_memory_variables({}) == {"history": ""}

    def test_repr(self) -> None:
        llm = FakeLLM()
        memory = ConversationSummaryMemory(llm=llm, initial_summary="测试摘要")
        assert "ConversationSummaryMemory" in repr(memory)
