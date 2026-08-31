"""ConversationChain 测试。"""

from __future__ import annotations

from mini_langchain.chains import ConversationChain
from mini_langchain.llms import FakeLLM
from mini_langchain.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
)
from mini_langchain.prompts import PromptTemplate


class TestConversationChain:
    """ConversationChain 测试。"""

    def test_basic_with_buffer_memory(self) -> None:
        """基本对话：Buffer Memory 记住历史。"""
        llm = FakeLLM(response_func=lambda p: f"回复: {p[-20:]}")
        memory = ConversationBufferMemory()
        chain = ConversationChain(llm=llm, memory=memory)

        # 第一轮
        result1 = chain.invoke({"input": "我叫小明"})
        assert "回复" in result1

        # 第二轮：memory 中应有第一轮
        assert memory.message_count == 2
        result2 = chain.invoke({"input": "我叫什么？"})
        assert "回复" in result2

        # memory 中现在有 4 条消息（2 轮）
        assert memory.message_count == 4

    def test_memory_persists_across_invokes(self) -> None:
        """记忆在多次 invoke 间持久化。"""
        captured_prompts: list[str] = []

        def capture_llm(prompt: str) -> str:
            captured_prompts.append(prompt)
            return "好的"

        llm = FakeLLM(response_func=capture_llm)
        memory = ConversationBufferMemory()
        chain = ConversationChain(llm=llm, memory=memory)

        chain.invoke({"input": "你好"})
        chain.invoke({"input": "再见"})

        # 第二次调用的 prompt 应包含第一次的对话
        assert "你好" in captured_prompts[1]
        assert "好的" in captured_prompts[1]

    def test_with_window_memory(self) -> None:
        """Window Memory 只保留最近 k 轮。"""
        llm = FakeLLM(response_func=lambda p: "回复")
        memory = ConversationBufferWindowMemory(k=1)
        chain = ConversationChain(llm=llm, memory=memory)

        chain.invoke({"input": "第1轮"})
        chain.invoke({"input": "第2轮"})

        # k=1，load_memory_variables 只返回最近 1 轮
        vars = memory.load_memory_variables({})
        assert "第1轮" not in vars["history"]
        assert "第2轮" in vars["history"]

    def test_with_summary_memory(self) -> None:
        """Summary Memory 用 LLM 压缩历史。"""
        llm = FakeLLM(response_func=lambda p: "对话摘要")
        memory = ConversationSummaryMemory(llm=llm)
        chain = ConversationChain(llm=llm, memory=memory)

        chain.invoke({"input": "我叫小明"})
        assert memory.summary == "对话摘要"

    def test_custom_prompt(self) -> None:
        """自定义提示词模板。"""
        prompt = PromptTemplate("历史: {history}\n问: {input}\n答:")
        llm = FakeLLM(response_func=lambda p: "自定义回复")
        memory = ConversationBufferMemory()
        chain = ConversationChain(llm=llm, memory=memory, prompt=prompt)

        result = chain.invoke({"input": "你好"})
        assert result == "自定义回复"

    def test_repr(self) -> None:
        llm = FakeLLM()
        memory = ConversationBufferMemory()
        chain = ConversationChain(llm=llm, memory=memory)
        assert "ConversationChain" in repr(chain)
