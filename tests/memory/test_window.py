"""ConversationBufferWindowMemory 测试。"""

from __future__ import annotations

import pytest

from mini_langchain.memory import ConversationBufferWindowMemory


class TestConversationBufferWindowMemory:
    """滑动窗口记忆测试。"""

    def test_within_window(self) -> None:
        """对话轮数在窗口内：全部保留。"""
        memory = ConversationBufferWindowMemory(k=3)
        memory.save_context({"input": "第1轮"}, {"output": "回复1"})
        memory.save_context({"input": "第2轮"}, {"output": "回复2"})
        result = memory.load_memory_variables({})
        assert "第1轮" in result["history"]
        assert "第2轮" in result["history"]

    def test_exceeds_window(self) -> None:
        """对话轮数超过窗口：只保留最近 k 轮。"""
        memory = ConversationBufferWindowMemory(k=2)
        memory.save_context({"input": "第1轮"}, {"output": "回复1"})
        memory.save_context({"input": "第2轮"}, {"output": "回复2"})
        memory.save_context({"input": "第3轮"}, {"output": "回复3"})

        result = memory.load_memory_variables({})
        # k=2，只保留最近 2 轮（第2、3轮）
        assert "第1轮" not in result["history"]
        assert "第2轮" in result["history"]
        assert "第3轮" in result["history"]

    def test_k_equals_1(self) -> None:
        """k=1：只保留最近 1 轮。"""
        memory = ConversationBufferWindowMemory(k=1)
        memory.save_context({"input": "第1轮"}, {"output": "回复1"})
        memory.save_context({"input": "第2轮"}, {"output": "回复2"})

        result = memory.load_memory_variables({})
        assert "第1轮" not in result["history"]
        assert "第2轮" in result["history"]

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError, match="k 必须 >= 1"):
            ConversationBufferWindowMemory(k=0)

    def test_clear(self) -> None:
        memory = ConversationBufferWindowMemory(k=3)
        memory.save_context({"input": "你好"}, {"output": "你好!"})
        memory.clear()
        assert memory.message_count == 0
        assert memory.load_memory_variables({}) == {"history": ""}

    def test_message_count_preserves_all(self) -> None:
        """message_count 保存所有消息，但 load 只返回窗口内。"""
        memory = ConversationBufferWindowMemory(k=1)
        memory.save_context({"input": "a"}, {"output": "b"})
        memory.save_context({"input": "c"}, {"output": "d"})
        assert memory.message_count == 4  # 全部保存
        result = memory.load_memory_variables({})
        assert "Human: a" not in result["history"]  # 但只返回最近 1 轮
        assert "Human: c" in result["history"]

    def test_repr(self) -> None:
        memory = ConversationBufferWindowMemory(k=3)
        assert "k=3" in repr(memory)
