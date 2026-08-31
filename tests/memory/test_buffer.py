"""ConversationBufferMemory 测试。"""

from __future__ import annotations

from mini_langchain.memory import ConversationBufferMemory


class TestConversationBufferMemory:
    """全量缓冲记忆测试。"""

    def test_empty(self) -> None:
        memory = ConversationBufferMemory()
        result = memory.load_memory_variables({})
        assert result == {"history": ""}

    def test_save_and_load(self) -> None:
        memory = ConversationBufferMemory()
        memory.save_context({"input": "你好"}, {"output": "你好!"})
        result = memory.load_memory_variables({})
        assert "Human: 你好" in result["history"]
        assert "Ai: 你好!" in result["history"]

    def test_multiple_turns(self) -> None:
        memory = ConversationBufferMemory()
        memory.save_context({"input": "第1轮"}, {"output": "回复1"})
        memory.save_context({"input": "第2轮"}, {"output": "回复2"})
        result = memory.load_memory_variables({})
        lines = result["history"].split("\n")
        assert len(lines) == 4  # 2 轮 × 2 条消息

    def test_clear(self) -> None:
        memory = ConversationBufferMemory()
        memory.save_context({"input": "你好"}, {"output": "你好!"})
        assert memory.message_count == 2
        memory.clear()
        assert memory.message_count == 0
        assert memory.load_memory_variables({}) == {"history": ""}

    def test_custom_memory_key(self) -> None:
        memory = ConversationBufferMemory(memory_key="chat_history")
        memory.save_context({"input": "你好"}, {"output": "你好!"})
        result = memory.load_memory_variables({})
        assert "chat_history" in result
        assert "history" not in result

    def test_alternative_keys(self) -> None:
        """支持 question/answer 等替代键名。"""
        memory = ConversationBufferMemory()
        memory.save_context({"question": "你好"}, {"answer": "你好!"})
        result = memory.load_memory_variables({})
        assert "你好" in result["history"]

    def test_message_count(self) -> None:
        memory = ConversationBufferMemory()
        assert memory.message_count == 0
        memory.save_context({"input": "a"}, {"output": "b"})
        assert memory.message_count == 2

    def test_repr(self) -> None:
        memory = ConversationBufferMemory()
        assert "ConversationBufferMemory" in repr(memory)
