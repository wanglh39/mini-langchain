"""ConversationBufferMemory —— 全量缓冲记忆。

设计动机:
    最简单的记忆策略：保存**所有**对话历史，不做任何裁剪。

    优点：实现简单，不丢失任何信息
    缺点：随对话增长，历史越来越长，消耗 token 越来越多，
          最终可能超出模型的上下文窗口限制

    适用场景：短对话（< 10 轮）、测试、教学演示

对比:
    - Buffer: 全量保存，token 线性增长
    - Window: 只保留最近 k 轮，token 有上限
    - Summary: 压缩为摘要，token 固定但需额外 LLM 调用
"""

from __future__ import annotations

from typing import Any

from mini_langchain.memory.base import BaseMemory
from mini_langchain.prompts.chat import ChatMessage


class ConversationBufferMemory(BaseMemory):
    """全量缓冲记忆：保存所有对话历史。

    用法::

        memory = ConversationBufferMemory()
        memory.save_context({"input": "你好"}, {"output": "你好!"})
        memory.save_context({"input": "再见"}, {"output": "再见!"})

        vars = memory.load_memory_variables({})
        # {"history": "Human: 你好\\nAI: 你好!\\nHuman: 再见\\nAI: 再见!"}
    """

    def __init__(self, memory_key: str = "history") -> None:
        self.memory_key = memory_key
        self.buffer: list[ChatMessage] = []

    @property
    def memory_variables(self) -> list[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """返回格式化的历史对话字符串。"""
        history = "\n".join(str(msg) for msg in self.buffer)
        return {self.memory_key: history}

    def save_context(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> None:
        """保存一轮对话（human + ai 消息）。"""
        human_text = self._extract_text(inputs)
        ai_text = self._extract_text(outputs)
        self.buffer.append(ChatMessage(role="human", content=human_text))
        self.buffer.append(ChatMessage(role="ai", content=ai_text))

    @staticmethod
    def _extract_text(d: dict[str, Any]) -> str:
        """从字典中提取文本，尝试常见键名。"""
        for key in ("input", "question", "query", "human", "output", "answer", "result", "ai"):
            if key in d and isinstance(d[key], str):
                return d[key]  # type: ignore[no-any-return]
        # 兜底：取第一个字符串值
        for value in d.values():
            if isinstance(value, str):
                return value
        return str(d)

    def clear(self) -> None:
        self.buffer = []

    @property
    def message_count(self) -> int:
        """已保存的消息数量。"""
        return len(self.buffer)

    def __repr__(self) -> str:
        return f"ConversationBufferMemory(messages={len(self.buffer)})"
