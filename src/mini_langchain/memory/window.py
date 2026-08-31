"""ConversationBufferWindowMemory —— 滑动窗口记忆。

设计动机:
    全量缓冲的痛点：对话越长，历史越占 token，最终超出上下文窗口。

    滑动窗口策略：只保留**最近 k 轮**对话，丢弃更早的历史。

    优点：token 消耗有上限（k 轮 × 每轮 token 数）
    缺点：丢失早期对话，模型可能"忘记"很久前说过的话

    适用场景：中等长度对话、不需要长期记忆的场景

    k 的选择:
    - k=1: 只记住上一轮（最省 token）
    - k=5: 记住最近 5 轮（常用默认值）
    - k=20: 记住最近 20 轮（较长上下文）

对比:
    - Buffer: 全量保存，token 线性增长
    - Window: 只保留最近 k 轮，token 有上限 ← 本类
    - Summary: 压缩为摘要，token 固定但需额外 LLM 调用
"""

from __future__ import annotations

from typing import Any

from mini_langchain.memory.base import BaseMemory
from mini_langchain.memory.buffer import ConversationBufferMemory
from mini_langchain.prompts.chat import ChatMessage


class ConversationBufferWindowMemory(BaseMemory):
    """滑动窗口记忆：只保留最近 k 轮对话。

    用法::

        memory = ConversationBufferWindowMemory(k=2)
        # 保存 3 轮对话
        memory.save_context({"input": "第1轮"}, {"output": "回复1"})
        memory.save_context({"input": "第2轮"}, {"output": "回复2"})
        memory.save_context({"input": "第3轮"}, {"output": "回复3"})

        # 只返回最近 2 轮（第2、3轮）
        vars = memory.load_memory_variables({})
    """

    def __init__(self, k: int = 5, memory_key: str = "history") -> None:
        if k < 1:
            raise ValueError("窗口大小 k 必须 >= 1")
        self.k = k
        self.memory_key = memory_key
        self.buffer: list[ChatMessage] = []

    @property
    def memory_variables(self) -> list[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """返回最近 k 轮对话（k*2 条消息）。"""
        # k 轮 = k*2 条消息（每轮 human + ai）
        recent = self.buffer[-self.k * 2 :]
        history = "\n".join(str(msg) for msg in recent)
        return {self.memory_key: history}

    def save_context(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> None:
        """保存一轮对话。"""
        human_text = ConversationBufferMemory._extract_text(inputs)
        ai_text = ConversationBufferMemory._extract_text(outputs)
        self.buffer.append(ChatMessage(role="human", content=human_text))
        self.buffer.append(ChatMessage(role="ai", content=ai_text))

    def clear(self) -> None:
        self.buffer = []

    @property
    def message_count(self) -> int:
        return len(self.buffer)

    def __repr__(self) -> str:
        return f"ConversationBufferWindowMemory(k={self.k}, messages={len(self.buffer)})"
