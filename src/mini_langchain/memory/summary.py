"""ConversationSummaryMemory —— 摘要记忆。

设计动机:
    滑动窗口的痛点：丢弃的早期对话可能包含重要信息
    （如用户姓名、偏好、任务目标）。

    摘要策略：用 LLM 将历史对话**压缩为一段摘要**，
    每轮对话后更新摘要。

    优点：token 消耗固定（摘要长度），不丢失关键信息
    缺点：每次保存需额外 LLM 调用（成本和延迟），
          摘要可能丢失细节

    适用场景：长对话、需要长期记忆、可接受额外 LLM 调用

对比:
    - Buffer: 全量保存，token 线性增长
    - Window: 只保留最近 k 轮，token 有上限
    - Summary: 压缩为摘要，token 固定但需额外 LLM 调用 ← 本类
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mini_langchain.memory.base import BaseMemory
from mini_langchain.memory.buffer import ConversationBufferMemory
from mini_langchain.prompts.base import PromptTemplate

if TYPE_CHECKING:
    from mini_langchain.llms.base import BaseLLM


SUMMARY_PROMPT = PromptTemplate(
    "你是对话摘要助手。请根据当前摘要和新对话，生成更新的摘要。\n\n"
    "当前摘要: {summary}\n"
    "新对话:\n"
    "Human: {input}\n"
    "AI: {output}\n\n"
    "更新后的摘要:"
)


class ConversationSummaryMemory(BaseMemory):
    """摘要记忆：用 LLM 将历史压缩为摘要。

    用法::

        from mini_langchain.llms import FakeLLM

        llm = FakeLLM(response_func=lambda p: "用户正在对话")
        memory = ConversationSummaryMemory(llm=llm)

        memory.save_context({"input": "我叫小明"}, {"output": "你好小明"})
        # 内部调用 LLM 生成摘要: "用户名叫小明"

        memory.save_context({"input": "我喜欢猫"}, {"output": "猫很可爱"})
        # 摘要更新: "用户名叫小明，喜欢猫"
    """

    def __init__(
        self,
        llm: BaseLLM,
        memory_key: str = "history",
        initial_summary: str = "",
    ) -> None:
        self.llm = llm
        self.memory_key = memory_key
        self.summary: str = initial_summary

    @property
    def memory_variables(self) -> list[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """返回当前摘要。"""
        return {self.memory_key: self.summary}

    def save_context(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> None:
        """用 LLM 更新摘要。"""
        human_text = ConversationBufferMemory._extract_text(inputs)
        ai_text = ConversationBufferMemory._extract_text(outputs)

        prompt = SUMMARY_PROMPT.invoke(
            {
                "summary": self.summary or "（空）",
                "input": human_text,
                "output": ai_text,
            }
        )
        self.summary = self.llm.invoke(prompt)

    def clear(self) -> None:
        self.summary = ""

    def __repr__(self) -> str:
        summary_preview = self.summary[:30] + "..." if len(self.summary) > 30 else self.summary
        return f"ConversationSummaryMemory(summary={summary_preview!r})"
