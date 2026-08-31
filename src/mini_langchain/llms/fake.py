"""FakeLLM —— 教学用假模型，零依赖。

设计动机:
    教学场景下不应强制要求 API Key 和网络连接。
    FakeLLM 按预设规则返回文本，让所有示例开箱即跑。

    三种模式:
    1. **列表模式**: 按预设列表顺序返回（模拟多轮对话）
    2. **函数模式**: 用自定义函数生成回复（模拟特定行为）
    3. **默认模式**: 原样回显输入（最简单的透传）

    这覆盖了教学中 90% 的需求，无需任何外部依赖。

对比官方 LangChain:
    官方版有 FakeLLM / FakeListLLM / FakeStreamingLLM /
    ParrotFakeLLM 等多个假模型。本教学版合并为一个灵活的类。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mini_langchain.llms.base import BaseLLM

if TYPE_CHECKING:
    from collections.abc import Callable


class FakeLLM(BaseLLM):
    """教学用假 LLM，无需 API Key。

    用法 1 — 默认模式（回显输入）::

        llm = FakeLLM()
        llm.invoke("你好")  # "FakeLLM 收到: 你好"

    用法 2 — 列表模式（按顺序返回）::

        llm = FakeLLM(responses=["回复1", "回复2"])
        llm.invoke("任何输入")  # "回复1"
        llm.invoke("任何输入")  # "回复2"

    用法 3 — 函数模式（自定义逻辑）::

        llm = FakeLLM(response_func=lambda p: p.upper())
        llm.invoke("hello")  # "HELLO"

    在管道中使用::

        chain = prompt | FakeLLM(response_func=str.upper) | parser
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        response_func: Callable[[str], str] | None = None,
    ) -> None:
        self._responses: list[str] = list(responses) if responses else []
        self._response_func = response_func

    def _generate(self, prompt: str) -> str:
        """根据配置的模式生成回复。"""
        if self._response_func is not None:
            return self._response_func(prompt)
        if self._responses:
            return self._responses.pop(0)
        return f"FakeLLM 收到: {prompt}"

    @property
    def remaining_responses(self) -> int:
        """列表模式中剩余的预设响应数量。"""
        return len(self._responses)

    def __repr__(self) -> str:
        mode = (
            "func"
            if self._response_func
            else f"list({len(self._responses)})"
            if self._responses
            else "echo"
        )
        return f"FakeLLM(mode={mode})"
