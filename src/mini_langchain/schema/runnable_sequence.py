"""RunnableSequence —— LCEL 顺序组合的核心实现。

当用户写 ``a | b`` 时，实际创建的就是 RunnableSequence。
它是 LCEL 最基础的组合原语。

设计动机:
    需要一种结构来表示"先执行 A，再执行 B"的顺序流程。
    RunnableSequence 就是这个结构——它持有多个 Runnable 步骤，
    依次执行，前一步的输出作为后一步的输入。

执行模型:
    input → [step_1] → [step_2] → ... → [step_n] → output

展平优化:
    ``a | b | c | d`` 会被展平为单个 ``RunnableSequence(a, b, c, d)``，
    而非嵌套的 ``RunnableSequence(RunnableSequence(a, b), ...)``。
    这通过重写 ``__or__`` 实现，避免了递归嵌套。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    pass

Input = TypeVar("Input")
Output = TypeVar("Output")


class RunnableSequence(Runnable[Input, Output], Generic[Input, Output]):
    """顺序组合：``first | second | ... | last``。

    用 ``|`` 运算符创建::

        chain = prompt | llm | parser  # RunnableSequence(prompt, llm, parser)

    也可直接构造::

        chain = RunnableSequence(prompt, llm, parser)

    执行时依次调用每个步骤的 ``invoke``，前一步输出作为后一步输入。
    """

    def __init__(self, *steps: Runnable[Any, Any]) -> None:
        if len(steps) < 2:
            raise ValueError("RunnableSequence 至少需要 2 个步骤")
        self.steps: tuple[Runnable[Any, Any], ...] = steps

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
        """依次执行所有步骤。

        等价于::

            result = input
            for step in self.steps:
                result = step.invoke(result, config)
            return result
        """
        result: Any = input
        for step in self.steps:
            result = step.invoke(result, config)
        return result  # type: ignore[no-any-return]

    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
    ) -> Output:
        """异步依次执行所有步骤。"""
        result: Any = input
        for step in self.steps:
            result = await step.ainvoke(result, config)
        return result  # type: ignore[no-any-return]

    def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
        """展平组合：``self | other`` 追加 other 到步骤列表。

        这确保 ``a | b | c`` 展平为 ``RunnableSequence(a, b, c)``，
        而非 ``RunnableSequence(RunnableSequence(a, b), c)``。
        """
        from mini_langchain.schema.runnable_lambda import RunnableLambda

        if not isinstance(other, Runnable):
            other = RunnableLambda(other)
        return RunnableSequence(*self.steps, other)

    def __repr__(self) -> str:
        parts = [repr(step) for step in self.steps]
        return " | ".join(parts)
