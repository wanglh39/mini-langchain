"""RunnableParallel —— LCEL 并行组合。

设计动机:
    有些场景需要同时执行多个分支，收集所有结果。
    最典型的例子是 RAG：需要同时保留原始问题和检索到的上下文::

        RunnableParallel({
            "context": retriever,        # 检索相关文档
            "question": passthrough,     # 保留原始问题
        }) | prompt | llm

    RunnableParallel 将一个字典的 Runnable 并行执行，
    返回一个键值对应的结果字典。

执行模型:
    input → ┬→ [step_1] → output_1
            ├→ [step_2] → output_2
            └→ [step_3] → output_3
    所有 output 合并为 {key_1: output_1, key_2: output_2, ...}

dict 语法糖:
    Python 的 dict 没有 ``|`` 运算符（3.9+ 有 dict merge，但语义不同）。
    当写 ``{"key": runnable} | prompt`` 时，Python 尝试
    ``prompt.__ror__({"key": runnable})``，我们在 ``Runnable.__ror__``
    中将 dict 包装为 ``RunnableParallel``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

Input = TypeVar("Input")
Output = TypeVar("Output")


class RunnableParallel(Runnable[Input, dict[str, Any]], Generic[Input]):
    """并行执行多个 ``Runnable``，返回结果字典。

    用法::

        parallel = RunnableParallel({
            "upper": RunnableLambda(str.upper),
            "lower": RunnableLambda(str.lower),
        })
        result = parallel.invoke("Hello")
        # {"upper": "HELLO", "lower": "hello"}

    字典中的值若不是 ``Runnable``，会自动用 ``RunnableLambda`` 包装::

        parallel = RunnableParallel({"len": len, "raw": str})
    """

    def __init__(
        self,
        steps: Mapping[str, Runnable[Any, Any] | Any] | None = None,
        **kwargs: Runnable[Any, Any] | Any,
    ) -> None:
        from mini_langchain.schema.runnable_lambda import RunnableLambda

        merged: dict[str, Runnable[Any, Any]] = {}
        if steps:
            for key, value in steps.items():
                merged[key] = value if isinstance(value, Runnable) else RunnableLambda(value)
        for key, value in kwargs.items():
            merged[key] = value if isinstance(value, Runnable) else RunnableLambda(value)

        if not merged:
            raise ValueError("RunnableParallel 至少需要一个步骤")

        self.steps: dict[str, Runnable[Any, Any]] = merged

    def invoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """并行执行所有步骤（同步版：顺序调用，但语义上是并行的）。

        对比官方版：官方用线程池实现真正的并行。
        本教学版顺序执行，结果语义相同。
        """
        return {key: step.invoke(input, config) for key, step in self.steps.items()}

    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """异步并行执行：用 ``asyncio.gather`` 实现真正的并发。"""
        import asyncio

        keys = list(self.steps.keys())
        tasks = [step.ainvoke(input, config) for step in self.steps.values()]
        results = await asyncio.gather(*tasks)
        return dict(zip(keys, results, strict=True))

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in self.steps.items())
        return f"RunnableParallel({items})"
