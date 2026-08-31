"""RunnableLambda 与 RunnablePassthrough —— LCEL 的函数适配器。

设计动机:
    并非所有组件都是复杂的类。有时你只需要在链中插入一个普通函数：
    ``chain = llm | str.strip | json.loads``

    RunnableLambda 让任意 ``Callable`` 都能成为 ``Runnable``，
    从而参与 ``|`` 管道组合。

    RunnablePassthrough 是一个特殊的 Lambda：原样返回输入。
    它在并行分支中非常有用，用于"保留原始输入"::

        chain = RunnableParallel({
            "context": retriever,
            "question": RunnablePassthrough(),
        }) | prompt | llm
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Generic, TypeVar

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    from collections.abc import Callable

Input = TypeVar("Input")
Output = TypeVar("Output")


class RunnableLambda(Runnable[Input, Output], Generic[Input, Output]):
    """将任意函数包装为 ``Runnable``。

    用法::

        # 普通函数
        upper = RunnableLambda(str.upper)
        result = upper.invoke("hello")  # "HELLO"

        # 在链中使用
        chain = llm | RunnableLambda(str.strip) | RunnableLambda(json.loads)

        # 也支持直接用 | 运算符（自动包装）
        chain = llm | str.strip | json.loads

    若传入的函数是协程函数（``async def``），``ainvoke`` 会正确 await。
    """

    def __init__(self, func: Callable[[Input], Output]) -> None:
        self.func = func

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
        return self.func(input)

    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
    ) -> Output:
        """异步执行：若 func 返回协程则 await，否则直接返回。"""
        result = self.func(input)
        if asyncio.iscoroutine(result):
            return await result  # type: ignore[no-any-return]
        return result

    def __repr__(self) -> str:
        name = getattr(self.func, "__name__", repr(self.func))
        return f"RunnableLambda({name})"


class RunnablePassthrough(Runnable[Input, Input], Generic[Input]):
    """透传 Runnable：原样返回输入。

    主要用于 ``RunnableParallel`` 中保留原始输入::

        from mini_langchain.schema.runnable_parallel import RunnableParallel

        chain = RunnableParallel(
            original=RunnablePassthrough(),
            processed=llm,
        )
        # 输入 "hello" → {"original": "hello", "processed": "..."}

    也常用于 RAG 中同时传递 question 和检索结果::

        chain = RunnableParallel({
            "context": retriever,
            "question": RunnablePassthrough(),
        }) | prompt | llm
    """

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Input:
        return input

    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
    ) -> Input:
        return input

    def __repr__(self) -> str:
        return "RunnablePassthrough()"
