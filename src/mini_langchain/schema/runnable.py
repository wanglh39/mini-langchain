"""Runnable —— LCEL 的核心抽象。

这是整个框架的地基。所有组件（Prompt、LLM、Chain、Tool、Parser...）
都继承 Runnable，因此都能用 ``|`` 运算符自由组合。

设计动机:
    在 Runnable 出现之前，LangChain 用各种特定的 Chain 子类
    (LLMChain, SequentialChain, TransformChain...) 来组合组件。
    每种组合方式都是一个新类，导致类爆炸。

    Runnable 的洞察是：**所有组件本质上都是 input → output 的函数**。
    只要统一这个接口，就能用一种组合方式（管道）表达所有编排。

    prompt | llm | parser   # 一行代替一个 LLMChain 类
    retriever | prompt | llm # 一行代替一个 RetrievalQA 类

架构设计:
    Runnable[Input, Output]
        ├── invoke(input, config) → Output     # 同步执行
        ├── ainvoke(input, config) → Output    # 异步执行
        ├── __or__(other) → RunnableSequence   # a | b
        ├── __ror__(other) → RunnableSequence  # non-runnable | a
        └── pipe(*others) → RunnableSequence   # a.pipe(b, c)

对比官方 LangChain:
    官方 Runnable 还实现了 batch / stream / transform / assign /
    with_fallbacks / with_retry / with_types 等数十个方法。
    本教学版聚焦 invoke + ainvoke + |，保留 LCEL 最核心的语义。
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    pass

# 类型变量：Input 是输入类型，Output 是输出类型
Input = TypeVar("Input")
Output = TypeVar("Output")

# 运行配置：目前仅支持 {"callbacks": CallbackManager | handler | list}
# 对比官方版：官方的 RunnableConfig 含 tags/metadata/run_name/max_concurrency 等
RunnableConfig = dict[str, Any]


class Runnable(Generic[Input, Output]):
    """所有组件的统一接口。

    任何继承 ``Runnable`` 的类都可以用 ``|`` 运算符组合::

        chain = prompt | llm | parser
        result = chain.invoke({"topic": "猫"})

    核心方法:
        - :meth:`invoke`  — 同步执行（子类必须实现）
        - :meth:`ainvoke` — 异步执行（默认包装同步版本）

    组合运算符:
        - ``a | b``      → ``RunnableSequence(a, b)``
        - ``a.pipe(b)``  → 等价于 ``a | b``
    """

    def invoke(self, input: Input, config: RunnableConfig | None = None) -> Output:
        """同步执行：接收输入，返回输出。

        参数:
            input: 输入数据，具体类型由子类决定
            config: 运行配置，目前仅支持 ``{"callbacks": ...}``

        返回:
            执行结果

        抛出:
            NotImplementedError: 子类未实现此方法时
        """
        raise NotImplementedError(f"{type(self).__name__} 未实现 invoke 方法")

    async def ainvoke(
        self,
        input: Input,
        config: RunnableConfig | None = None,
    ) -> Output:
        """异步执行。

        默认实现：用 ``asyncio.to_thread`` 在线程池中运行同步 ``invoke``。
        子类可重写此方法以提供原生异步实现（如真正的异步 HTTP 请求）。

        这种"默认包装"设计的好处是：
        - 子类只需实现 ``invoke`` 就自动获得异步能力
        - 需要真正异步的子类（如 ChatOpenAI）可重写 ``ainvoke``
        """
        return await asyncio.to_thread(self.invoke, input, config)

    # ────────────────────────── 组合运算符 ──────────────────────────

    def __or__(self, other: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
        """管道运算符：``self | other`` → ``RunnableSequence``。

        这是 LCEL 的核心语法::

            chain = prompt | llm | parser

        若 ``other`` 不是 ``Runnable``，尝试用 ``RunnableLambda`` 包装。
        这使得普通函数也能参与管道::

            chain = llm | str.upper  # str.upper 被包装为 RunnableLambda
        """
        from mini_langchain.schema.runnable_lambda import RunnableLambda
        from mini_langchain.schema.runnable_sequence import RunnableSequence

        if not isinstance(other, Runnable):
            other = RunnableLambda(other)
        return RunnableSequence(self, other)

    def __ror__(self, other: Any) -> Runnable[Any, Any]:
        """反向管道：``other | self``。

        允许非 ``Runnable`` 对象出现在 ``|`` 左侧::

            {"context": retriever} | prompt | llm   # dict | Runnable
            "固定文本" | llm                          # str | Runnable
        """
        from mini_langchain.schema.runnable_lambda import RunnableLambda
        from mini_langchain.schema.runnable_sequence import RunnableSequence

        if isinstance(other, Runnable):
            return RunnableSequence(other, self)
        if isinstance(other, dict):
            from mini_langchain.schema.runnable_parallel import RunnableParallel

            return RunnableSequence(RunnableParallel(other), self)
        return RunnableSequence(RunnableLambda(other), self)

    def pipe(self, *others: Runnable[Any, Any] | Any) -> Runnable[Any, Any]:
        """链式方法：``self.pipe(a, b, c)`` 等价于 ``self | a | b | c``。

        与 ``|`` 运算符功能相同，适合在不支持运算符重载的环境中使用。
        """
        result: Runnable[Any, Any] = self
        for other in others:
            result = result | other
        return result

    # ────────────────────────── 辅助方法 ──────────────────────────

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
