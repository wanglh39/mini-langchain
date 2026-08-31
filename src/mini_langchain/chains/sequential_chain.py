"""SequentialChain —— 顺序链（旧版编排方式）。

设计动机:
    在 LCEL 出现之前，SequentialChain 是 LangChain 编排多步流程的主要方式。
    它维护一个**共享上下文字典**，每个链从字典中读取输入、写回输出。

    保留它的教学价值:
    1. 对比旧版 API 和 LCEL 的差异，理解设计进步
    2. 上下文字典模式在某些场景比管道更灵活
       （如某一步需要同时读取多个前序结果）

架构设计:
    SequentialChain(Runnable[dict, dict])
        ├── chains: list[Runnable]          # 顺序执行的链
        ├── input_variables: list[str]      # 初始输入的键
        ├── output_variables: list[str]     # 最终返回的键
        └── invoke(dict) → dict             # 执行并返回指定输出

    执行流程:
        context = {input_variables...}
        for chain in chains:
            output = chain.invoke(context)
            context.update(output)
        return {output_variables...}

对比 LCEL:
    LCEL: data 在管道中**线性流动**，前一步输出 = 后一步输入
    Sequential: data 在字典中**累积**，每步可读多个键、写多个键

    LCEL 更简洁: ``a | b | c``
    Sequential 更灵活: 每步可访问所有历史结果

    官方 LangChain 已将 SequentialChain 标记为 deprecated，
    推荐用 LCEL 替代。但在理解编排演进史上，它有重要教学价值。
"""

from __future__ import annotations

from typing import Any

from mini_langchain.schema.runnable import Runnable, RunnableConfig


class SequentialChain(Runnable[dict[str, Any], dict[str, Any]]):
    """顺序执行多个链，维护共享上下文字典。

    用法::

        seq = SequentialChain(
            chains=[chain1, chain2],
            input_variables=["question"],
            output_variables=["final_answer"],
        )
        result = seq.invoke({"question": "你好"})
        # {"final_answer": "..."}

    对比 LCEL::

        # SequentialChain 方式
        seq = SequentialChain(chains=[c1, c2], ...)
        result = seq.invoke(input)

        # LCEL 方式（推荐）
        chain = c1 | c2
        result = chain.invoke(input)
    """

    def __init__(
        self,
        chains: list[Runnable[Any, Any]],
        input_variables: list[str],
        output_variables: list[str],
    ) -> None:
        if not chains:
            raise ValueError("SequentialChain 至少需要一个链")
        self.chains: list[Runnable[Any, Any]] = chains
        self.input_variables: list[str] = input_variables
        self.output_variables: list[str] = output_variables

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """顺序执行所有链，累积上下文，返回指定输出。

        执行流程:
        1. 用 input_variables 从输入中提取初始上下文
        2. 依次执行每个链，将输出更新到上下文
        3. 用 output_variables 从上下文中提取最终结果
        """
        # 1. 初始化上下文
        context: dict[str, Any] = {k: input[k] for k in self.input_variables}

        # 2. 依次执行链，累积结果
        for chain in self.chains:
            output = chain.invoke(context, config)
            if isinstance(output, dict):
                context.update(output)
            else:
                # 非 dict 输出存入 "output" 键
                context["output"] = output

        # 3. 提取指定输出
        return {k: context[k] for k in self.output_variables}

    def __repr__(self) -> str:
        return f"SequentialChain(chains={len(self.chains)})"
