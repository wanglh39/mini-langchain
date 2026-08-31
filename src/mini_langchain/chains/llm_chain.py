"""LLMChain —— Prompt + LLM + OutputParser 的封装。

设计动机:
    LLMChain 是旧版 LangChain 最核心的类，组合了三个最常用的组件:
    1. PromptTemplate — 将变量格式化为提示词
    2. LLM — 调用模型生成回复
    3. OutputParser — 将回复结构化

    在 LCEL 时代，LLMChain 退化为**语法糖**——
    它的内部实现就是 ``prompt | llm | parser``。

    保留它的教学价值:
    - 对比旧版 API 和 LCEL 的差异
    - 为从旧版 LangChain 迁移的用户提供熟悉接口
    - 展示"LCEL 让专门的 Chain 子类变得不必要"这一设计进步

架构设计:
    LLMChain(Runnable[dict, Any])
        ├── prompt: PromptTemplate      # 提示词模板
        ├── llm: BaseLLM                # 模型
        ├── output_parser: BaseOutputParser  # 输出解析器
        └── _chain = prompt | llm | parser   # 内部用 LCEL 实现

对比官方 LangChain:
    官方版 LLMChain 有 ~200 行代码（含回调、内存、停止条件等）。
    本教学版仅 30 行，因为 LCEL 已经处理了组合逻辑。
    这正是 LCEL 的设计目标：让专门的 Chain 类变得精简甚至不必要。
"""

from __future__ import annotations

from typing import Any

from mini_langchain.llms.base import BaseLLM
from mini_langchain.prompts.base import PromptTemplate
from mini_langchain.schema.output_parser import BaseOutputParser, StrOutputParser
from mini_langchain.schema.runnable import Runnable, RunnableConfig


class LLMChain(Runnable[dict[str, Any], Any]):
    """Prompt + LLM + OutputParser 的封装。

    用法::

        from mini_langchain.prompts import PromptTemplate
        from mini_langchain.llms import FakeLLM
        from mini_langchain.chains import LLMChain

        chain = LLMChain(
            prompt=PromptTemplate("讲一个关于{topic}的笑话"),
            llm=FakeLLM(response_func=lambda p: f"笑话: {p}"),
        )
        result = chain.invoke({"topic": "猫"})

    等价的 LCEL 写法（推荐）::

        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"topic": "猫"})
    """

    def __init__(
        self,
        prompt: PromptTemplate,
        llm: BaseLLM,
        output_parser: BaseOutputParser[Any] | None = None,
    ) -> None:
        self.prompt = prompt
        self.llm = llm
        self.output_parser: BaseOutputParser[Any] = output_parser or StrOutputParser()
        # 内部用 LCEL 组合——这就是 LLMChain 的全部执行逻辑
        self._chain: Runnable[Any, Any] = prompt | llm | self.output_parser

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> Any:
        """执行链：prompt → llm → parser。

        等价于 ``(prompt | llm | parser).invoke(input)``。
        """
        return self._chain.invoke(input, config)

    async def ainvoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> Any:
        """异步执行链。"""
        return await self._chain.ainvoke(input, config)

    @property
    def input_keys(self) -> list[str]:
        """链的输入变量名（来自 prompt）。"""
        return self.prompt.input_variables

    def __repr__(self) -> str:
        return f"LLMChain(prompt={self.prompt!r}, llm={self.llm!r})"
