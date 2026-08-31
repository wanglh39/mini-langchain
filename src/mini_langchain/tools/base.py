"""BaseTool —— 工具抽象与内置工具。

设计动机:
    Agent 的核心能力是**调用工具**。Tool 是 Agent 与外部世界交互的接口：
    - 计算器：数学运算
    - 搜索引擎：信息检索
    - 数据库查询：数据获取
    - API 调用：外部服务

    所有工具统一为 ``str → str`` 接口：
    - 输入：自然语言或结构化参数的字符串表示
    - 输出：工具执行结果的字符串表示

    这使得 LLM 可以通过文本推理来选择和调用工具。

架构设计:
    BaseTool(Runnable[str, str])
        ├── name: str                    # 工具名称（LLM 用它引用工具）
        ├── description: str             # 工具描述（LLM 用它理解工具用途）
        ├── _run(input: str) → str       # 子类实现：实际执行逻辑
        └── invoke(input) → str          # 模板方法：调用 _run

    Tool(BaseTool)                      # 便捷类：从函数构建工具
    Calculator(BaseTool)                # 数学计算器
    FakeSearch(BaseTool)                # 模拟搜索引擎

对比官方 LangChain:
    官方版 Tool 支持 args_schema (Pydantic)、异步、流式、
    错误处理、人工审批等。本教学版仅保留 str→str 核心接口。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    pass


class BaseTool(Runnable[str, str]):
    """工具抽象基类。

    子类需实现 :meth:`_run` 方法，并提供 name 和 description 属性::

        class MyTool(BaseTool):
            @property
            def name(self) -> str:
                return "my_tool"

            @property
            def description(self) -> str:
                return "用于做某事的工具"

            def _run(self, input: str) -> str:
                return do_something(input)
    """

    @property
    def name(self) -> str:
        """工具名称，LLM 通过它引用此工具。"""
        return type(self).__name__

    @property
    def description(self) -> str:
        """工具描述，LLM 通过它理解工具用途。"""
        return ""

    def _run(self, input: str) -> str:
        """实际执行工具逻辑，子类必须实现。"""
        raise NotImplementedError

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
    ) -> str:
        """执行工具。"""
        return self._run(input)

    def __repr__(self) -> str:
        return f"{self.name}(description={self.description!r})"


class Tool(BaseTool):
    """从函数便捷构建工具。

    用法::

        def search_func(query: str) -> str:
            return f"搜索结果: {query}"

        search_tool = Tool(name="search", description="搜索引擎", func=search_func)
        result = search_tool.invoke("天气")
    """

    def __init__(
        self,
        name: str,
        description: str,
        func: Callable[[str], str],
    ) -> None:
        self._name = name
        self._description = description
        self._func = func

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    def _run(self, input: str) -> str:
        return self._func(input)


class Calculator(BaseTool):
    """数学计算器工具。

    安全地评估数学表达式，仅允许数字和基本运算符。

    用法::

        calc = Calculator()
        calc.invoke("2 + 3 * 4")  # "14"
        calc.invoke("10 / 3")     # "3.3333..."
    """

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "数学计算器。输入数学表达式，返回计算结果。如: 2 + 3 * 4"

    def _run(self, input: str) -> str:
        """安全评估数学表达式。"""
        expr = input.strip()

        if not re.match(r"^[\d\s+\-*/().,%^]+$", expr):
            return f"错误: 表达式包含非法字符: {expr}"

        try:
            expr_py = expr.replace("^", "**").replace("%", "/100*")
            result = eval(expr_py, {"__builtins__": {}}, {})
            if isinstance(result, float) and result.is_integer():
                return str(int(result))
            return str(result)
        except Exception as e:
            return f"错误: {e}"


class FakeSearch(BaseTool):
    """模拟搜索引擎工具。

    返回预设结果或简单回显，用于教学演示。

    用法::

        search = FakeSearch()
        search.invoke("天气")  # "搜索结果: 天气"
    """

    def __init__(self, results: dict[str, str] | None = None) -> None:
        self._results = results or {}

    @property
    def name(self) -> str:
        return "search"

    @property
    def description(self) -> str:
        return "搜索引擎。输入搜索关键词，返回搜索结果。"

    def _run(self, input: str) -> str:
        query = input.strip()
        if query in self._results:
            return self._results[query]
        return f"搜索结果: {query}"
