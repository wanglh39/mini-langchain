"""BaseTool 与内置工具测试。"""

from __future__ import annotations

from mini_langchain.tools import BaseTool, Calculator, FakeSearch, Tool


class TestBaseTool:
    """BaseTool 抽象基类测试。"""

    def test_default_name(self) -> None:
        class MyTool(BaseTool):
            def _run(self, input: str) -> str:
                return input

        tool = MyTool()
        assert tool.name == "MyTool"

    def test_default_description(self) -> None:
        class MyTool(BaseTool):
            def _run(self, input: str) -> str:
                return input

        tool = MyTool()
        assert tool.description == ""

    def test_invoke(self) -> None:
        class EchoTool(BaseTool):
            def _run(self, input: str) -> str:
                return f"echo: {input}"

        tool = EchoTool()
        assert tool.invoke("hello") == "echo: hello"

    def test_not_implemented(self) -> None:
        tool = BaseTool()
        try:
            tool.invoke("test")
            raise AssertionError("应抛出 NotImplementedError")
        except NotImplementedError:
            pass

    def test_repr(self) -> None:
        class MyTool(BaseTool):
            @property
            def description(self) -> str:
                return "测试工具"

            def _run(self, input: str) -> str:
                return input

        r = repr(MyTool())
        assert "MyTool" in r
        assert "测试工具" in r


class TestTool:
    """Tool 便捷类测试。"""

    def test_basic(self) -> None:
        tool = Tool(
            name="search",
            description="搜索引擎",
            func=lambda x: f"结果: {x}",
        )
        assert tool.name == "search"
        assert tool.description == "搜索引擎"
        assert tool.invoke("天气") == "结果: 天气"

    def test_is_base_tool(self) -> None:
        tool = Tool("t", "d", lambda x: x)
        assert isinstance(tool, BaseTool)

    def test_repr(self) -> None:
        tool = Tool("search", "搜索引擎", lambda x: x)
        assert "search" in repr(tool)


class TestCalculator:
    """Calculator 测试。"""

    def test_basic_addition(self) -> None:
        calc = Calculator()
        assert calc.invoke("2 + 3") == "5"

    def test_multiplication(self) -> None:
        calc = Calculator()
        assert calc.invoke("3 * 4") == "12"

    def test_complex_expression(self) -> None:
        calc = Calculator()
        assert calc.invoke("2 + 3 * 4") == "14"

    def test_division(self) -> None:
        calc = Calculator()
        result = calc.invoke("10 / 3")
        assert "3.33" in result

    def test_power(self) -> None:
        calc = Calculator()
        assert calc.invoke("2 ^ 3") == "8"

    def test_invalid_character(self) -> None:
        calc = Calculator()
        result = calc.invoke("import os")
        assert "错误" in result

    def test_division_by_zero(self) -> None:
        calc = Calculator()
        result = calc.invoke("1 / 0")
        assert "错误" in result

    def test_name_and_description(self) -> None:
        calc = Calculator()
        assert calc.name == "calculator"
        assert "数学" in calc.description


class TestFakeSearch:
    """FakeSearch 测试。"""

    def test_default(self) -> None:
        search = FakeSearch()
        result = search.invoke("天气")
        assert "天气" in result

    def test_preset_results(self) -> None:
        search = FakeSearch(results={"天气": "今天晴天"})
        assert search.invoke("天气") == "今天晴天"

    def test_no_preset_match(self) -> None:
        search = FakeSearch(results={"天气": "今天晴天"})
        result = search.invoke("新闻")
        assert "新闻" in result

    def test_name_and_description(self) -> None:
        search = FakeSearch()
        assert search.name == "search"
        assert "搜索" in search.description
