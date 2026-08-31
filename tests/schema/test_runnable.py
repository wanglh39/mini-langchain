"""Runnable 与 LCEL 核心测试。

覆盖:
    - Runnable 基本 invoke / ainvoke
    - | 运算符组合
    - RunnableSequence 展平
    - RunnableLambda 函数包装
    - RunnableParallel 并行
    - RunnablePassthrough 透传
    - pipe 链式方法
    - dict | Runnable 语法
"""

from __future__ import annotations

import asyncio

import pytest

from mini_langchain.schema import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)

# ────────────────────────── Runnable 基硎 ──────────────────────────


class TestRunnableBasic:
    """Runnable 基类行为测试。"""

    def test_invoke_not_implemented(self) -> None:
        """未实现 invoke 的 Runnable 应抛出 NotImplementedError。"""
        runnable = Runnable()
        with pytest.raises(NotImplementedError):
            runnable.invoke("test")

    def test_ainvoke_wraps_sync(self) -> None:
        """ainvoke 默认包装同步 invoke。"""

        class Double(Runnable[int, int]):
            def invoke(self, input, config=None):
                return input * 2

        d = Double()
        result = asyncio.run(d.ainvoke(21))
        assert result == 42

    def test_repr(self) -> None:
        """Runnable 的默认 repr。"""

        class MyRunnable(Runnable[str, str]):
            def invoke(self, input, config=None):
                return input

        assert repr(MyRunnable()) == "MyRunnable()"


# ────────────────────────── RunnableLambda ──────────────────────────


class TestRunnableLambda:
    """RunnableLambda 测试。"""

    def test_basic_invoke(self) -> None:
        upper = RunnableLambda(str.upper)
        assert upper.invoke("hello") == "HELLO"

    def test_custom_function(self) -> None:
        def square(x):
            return x**2

        sq = RunnableLambda(square)
        assert sq.invoke(5) == 25

    def test_in_pipe(self) -> None:
        chain = RunnableLambda(str.upper) | RunnableLambda(str.lower)
        assert chain.invoke("HeLLo") == "hello"

    def test_auto_wrap_in_pipe(self) -> None:
        """普通函数在 | 右侧自动包装为 RunnableLambda。"""
        chain = RunnableLambda(str.upper) | str.lower
        assert chain.invoke("HeLLo") == "hello"

    def test_async_function(self) -> None:
        async def async_upper(x):
            return x.upper()

        runner = RunnableLambda(async_upper)
        result = asyncio.run(runner.ainvoke("hello"))
        assert result == "HELLO"

    def test_repr(self) -> None:
        runner = RunnableLambda(str.upper)
        assert "RunnableLambda" in repr(runner)


# ────────────────────────── RunnableSequence ──────────────────────────


class TestRunnableSequence:
    """RunnableSequence 与 | 运算符测试。"""

    def test_basic_pipe(self) -> None:
        """a | b 基本组合。"""
        a = RunnableLambda(lambda x: x + 1)
        b = RunnableLambda(lambda x: x * 2)
        chain = a | b
        assert chain.invoke(3) == 8  # (3+1)*2

    def test_three_step_chain(self) -> None:
        """a | b | c 三步链。"""
        a = RunnableLambda(lambda x: x + 1)
        b = RunnableLambda(lambda x: x * 2)
        c = RunnableLambda(lambda x: x - 3)
        chain = a | b | c
        assert chain.invoke(3) == 5  # ((3+1)*2)-3

    def test_flatten(self) -> None:
        """(a | b) | c 展平为 RunnableSequence(a, b, c)。"""
        a = RunnableLambda(lambda x: x + 1)
        b = RunnableLambda(lambda x: x * 2)
        c = RunnableLambda(lambda x: x**2)

        chain = a | b | c
        assert isinstance(chain, RunnableSequence)
        assert len(chain.steps) == 3  # 展平为 3 步，而非嵌套

    def test_pipe_method(self) -> None:
        """pipe 方法等价于 | 运算符。"""
        a = RunnableLambda(lambda x: x + 1)
        b = RunnableLambda(lambda x: x * 2)
        c = RunnableLambda(lambda x: x - 3)

        chain1 = a | b | c
        chain2 = a.pipe(b, c)
        assert chain1.invoke(5) == chain2.invoke(5)

    def test_min_steps_validation(self) -> None:
        """RunnableSequence 至少需要 2 个步骤。"""
        with pytest.raises(ValueError, match="至少需要 2"):
            RunnableSequence(RunnableLambda(lambda x: x))

    def test_async_chain(self) -> None:
        a = RunnableLambda(lambda x: x + 1)
        b = RunnableLambda(lambda x: x * 2)
        chain = a | b
        result = asyncio.run(chain.ainvoke(10))
        assert result == 22

    def test_repr_shows_steps(self) -> None:
        a = RunnableLambda(lambda x: x)
        b = RunnableLambda(str.upper)
        chain = a | b
        assert "|" in repr(chain)


# ────────────────────────── RunnableParallel ──────────────────────────


class TestRunnableParallel:
    """RunnableParallel 测试。"""

    def test_basic_parallel(self) -> None:
        parallel = RunnableParallel(
            upper=RunnableLambda(str.upper),
            lower=RunnableLambda(str.lower),
        )
        result = parallel.invoke("Hello")
        assert result == {"upper": "HELLO", "lower": "hello"}

    def test_auto_wrap_values(self) -> None:
        """非 Runnable 值自动包装为 RunnableLambda。"""
        parallel = RunnableParallel(length=len, raw=str)
        result = parallel.invoke("abc")
        assert result == {"length": 3, "raw": "abc"}

    def test_with_passthrough(self) -> None:
        """RunnableParallel + Passthrough 保留原始输入。"""
        parallel = RunnableParallel(
            original=RunnablePassthrough(),
            upper=RunnableLambda(str.upper),
        )
        result = parallel.invoke("hello")
        assert result == {"original": "hello", "upper": "HELLO"}

    def test_empty_validation(self) -> None:
        with pytest.raises(ValueError, match="至少需要一个"):
            RunnableParallel()

    def test_in_pipe(self) -> None:
        """Parallel | 后续链。"""
        parallel = RunnableParallel(
            a=RunnableLambda(lambda x: x + 1),
            b=RunnableLambda(lambda x: x * 2),
        )
        chain = parallel | RunnableLambda(lambda d: d["a"] + d["b"])
        assert chain.invoke(3) == 10  # (3+1) + (3*2)

    def test_async_parallel(self) -> None:
        parallel = RunnableParallel(
            a=RunnableLambda(lambda x: x + 1),
            b=RunnableLambda(lambda x: x * 2),
        )
        result = asyncio.run(parallel.ainvoke(5))
        assert result == {"a": 6, "b": 10}


# ────────────────────────── RunnablePassthrough ──────────────────────────


class TestRunnablePassthrough:
    """RunnablePassthrough 测试。"""

    def test_passthrough(self) -> None:
        pt = RunnablePassthrough()
        assert pt.invoke("anything") == "anything"
        assert pt.invoke(42) == 42
        assert pt.invoke({"key": "value"}) == {"key": "value"}

    def test_in_parallel(self) -> None:
        parallel = RunnableParallel(
            raw=RunnablePassthrough(),
            processed=RunnableLambda(str.upper),
        )
        result = parallel.invoke("hello")
        assert result == {"raw": "hello", "processed": "HELLO"}


# ────────────────────────── dict | Runnable 语法 ──────────────────────────


class TestDictPipeSyntax:
    """dict | Runnable 语法糖测试。"""

    def test_dict_pipe_runnable(self) -> None:
        """dict | runnable 自动包装为 RunnableParallel。"""
        chain = {"upper": str.upper, "lower": str.lower} | RunnableLambda(
            lambda d: d["upper"] + d["lower"]
        )
        result = chain.invoke("Hello")
        assert result == "HELLOhello"

    def test_dict_with_runnable_values(self) -> None:
        chain = {
            "raw": RunnablePassthrough(),
            "upper": RunnableLambda(str.upper),
        } | RunnableLambda(lambda d: f"{d['raw']} → {d['upper']}")
        result = chain.invoke("hi")
        assert result == "hi → HI"
