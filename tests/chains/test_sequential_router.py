"""SequentialChain 与 RouterChain 测试。"""

from __future__ import annotations

import pytest

from mini_langchain.chains import RouterChain, SequentialChain
from mini_langchain.llms import FakeLLM
from mini_langchain.prompts import PromptTemplate
from mini_langchain.schema import RunnableLambda


class TestSequentialChain:
    """SequentialChain 测试。"""

    def test_basic(self) -> None:
        """基本顺序执行。"""
        step1 = RunnableLambda(lambda ctx: {"greeting": f"你好{ctx['name']}"})
        step2 = RunnableLambda(lambda ctx: {"result": f"{ctx['greeting']}，欢迎！"})

        seq = SequentialChain(
            chains=[step1, step2],
            input_variables=["name"],
            output_variables=["result"],
        )
        result = seq.invoke({"name": "小明"})
        assert result == {"result": "你好小明，欢迎！"}

    def test_context_accumulation(self) -> None:
        """上下文累积：每步可读取所有前序结果。"""
        step1 = RunnableLambda(lambda ctx: {"a": ctx["x"] + 1})
        step2 = RunnableLambda(lambda ctx: {"b": ctx["x"] * 2})
        step3 = RunnableLambda(lambda ctx: {"c": ctx["a"] + ctx["b"]})  # 读取 a 和 b

        seq = SequentialChain(
            chains=[step1, step2, step3],
            input_variables=["x"],
            output_variables=["a", "b", "c"],
        )
        result = seq.invoke({"x": 3})
        assert result == {"a": 4, "b": 6, "c": 10}

    def test_with_llm_chain(self) -> None:
        """与 LLMChain 配合使用。"""
        from mini_langchain.chains import LLMChain

        chain1 = LLMChain(
            prompt=PromptTemplate("翻译: {text}"),
            llm=FakeLLM(response_func=lambda p: f"已翻译: {p}"),
        )
        chain2 = LLMChain(
            prompt=PromptTemplate("总结: {output}"),
            llm=FakeLLM(response_func=lambda p: f"已总结: {p}"),
        )

        seq = SequentialChain(
            chains=[chain1, chain2],
            input_variables=["text"],
            output_variables=["output"],
        )
        result = seq.invoke({"text": "hello"})
        assert "已总结" in result["output"]

    def test_empty_chains(self) -> None:
        with pytest.raises(ValueError, match="至少需要一个"):
            SequentialChain(chains=[], input_variables=[], output_variables=[])

    def test_compare_with_lcel(self) -> None:
        """SequentialChain 与 LCEL 结果一致（简单场景）。"""
        step1 = RunnableLambda(lambda x: x + 1)
        step2 = RunnableLambda(lambda x: x * 2)

        # SequentialChain 方式
        seq = SequentialChain(
            chains=[
                RunnableLambda(lambda ctx: {"val": ctx["x"] + 1}),
                RunnableLambda(lambda ctx: {"val": ctx["val"] * 2}),
            ],
            input_variables=["x"],
            output_variables=["val"],
        )
        seq_result = seq.invoke({"x": 3})

        # LCEL 方式
        lcel_result = (step1 | step2).invoke(3)

        assert seq_result["val"] == lcel_result

    def test_repr(self) -> None:
        seq = SequentialChain(
            chains=[RunnableLambda(lambda x: x)],
            input_variables=["x"],
            output_variables=["x"],
        )
        assert "SequentialChain" in repr(seq)


class TestRouterChain:
    """RouterChain 测试。"""

    def test_basic_routing(self) -> None:
        """基本路由。"""
        math_chain = RunnableLambda(lambda x: f"数学: {x['question']}")
        chat_chain = RunnableLambda(lambda x: f"聊天: {x['question']}")

        router = RouterChain(
            routes={"math": math_chain, "chat": chat_chain},
            router_func=lambda x: "math" if "计算" in x["question"] else "chat",
        )

        assert "数学" in router.invoke({"question": "计算 1+1"})
        assert "聊天" in router.invoke({"question": "你好"})

    def test_default_route(self) -> None:
        """默认路由兜底。"""
        chain_a = RunnableLambda(lambda x: "A")
        chain_b = RunnableLambda(lambda x: "B")

        router = RouterChain(
            routes={"a": chain_a, "default": chain_b},
            router_func=lambda x: x.get("type", "unknown"),
            default_key="default",
        )

        assert router.invoke({"type": "a"}) == "A"
        assert router.invoke({"type": "unknown"}) == "B"

    def test_no_match_no_default(self) -> None:
        """未匹配且无默认路由时抛出 KeyError。"""
        router = RouterChain(
            routes={"a": RunnableLambda(lambda x: "A")},
            router_func=lambda x: "b",  # 返回不存在的键
        )
        with pytest.raises(KeyError, match="路由键"):
            router.invoke({})

    def test_with_llm_chains(self) -> None:
        """与 LLM 链配合使用。"""
        from mini_langchain.schema import StrOutputParser

        math_chain = (
            PromptTemplate("计算: {question}")
            | FakeLLM(response_func=str.upper)
            | StrOutputParser()
        )
        chat_chain = (
            PromptTemplate("聊天: {question}")
            | FakeLLM(response_func=str.lower)
            | StrOutputParser()
        )

        router = RouterChain(
            routes={"math": math_chain, "chat": chat_chain},
            router_func=lambda x: "math" if any(c.isdigit() for c in x["question"]) else "chat",
        )

        math_result = router.invoke({"question": "1+1等于几"})
        chat_result = router.invoke({"question": "你好吗"})

        assert "计算" in math_result
        assert "聊天" in chat_result

    def test_empty_routes(self) -> None:
        with pytest.raises(ValueError, match="至少需要一条"):
            RouterChain(routes={}, router_func=lambda x: "a")

    def test_repr(self) -> None:
        router = RouterChain(
            routes={"a": RunnableLambda(lambda x: x)},
            router_func=lambda x: "a",
        )
        assert "RouterChain" in repr(router)
        assert "a" in repr(router)
