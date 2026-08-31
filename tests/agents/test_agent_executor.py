"""AgentExecutor 测试。"""

from __future__ import annotations

import asyncio

from mini_langchain.agents import AgentExecutor, ReActAgent
from mini_langchain.llms import FakeLLM
from mini_langchain.tools import Calculator, FakeSearch


class TestAgentExecutor:
    """AgentExecutor 测试。"""

    def test_direct_final_answer(self) -> None:
        """LLM 直接给出最终答案，无需调用工具。"""
        llm = FakeLLM(response_func=lambda prompt: "Thought: 不需要工具\nFinal Answer: 42")
        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent)
        result = executor.invoke("生命的意义是什么？")
        assert result == "42"

    def test_one_tool_call(self) -> None:
        """LLM 调用一次工具后给出答案。"""
        responses = [
            "Thought: 我需要计算\nAction: calculator[2 + 3]",
            "Thought: 答案是5\nFinal Answer: 5",
        ]
        llm = FakeLLM(responses=responses)
        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent)
        result = executor.invoke("2+3=?")
        assert result == "5"

    def test_multiple_tool_calls(self) -> None:
        """LLM 调用多次工具后给出答案。"""
        responses = [
            "Thought: 先算加法\nAction: calculator[2 + 3]",
            "Thought: 再算乘法\nAction: calculator[5 * 4]",
            "Thought: 最终答案是20\nFinal Answer: 20",
        ]
        llm = FakeLLM(responses=responses)
        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent, max_iterations=5)
        result = executor.invoke("(2+3)*4=?")
        assert result == "20"

    def test_search_then_answer(self) -> None:
        """先搜索再回答。"""
        responses = [
            "Thought: 我需要搜索\nAction: search[天气]",
            "Thought: 根据搜索结果\nFinal Answer: 今天晴天",
        ]
        llm = FakeLLM(responses=responses)
        agent = ReActAgent(llm=llm, tools=[FakeSearch()])
        executor = AgentExecutor(agent)
        result = executor.invoke("天气怎么样？")
        assert result == "今天晴天"

    def test_max_iterations(self) -> None:
        """超过最大迭代次数。"""
        llm = FakeLLM(response_func=lambda prompt: "Thought: 继续计算\nAction: calculator[1 + 1]")
        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent, max_iterations=3)
        result = executor.invoke("无限循环")
        assert "最大迭代次数" in result

    def test_unknown_tool(self) -> None:
        """LLM 调用不存在的工具。"""
        responses = [
            "Thought: 调用未知工具\nAction: unknown_tool[test]",
            "Thought: 工具不存在\nFinal Answer: 无法完成",
        ]
        llm = FakeLLM(responses=responses)
        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent)
        result = executor.invoke("测试")
        assert result == "无法完成"

    def test_intermediate_steps(self) -> None:
        """检查中间步骤记录。"""
        responses = [
            "Thought: 计算\nAction: calculator[2 + 3]",
            "Thought: 完成\nFinal Answer: 5",
        ]
        llm = FakeLLM(responses=responses)
        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent)
        executor.invoke("2+3=?")
        assert len(executor.intermediate_steps) == 1
        thought, tool_name, observation = executor.intermediate_steps[0]
        assert tool_name == "calculator"
        assert "5" in observation

    def test_repr(self) -> None:
        agent = ReActAgent(llm=FakeLLM(), tools=[])
        executor = AgentExecutor(agent, max_iterations=3)
        r = repr(executor)
        assert "3" in r
        assert "AgentExecutor" in r

    def test_async_invoke(self) -> None:
        """异步执行。"""
        llm = FakeLLM(response_func=lambda prompt: "Thought: 直接回答\nFinal Answer: ok")
        agent = ReActAgent(llm=llm, tools=[])
        executor = AgentExecutor(agent)
        result = asyncio.run(executor.ainvoke("测试"))
        assert result == "ok"
