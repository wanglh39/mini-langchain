"""ReActAgent 测试。"""

from __future__ import annotations

from mini_langchain.agents import AgentAction, ReActAgent
from mini_langchain.llms import FakeLLM
from mini_langchain.tools import Calculator, FakeSearch


class TestAgentAction:
    """AgentAction 数据类测试。"""

    def test_default(self) -> None:
        action = AgentAction()
        assert action.tool_name is None
        assert action.tool_input == ""
        assert action.final_answer is None
        assert action.thought == ""

    def test_tool_action(self) -> None:
        action = AgentAction(tool_name="search", tool_input="天气")
        assert action.tool_name == "search"
        assert action.final_answer is None

    def test_final_answer(self) -> None:
        action = AgentAction(final_answer="25度")
        assert action.final_answer == "25度"
        assert action.tool_name is None


class TestReActAgent:
    """ReActAgent 测试。"""

    def test_tools_description(self) -> None:
        agent = ReActAgent(
            llm=FakeLLM(),
            tools=[Calculator(), FakeSearch()],
        )
        desc = agent.tools_description
        assert "calculator" in desc
        assert "search" in desc

    def test_build_prompt(self) -> None:
        agent = ReActAgent(
            llm=FakeLLM(),
            tools=[Calculator()],
        )
        prompt = agent.build_prompt("2+3=?", scratchpad="")
        assert "2+3=?" in prompt
        assert "calculator" in prompt
        assert "Thought" in prompt
        assert "Action" in prompt
        assert "Final Answer" in prompt

    def test_build_prompt_with_scratchpad(self) -> None:
        agent = ReActAgent(
            llm=FakeLLM(),
            tools=[Calculator()],
        )
        scratchpad = "Thought: 我需要计算\nAction: calculator[2+3]\nObservation: 5\n"
        prompt = agent.build_prompt("2+3=?", scratchpad=scratchpad)
        assert "我需要计算" in prompt
        assert "Observation: 5" in prompt

    def test_parse_final_answer(self) -> None:
        agent = ReActAgent(llm=FakeLLM(), tools=[])
        text = "Thought: 我知道了\nFinal Answer: 42"
        action = agent.parse_output(text)
        assert action.final_answer == "42"
        assert action.tool_name is None

    def test_parse_action(self) -> None:
        agent = ReActAgent(llm=FakeLLM(), tools=[Calculator()])
        text = "Thought: 我需要计算\nAction: calculator[2 + 3]"
        action = agent.parse_output(text)
        assert action.tool_name == "calculator"
        assert action.tool_input == "2 + 3"
        assert action.final_answer is None

    def test_parse_action_with_chinese_input(self) -> None:
        agent = ReActAgent(llm=FakeLLM(), tools=[FakeSearch()])
        text = "Thought: 搜索天气\nAction: search[今天天气]"
        action = agent.parse_output(text)
        assert action.tool_name == "search"
        assert action.tool_input == "今天天气"

    def test_parse_unparseable(self) -> None:
        agent = ReActAgent(llm=FakeLLM(), tools=[])
        text = "这是一段无法解析的文本"
        action = agent.parse_output(text)
        assert action.final_answer is not None

    def test_get_tool(self) -> None:
        calc = Calculator()
        search = FakeSearch()
        agent = ReActAgent(llm=FakeLLM(), tools=[calc, search])
        assert agent.get_tool("calculator") is calc
        assert agent.get_tool("search") is search
        assert agent.get_tool("unknown") is None

    def test_repr(self) -> None:
        agent = ReActAgent(llm=FakeLLM(), tools=[Calculator()])
        r = repr(agent)
        assert "ReActAgent" in r
        assert "1" in r
