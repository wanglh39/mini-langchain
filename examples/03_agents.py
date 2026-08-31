"""Agent 示例。

本示例展示 ReAct Agent 的推理-行动循环。
使用 FakeLLM + Calculator + FakeSearch, 无需任何 API Key 即可运行。

运行方式:
    uv run python examples/03_agents.py
"""

from __future__ import annotations

from mini_langchain.agents import AgentExecutor, ReActAgent
from mini_langchain.llms import FakeLLM
from mini_langchain.tools import Calculator, FakeSearch


def demo_calculator_agent() -> None:
    """1. 使用计算器工具的 Agent。"""
    print("【1】计算器 Agent")
    print("-" * 40)

    responses = [
        "Thought: 我需要计算 2 + 3\nAction: calculator[2 + 3]",
        "Thought: 结果是 5\nFinal Answer: 2 + 3 = 5",
    ]
    llm = FakeLLM(responses=responses)
    agent = ReActAgent(llm=llm, tools=[Calculator()])
    executor = AgentExecutor(agent)

    result = executor.invoke("2 + 3 等于多少？")
    print("  问题: 2 + 3 等于多少？")
    print(f"  回答: {result}")
    print(f"  中间步骤: {len(executor.intermediate_steps)} 步")
    print()


def demo_multi_tool_agent() -> None:
    """2. 多工具协作 Agent。"""
    print("【2】多工具协作 Agent")
    print("-" * 40)

    responses = [
        "Thought: 先搜索苹果价格\nAction: search[苹果价格]",
        "Thought: 苹果5元一个，计算3个总价\nAction: calculator[5 * 3]",
        "Thought: 3个苹果15元\nFinal Answer: 3个苹果总共15元",
    ]
    llm = FakeLLM(responses=responses)
    agent = ReActAgent(
        llm=llm,
        tools=[
            Calculator(),
            FakeSearch(results={"苹果价格": "5元一个"}),
        ],
    )
    executor = AgentExecutor(agent, max_iterations=5)

    result = executor.invoke("3个苹果多少钱？")
    print("  问题: 3个苹果多少钱？")
    print(f"  回答: {result}")
    print(f"  中间步骤: {len(executor.intermediate_steps)} 步")
    for i, (_thought, tool, obs) in enumerate(executor.intermediate_steps, 1):
        print(f"    步骤{i}: {tool} → {obs}")
    print()


def demo_direct_answer() -> None:
    """3. 无需工具直接回答。"""
    print("【3】直接回答（无需工具）")
    print("-" * 40)

    llm = FakeLLM(response_func=lambda p: "Thought: 不需要工具\nFinal Answer: 42")
    agent = ReActAgent(llm=llm, tools=[Calculator()])
    executor = AgentExecutor(agent)

    result = executor.invoke("生命的意义是什么？")
    print("  问题: 生命的意义是什么？")
    print(f"  回答: {result}")
    print(f"  中间步骤: {len(executor.intermediate_steps)} 步")
    print()


def main() -> None:
    print("=" * 50)
    print("Mini-LangChain Agent 示例")
    print("=" * 50)
    print()

    demo_calculator_agent()
    demo_multi_tool_agent()
    demo_direct_answer()

    print("=" * 50)
    print("Agent 示例完成!")


if __name__ == "__main__":
    main()
