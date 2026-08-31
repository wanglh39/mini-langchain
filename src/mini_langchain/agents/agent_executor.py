"""AgentExecutor —— 代理执行器。

设计动机:
    ReActAgent 知道**如何决定下一步**（构建提示词、解析输出），
    但不知道**如何驱动循环**。AgentExecutor 填补这个角色：

    1. 调用 Agent 生成提示词
    2. 调用 LLM 获取回复
    3. 解析回复 → AgentAction
    4. 若是最终答案 → 返回
    5. 若是工具调用 → 执行工具，拼接 Observation，回到步骤 1
    6. 超过最大迭代次数 → 返回当前状态

    这种 Agent / Executor 分离是官方 LangChain 的核心架构：
    - Agent: 决策者（决定下一步做什么）
    - Executor: 执行者（驱动循环、处理异常、限制迭代）

架构设计:
    AgentExecutor(Runnable[str, str])
        ├── agent: ReActAgent               # 决策者
        ├── max_iterations: int             # 最大循环次数
        └── invoke(question) → str          # 驱动循环

对比官方 LangChain:
    官方版有完整的异常处理、回调集成、异步支持、
    early stopping、return_intermediate_steps 等。
    本教学版仅保留核心循环。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    from mini_langchain.agents.react import ReActAgent


class AgentExecutor(Runnable[str, str]):
    """代理执行器，驱动 ReAct 循环。

    用法::

        from mini_langchain.agents import ReActAgent, AgentExecutor

        agent = ReActAgent(llm=llm, tools=[Calculator()])
        executor = AgentExecutor(agent, max_iterations=5)
        result = executor.invoke("2 + 3 等于多少？")
    """

    def __init__(
        self,
        agent: ReActAgent,
        max_iterations: int = 5,
    ) -> None:
        self.agent = agent
        self.max_iterations = max_iterations
        self._intermediate_steps: list[tuple[str, str, str]] = []

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
    ) -> str:
        """驱动 ReAct 循环。

        参数:
            input: 用户问题
            config: 回调配置（未使用）

        返回:
            最终答案
        """
        scratchpad = ""
        self._intermediate_steps = []

        for _iteration in range(self.max_iterations):
            prompt = self.agent.build_prompt(input, scratchpad)
            llm_output = self.agent.llm.invoke(prompt, config)
            action = self.agent.parse_output(llm_output)

            if action.final_answer is not None:
                return action.final_answer

            if action.tool_name is not None:
                tool = self.agent.get_tool(action.tool_name)
                if tool is None:
                    observation = f"错误: 未知工具 '{action.tool_name}'"
                else:
                    try:
                        observation = tool.invoke(action.tool_input, config)
                    except Exception as e:
                        observation = f"错误: {e}"

                scratchpad += f"Thought: {action.thought}\n"
                scratchpad += f"Action: {action.tool_name}[{action.tool_input}]\n"
                scratchpad += f"Observation: {observation}\n"

                self._intermediate_steps.append((action.thought, action.tool_name, observation))
            else:
                return "错误: 无法解析 Agent 输出"

        return f"超过最大迭代次数 ({self.max_iterations})，最后状态:\n{scratchpad}"

    async def ainvoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
    ) -> str:
        """异步驱动 ReAct 循环。"""
        import asyncio

        return await asyncio.to_thread(self.invoke, input, config)

    @property
    def intermediate_steps(self) -> list[tuple[str, str, str]]:
        """中间步骤（最后一次执行的缓存）。"""
        return self._intermediate_steps

    def __repr__(self) -> str:
        return f"AgentExecutor(agent={self.agent!r}, max_iterations={self.max_iterations})"
