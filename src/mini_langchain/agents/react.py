"""ReAct Agent —— 推理-行动循环。

设计动机:
    单纯的 LLM 无法调用外部工具——它只会"说"不会"做"。
    ReAct (Reasoning + Acting) 让 LLM 交替进行**推理**和**行动**：

    1. Thought: 我需要搜索相关信息
    2. Action: search[天气]
    3. Observation: 今天晴天，25度
    4. Thought: 现在我可以回答了
    5. Final Answer: 今天天气晴朗，气温25度

    关键洞察：LLM 通过文本"决定"调用哪个工具，
    框架解析文本并执行工具，将结果反馈给 LLM 继续推理。

架构设计:
    ReActAgent
        ├── llm: BaseLLM                      # 推理模型
        ├── tools: list[BaseTool]             # 可用工具
        ├── build_prompt(question, scratchpad) # 构建提示词
        └── parse_output(text) → AgentAction  # 解析 LLM 输出

    AgentAction: 工具调用或最终答案
    AgentExecutor: 驱动 ReAct 循环

对比官方 LangChain:
    官方版有 AgentType 枚举（zero-shot react, structured agent...）、
    完整的输出解析器、异步支持等。
    本教学版仅实现经典 ReAct，讲清"推理-行动"循环的本质。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mini_langchain.tools.base import BaseTool

if TYPE_CHECKING:
    from mini_langchain.llms.base import BaseLLM


REACT_PROMPT_TEMPLATE = """请回答以下问题。你可以使用以下工具:

{tools_description}

使用格式:
Thought: 你的推理
Action: 工具名[工具输入]
Observation: 工具返回的结果
... (Thought/Action/Observation 可重复多次)
Thought: 我现在知道答案了
Final Answer: 最终答案

开始!

问题: {question}
{scratchpad}"""


@dataclass
class AgentAction:
    """Agent 的下一步行动。

    属性:
        tool_name: 要调用的工具名（None 表示给出最终答案）
        tool_input: 工具输入参数
        final_answer: 最终答案（None 表示需要继续执行工具）
        thought: LLM 的推理过程
    """

    tool_name: str | None = None
    tool_input: str = ""
    final_answer: str | None = None
    thought: str = ""


class ReActAgent:
    """ReAct 推理-行动 Agent。

    用法::

        from mini_langchain.llms import FakeLLM
        from mini_langchain.tools import Calculator, FakeSearch
        from mini_langchain.agents import ReActAgent, AgentExecutor

        agent = ReActAgent(
            llm=FakeLLM(response_func=...),
            tools=[Calculator(), FakeSearch()],
        )
        executor = AgentExecutor(agent)
        result = executor.invoke("2 + 3 等于多少？")
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: list[BaseTool],
    ) -> None:
        self.llm = llm
        self.tools = tools
        self._tool_map = {tool.name: tool for tool in tools}

    @property
    def tools_description(self) -> str:
        """生成工具描述文本。"""
        lines = []
        for tool in self.tools:
            lines.append(f"- {tool.name}: {tool.description}")
        return "\n".join(lines)

    def build_prompt(self, question: str, scratchpad: str = "") -> str:
        """构建 ReAct 提示词。

        参数:
            question: 用户问题
            scratchpad: 之前的 Thought/Action/Observation 历史

        返回:
            完整提示词
        """
        return REACT_PROMPT_TEMPLATE.format(
            tools_description=self.tools_description,
            question=question,
            scratchpad=scratchpad,
        )

    def parse_output(self, text: str) -> AgentAction:
        """解析 LLM 输出，确定下一步行动。

        解析逻辑:
        1. 优先查找 Final Answer → 返回最终答案
        2. 否则查找 Action: tool[input] → 返回工具调用
        3. 都找不到 → 返回错误信息

        参数:
            text: LLM 的输出文本

        返回:
            AgentAction: 下一步行动
        """
        final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if final_match:
            thought_match = re.search(r"Thought:\s*(.+?)(?:\nAction:|$)", text, re.DOTALL)
            return AgentAction(
                final_answer=final_match.group(1).strip(),
                thought=thought_match.group(1).strip() if thought_match else "",
            )

        action_match = re.search(
            r"Action:\s*(\w+)\s*\[(.+?)\]",
            text,
            re.DOTALL,
        )
        if action_match:
            tool_name = action_match.group(1).strip()
            tool_input = action_match.group(2).strip()
            thought_match = re.search(
                r"Thought:\s*(.+?)(?:\nAction:|$)",
                text,
                re.DOTALL,
            )
            return AgentAction(
                tool_name=tool_name,
                tool_input=tool_input,
                thought=thought_match.group(1).strip() if thought_match else "",
            )

        return AgentAction(
            final_answer=text.strip(),
            thought="无法解析 LLM 输出，直接返回",
        )

    def get_tool(self, name: str) -> BaseTool | None:
        """按名称获取工具。"""
        return self._tool_map.get(name)

    def __repr__(self) -> str:
        return f"ReActAgent(llm={self.llm!r}, tools={len(self.tools)})"
