"""ConversationChain —— 带记忆的对话链。

设计动机:
    展示 Memory 如何与 Chain 集成。这是 Memory 最典型的使用方式：
    每次调用前加载历史，调用后保存新一轮对话。

    工作流程:
        1. load_memory_variables → 获取历史
        2. 合并历史 + 当前输入 → 完整提示词
        3. 调用 LLM 生成回复
        4. save_context → 保存本轮对话到记忆

    对比 LCEL:
        Memory 与 LCEL 的集成可以用 RunnableLambda 手动包装，
        但 ConversationChain 提供了更清晰的封装，适合教学。

对比官方 LangChain:
    官方版 ConversationChain 已 deprecated，推荐用 LCEL + memory 手动组合。
    本教学版保留它以清晰展示 Memory 的工作流程。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    from mini_langchain.llms.base import BaseLLM
    from mini_langchain.memory.base import BaseMemory
    from mini_langchain.prompts.base import PromptTemplate


DEFAULT_CONVERSATION_PROMPT_TEMPLATE = (
    "以下是人类与 AI 的对话历史:\n{history}\n\nHuman: {input}\nAI:"
)


class ConversationChain(Runnable[dict[str, Any], str]):
    """带记忆的对话链。

    用法::

        from mini_langchain.llms import FakeLLM
        from mini_langchain.memory import ConversationBufferMemory

        memory = ConversationBufferMemory()
        chain = ConversationChain(
            llm=FakeLLM(response_func=lambda p: "你好!"),
            memory=memory,
        )

        chain.invoke({"input": "我叫小明"})
        chain.invoke({"input": "我叫什么？"})  # memory 中已有上一轮
    """

    def __init__(
        self,
        llm: BaseLLM,
        memory: BaseMemory,
        prompt: PromptTemplate | None = None,
    ) -> None:
        from mini_langchain.prompts.base import PromptTemplate

        self.llm = llm
        self.memory = memory
        if prompt is not None:
            self.prompt = prompt
        else:
            self.prompt = PromptTemplate(DEFAULT_CONVERSATION_PROMPT_TEMPLATE)

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> str:
        """执行一轮对话：加载记忆 → 组装提示 → 调用 LLM → 保存上下文。"""
        # 1. 加载记忆变量
        memory_vars = self.memory.load_memory_variables(input)

        # 2. 合并记忆和当前输入
        full_input = {**memory_vars, **input}

        # 3. 格式化提示词
        prompt_text = self.prompt.invoke(full_input)

        # 4. 调用 LLM
        output = self.llm.invoke(prompt_text, config)

        # 5. 保存上下文到记忆
        self.memory.save_context(input, {"output": output})

        return output

    def __repr__(self) -> str:
        return f"ConversationChain(llm={self.llm!r}, memory={self.memory!r})"
