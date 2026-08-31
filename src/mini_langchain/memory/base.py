"""BaseMemory —— 记忆系统抽象基类。

设计动机:
    LLM 本身是**无状态**的——每次调用都是独立的，不会"记住"之前的对话。
    但对话应用需要上下文延续::

        用户: 我叫小明
        AI:   你好小明!
        用户: 我叫什么？
        AI:   你叫小明  ← 需要记住之前的对话

    Memory 机制在调用之间维护上下文，让无状态模型"有记忆"。

架构设计:
    BaseMemory
        ├── memory_variables: list[str]        # 提供的变量名
        ├── load_memory_variables(inputs) → dict  # 加载记忆
        ├── save_context(inputs, outputs)       # 保存交互
        └── clear()                             # 清空

    工作流程（在 ConversationChain 中）:
        1. load_memory_variables → 获取历史
        2. 合并历史 + 当前输入 → 完整提示词
        3. 调用 LLM
        4. save_context → 保存本轮对话

对比官方 LangChain:
    官方版有 ~15 种 Memory 实现（含向量记忆、实体记忆、知识图谱记忆等）。
    本教学版实现 3 种最核心的策略，覆盖"全量/窗口/摘要"三种取舍。
"""

from __future__ import annotations

from typing import Any


class BaseMemory:
    """记忆系统抽象基类。

    子类需实现:
        - :meth:`load_memory_variables` — 返回记忆变量字典
        - :meth:`save_context` — 保存一轮交互
        - :meth:`clear` — 清空记忆

    典型用法（通过 ConversationChain 自动调用）::

        memory = ConversationBufferMemory()
        chain = ConversationChain(llm=llm, memory=memory, prompt=prompt)
        chain.invoke({"input": "我叫小明"})
        chain.invoke({"input": "我叫什么？"})  # memory 中已有上一轮
    """

    @property
    def memory_variables(self) -> list[str]:
        """记忆提供的变量名列表，用于注入提示词。

        默认为 ``["history"]``。子类可覆盖。
        """
        return ["history"]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """加载记忆变量，返回将注入提示词的字典。

        参数:
            inputs: 当前输入（某些 Memory 实现可能需要参考当前输入）

        返回:
            记忆变量字典，如 ``{"history": "Human: 你好\\nAI: 你好!"}``
        """
        raise NotImplementedError

    def save_context(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> None:
        """保存一轮交互的输入和输出到记忆。

        参数:
            inputs: 用户输入字典，如 ``{"input": "你好"}``
            outputs: 模型输出字典，如 ``{"output": "你好!"}``
        """
        raise NotImplementedError

    def clear(self) -> None:
        """清空所有记忆。"""
        raise NotImplementedError
