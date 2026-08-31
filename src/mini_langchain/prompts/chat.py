"""ChatPromptTemplate —— 聊天提示词模板。

设计动机:
    现代 LLM（如 GPT-4）使用多角色消息格式：
    - system: 设定角色和行为约束
    - human: 用户输入
    - ai: 模型回复（用于 few-shot 或多轮对话）

    ChatPromptTemplate 组装这些消息，填入变量，输出格式化字符串。

架构设计:
    ChatMessage(role, content)          # 单条消息
    MessageTemplate(role, template)     # 消息模板（content 含变量）
    ChatPromptTemplate(messages)        # 消息模板列表，是 Runnable[dict, str]

    输出格式（每条消息一行）::
        System: 你是一个翻译
        Human: 翻译"hello"

    这与 PromptTemplate 一样是 Runnable[dict, str]，
    因此可以无缝接入管道::

        chain = chat_prompt | llm | parser

对比官方 LangChain:
    官方版返回 BaseMessage 对象列表，而非字符串。
    本教学版返回格式化字符串，简化了类型系统，
    ChatOpenAI 内部会解析角色标记还原消息。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mini_langchain.schema.runnable import Runnable, RunnableConfig


@dataclass
class ChatMessage:
    """单条聊天消息。

    属性:
        role: 消息角色，通常为 ``"system"`` / ``"human"`` / ``"ai"``
        content: 消息内容
    """

    role: str
    content: str

    def __str__(self) -> str:
        """格式化为 ``Role: content`` 形式。"""
        return f"{self.role.capitalize()}: {self.content}"


@dataclass
class MessageTemplate:
    """消息模板：角色固定，content 含 ``{variable}`` 占位符。

    用法::

        tpl = MessageTemplate("system", "你是一个{role}")
        msg = tpl.format(role="翻译")
        # ChatMessage(role="system", content="你是一个翻译")
    """

    role: str
    template: str

    def format(self, **kwargs: Any) -> ChatMessage:
        return ChatMessage(role=self.role, content=self.template.format(**kwargs))

    @property
    def input_variables(self) -> list[str]:
        """模板中包含的变量名。"""
        import string

        formatter = string.Formatter()
        return [field_name for _, field_name, _, _ in formatter.parse(self.template) if field_name]


class ChatPromptTemplate(Runnable[dict[str, Any], str]):
    """聊天提示词模板：组装多角色消息。

    用法::

        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个{role}"),
            ("human", "{question}"),
        ])
        result = prompt.invoke({"role": "翻译", "question": "你好"})
        # "System: 你是一个翻译\nHuman: 你好"

    在管道中使用::

        chain = chat_prompt | llm | parser
    """

    def __init__(
        self,
        messages: list[MessageTemplate],
        partial_variables: dict[str, Any] | None = None,
    ) -> None:
        self.messages: list[MessageTemplate] = messages
        self.partial_variables: dict[str, Any] = partial_variables or {}

    @classmethod
    def from_messages(
        cls,
        messages: list[tuple[str, str]],
        partial_variables: dict[str, Any] | None = None,
    ) -> ChatPromptTemplate:
        """从 (role, template) 列表创建 ChatPromptTemplate。

        参数:
            messages: ``[(role, template), ...]`` 列表
            partial_variables: 预填充变量

        示例::

            prompt = ChatPromptTemplate.from_messages([
                ("system", "你是助手"),
                ("human", "{question}"),
            ])
        """
        return cls(
            messages=[MessageTemplate(role, template) for role, template in messages],
            partial_variables=partial_variables,
        )

    @property
    def input_variables(self) -> list[str]:
        """所有消息模板中的变量名（去重）。"""
        seen: set[str] = set()
        result: list[str] = []
        for msg in self.messages:
            for var in msg.input_variables:
                if var not in seen:
                    seen.add(var)
                    result.append(var)
        return result

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> str:
        """格式化所有消息，拼接为字符串。

        返回格式::

            System: <content>
            Human: <content>
            AI: <content>
        """
        variables = {**self.partial_variables, **input}
        formatted = [msg.format(**variables) for msg in self.messages]
        return "\n".join(str(m) for m in formatted)

    def partial(self, **kwargs: Any) -> ChatPromptTemplate:
        """预填充部分变量，返回新的 ChatPromptTemplate。"""
        new_partial = {**self.partial_variables, **kwargs}
        return ChatPromptTemplate(
            messages=self.messages,
            partial_variables=new_partial,
        )

    def __repr__(self) -> str:
        return f"ChatPromptTemplate(messages={len(self.messages)} 条)"
