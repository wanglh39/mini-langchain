"""Layer 2 · 提示词模板。

- PromptTemplate:      普通文本模板, 支持变量插值
- ChatPromptTemplate:  聊天模板, 组装 system/human/ai 消息
- ChatMessage:         单条聊天消息
"""

from mini_langchain.prompts.base import PromptTemplate
from mini_langchain.prompts.chat import ChatMessage, ChatPromptTemplate, MessageTemplate

__all__ = [
    "PromptTemplate",
    "ChatPromptTemplate",
    "ChatMessage",
    "MessageTemplate",
]
