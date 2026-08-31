"""Layer 2 · LLM 模型封装。

- BaseLLM:     LLM 抽象基类 (继承 Runnable)
- FakeLLM:     教学用假模型, 无需 API Key
- ChatOpenAI:  OpenAI 兼容接口的真实实现
"""

from mini_langchain.llms.base import BaseLLM
from mini_langchain.llms.fake import FakeLLM
from mini_langchain.llms.openai import ChatOpenAI

__all__ = [
    "BaseLLM",
    "FakeLLM",
    "ChatOpenAI",
]
