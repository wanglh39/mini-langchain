"""Mini-LangChain: 从零复现 LangChain 核心功能的教学项目。

七层架构（自底向上）:
    Layer 1 - schema:      Runnable 抽象与 LCEL 核心
    Layer 2 - prompts:     提示词模板
    Layer 2 - llms:        LLM 模型封装
    Layer 3 - chains:      链式编排
    Layer 4 - memory:      对话记忆
    Layer 5 - embeddings:  嵌入模型
    Layer 5 - vectorstores: 向量存储
    Layer 5 - retrieval:   检索与 RAG
    Layer 6 - tools:       工具
    Layer 7 - agents:      代理
"""

from mini_langchain.chains.llm_chain import LLMChain
from mini_langchain.llms.base import BaseLLM
from mini_langchain.llms.fake import FakeLLM
from mini_langchain.prompts.base import PromptTemplate
from mini_langchain.prompts.chat import ChatPromptTemplate
from mini_langchain.schema import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
    StrOutputParser,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # LCEL 核心
    "Runnable",
    "RunnableSequence",
    "RunnableParallel",
    "RunnableLambda",
    "RunnablePassthrough",
    # 输出解析器
    "StrOutputParser",
    # 提示词
    "PromptTemplate",
    "ChatPromptTemplate",
    # LLM
    "BaseLLM",
    "FakeLLM",
    # 链
    "LLMChain",
]
