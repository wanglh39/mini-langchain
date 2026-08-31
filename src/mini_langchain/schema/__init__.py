"""Layer 1 · 核心抽象层。

包含 LangChain 的地基:
    - Runnable:  LCEL 的核心抽象, 统一所有组件接口
    - CallbackManager: 回调系统, 用于日志与监控
    - OutputParser: 将 LLM 文本输出结构化
"""

from mini_langchain.schema.callbacks import (
    BaseCallbackHandler,
    CallbackManager,
    LoggingCallbackHandler,
    ensure_callback_manager,
)
from mini_langchain.schema.output_parser import (
    BaseOutputParser,
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
    StrOutputParser,
)
from mini_langchain.schema.runnable import Runnable, RunnableConfig
from mini_langchain.schema.runnable_lambda import RunnableLambda, RunnablePassthrough
from mini_langchain.schema.runnable_parallel import RunnableParallel
from mini_langchain.schema.runnable_sequence import RunnableSequence

__all__ = [
    # Runnable 核心
    "Runnable",
    "RunnableConfig",
    "RunnableSequence",
    "RunnableParallel",
    "RunnableLambda",
    "RunnablePassthrough",
    # 回调系统
    "BaseCallbackHandler",
    "CallbackManager",
    "LoggingCallbackHandler",
    "ensure_callback_manager",
    # 输出解析器
    "BaseOutputParser",
    "StrOutputParser",
    "CommaSeparatedListOutputParser",
    "JsonOutputParser",
    "PydanticOutputParser",
]
