"""Layer 3 · 链式编排。

- LLMChain:          经典链 = Prompt | LLM | Parser
- SequentialChain:   顺序链（旧版编排，上下文字典模式）
- RouterChain:       路由链（动态分发）
- ConversationChain: 带记忆的对话链
- RunnableSequence:  LCEL 核心, 实现 a | b
- RunnableParallel:  并行执行
- RunnableLambda:    将任意函数变为 Runnable
"""

from mini_langchain.chains.conversation_chain import ConversationChain
from mini_langchain.chains.llm_chain import LLMChain
from mini_langchain.chains.router_chain import RouterChain
from mini_langchain.chains.sequential_chain import SequentialChain

__all__ = [
    "LLMChain",
    "SequentialChain",
    "RouterChain",
    "ConversationChain",
]
