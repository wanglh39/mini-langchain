"""RetrievalQA —— 检索增强问答链。

设计动机:
    RAG（Retrieval-Augmented Generation）是 LLM 最重要的大模式之一。
    核心思想：**先检索相关知识，再让 LLM 基于知识回答**，而非凭记忆瞎编。

    工作流程（三步）::
        1. 检索：用 query 在向量库中搜索 top-k 相关文档
        2. 组装：将检索到的文档拼接为 context，填入提示词模板
        3. 生成：LLM 基于 "context + question" 生成回答

    提示词模板（默认）::

        基于以下已知信息回答问题。如果不知道，说"我不知道"。

        已知信息:
        {context}

        问题: {question}
        回答:

架构设计:
    RetrievalQA(Runnable[str, str])
        ├── retriever: Callable[[str], list[Document]]  # 检索器
        ├── llm: BaseLLM                               # 生成模型
        ├── prompt: PromptTemplate                     # 提示词模板
        └── invoke(question) → answer                  # 执行流程

    retriever 通常由 VectorStore.as_retriever() 产生，
    也可以是任何 ``str → list[Document]`` 的函数。

对比官方 LangChain:
    官方版 RetrievalQA 已 deprecated，推荐用 LCEL 组合：
    ``retriever | format_docs | prompt | llm``。
    本教学版保留独立类以清晰展示 RAG 三步流程。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from mini_langchain.schema.runnable import Runnable, RunnableConfig
from mini_langchain.vectorstores.base import Document

if TYPE_CHECKING:
    from mini_langchain.llms.base import BaseLLM
    from mini_langchain.prompts.base import PromptTemplate


DEFAULT_RAG_PROMPT_TEMPLATE = (
    "基于以下已知信息回答问题。"
    '如果已知信息中没有答案，请说"我不知道"。\n\n'
    "已知信息:\n{context}\n\n"
    "问题: {question}\n回答:"
)


def format_documents(docs: list[Document], separator: str = "\n\n") -> str:
    """将 Document 列表拼接为纯文本 context。

    用法::

        context = format_documents(docs)
        # "文档1内容\n\n文档2内容\n\n文档3内容"
    """
    return separator.join(doc.text for doc in docs)


class RetrievalQA(Runnable[str, str]):
    """检索增强问答链。

    用法::

        from mini_langchain.embeddings import FakeEmbeddings
        from mini_langchain.vectorstores import InMemoryVectorStore
        from mini_langchain.llms import FakeLLM
        from mini_langchain.retrieval import RetrievalQA

        # 1. 建库
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["猫是哺乳动物", "狗是哺乳动物", "太阳是恒星"])

        # 2. 构建 RAG 链
        rag = RetrievalQA.from_llm_and_retriever(
            llm=FakeLLM(response_func=lambda p: "根据资料，" + p.split("问题:")[-1]),
            retriever=store.as_retriever(k=2),
        )

        # 3. 提问
        answer = rag.invoke("猫是什么？")
    """

    def __init__(
        self,
        retriever: Callable[[str], list[Document]],
        llm: BaseLLM,
        prompt: PromptTemplate | None = None,
    ) -> None:
        from mini_langchain.prompts.base import PromptTemplate

        self.retriever = retriever
        self.llm = llm
        self.prompt: PromptTemplate = prompt or PromptTemplate(DEFAULT_RAG_PROMPT_TEMPLATE)

    @classmethod
    def from_llm_and_retriever(
        cls,
        llm: BaseLLM,
        retriever: Callable[[str], list[Document]],
        prompt: PromptTemplate | None = None,
    ) -> RetrievalQA:
        """便捷构造方法（对齐官方 LangChain 命名风格）。"""
        return cls(retriever=retriever, llm=llm, prompt=prompt)

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
    ) -> str:
        """执行 RAG 流程：检索 → 组装上下文 → 生成回答。

        参数:
            input: 用户问题
            config: 回调配置

        返回:
            LLM 生成的回答
        """
        # 1. 检索相关文档
        docs = self.retriever(input)

        # 2. 拼接为 context
        context = format_documents(docs)

        # 3. 格式化提示词
        prompt_text = self.prompt.invoke({"context": context, "question": input})

        # 4. 调用 LLM 生成回答
        answer = self.llm.invoke(prompt_text, config)

        return answer

    async def ainvoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
    ) -> str:
        """异步执行 RAG 流程。"""
        import asyncio

        docs = await asyncio.to_thread(self.retriever, input)
        context = format_documents(docs)
        prompt_text = self.prompt.invoke({"context": context, "question": input})
        answer = await self.llm.ainvoke(prompt_text, config)
        return answer

    def __repr__(self) -> str:
        return f"RetrievalQA(llm={self.llm!r})"
