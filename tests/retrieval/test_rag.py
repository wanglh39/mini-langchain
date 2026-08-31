"""RetrievalQA 测试。"""

from __future__ import annotations

import asyncio

from mini_langchain.embeddings import FakeEmbeddings
from mini_langchain.llms import FakeLLM
from mini_langchain.retrieval import RetrievalQA, format_documents
from mini_langchain.vectorstores import Document, InMemoryVectorStore


class TestFormatDocuments:
    """format_documents 测试。"""

    def test_empty(self) -> None:
        assert format_documents([]) == ""

    def test_single(self) -> None:
        docs = [Document(text="内容")]
        assert format_documents(docs) == "内容"

    def test_multiple(self) -> None:
        docs = [Document(text="A"), Document(text="B"), Document(text="C")]
        result = format_documents(docs)
        assert "A" in result
        assert "B" in result
        assert "C" in result

    def test_custom_separator(self) -> None:
        docs = [Document(text="A"), Document(text="B")]
        result = format_documents(docs, separator=" | ")
        assert result == "A | B"


class TestRetrievalQA:
    """RetrievalQA 测试。"""

    def test_basic_rag(self) -> None:
        """端到端 RAG 流程。"""
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["猫是哺乳动物", "狗是哺乳动物", "太阳是恒星"])

        llm = FakeLLM(response_func=lambda prompt: "猫是哺乳动物")
        rag = RetrievalQA.from_llm_and_retriever(
            llm=llm,
            retriever=store.as_retriever(k=2),
        )

        answer = rag.invoke("猫是什么？")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_empty_retriever(self) -> None:
        """检索器返回空列表时仍应工作。"""

        def empty_retriever(query: str) -> list[Document]:
            return []

        llm = FakeLLM(response_func=lambda p: "我不知道")
        rag = RetrievalQA(retriever=empty_retriever, llm=llm)
        answer = rag.invoke("任意问题")
        assert answer == "我不知道"

    def test_custom_retriever(self) -> None:
        """自定义检索器函数。"""

        def custom_retriever(query: str) -> list[Document]:
            return [Document(text=f"关于{query}的资料")]

        llm = FakeLLM(response_func=lambda p: "已回答")
        rag = RetrievalQA(retriever=custom_retriever, llm=llm)
        answer = rag.invoke("测试")
        assert answer == "已回答"

    def test_prompt_contains_context_and_question(self) -> None:
        """LLM 收到的提示词应包含检索到的 context 和用户问题。"""
        captured_prompts: list[str] = []

        def capturing_llm_func(prompt: str) -> str:
            captured_prompts.append(prompt)
            return "回答"

        llm = FakeLLM(response_func=capturing_llm_func)

        def retriever(query: str) -> list[Document]:
            return [Document(text="地球是圆的")]

        rag = RetrievalQA(retriever=retriever, llm=llm)
        rag.invoke("地球什么形状？")

        assert len(captured_prompts) == 1
        assert "地球是圆的" in captured_prompts[0]
        assert "地球什么形状？" in captured_prompts[0]

    def test_repr(self) -> None:
        llm = FakeLLM()
        rag = RetrievalQA(retriever=lambda q: [], llm=llm)
        assert "FakeLLM" in repr(rag)

    def test_async_rag(self) -> None:
        """异步 RAG 流程。"""
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["猫是动物"])

        llm = FakeLLM(response_func=lambda p: "回答")
        rag = RetrievalQA.from_llm_and_retriever(
            llm=llm,
            retriever=store.as_retriever(k=1),
        )

        answer = asyncio.run(rag.ainvoke("猫是什么？"))
        assert answer == "回答"
