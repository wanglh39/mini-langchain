"""RAG 示例。

本示例展示检索增强问答（RAG）的完整流程。
使用 FakeEmbeddings + FakeLLM, 无需任何 API Key 即可运行。

运行方式:
    uv run python examples/02_rag.py
"""

from __future__ import annotations

from mini_langchain.embeddings import FakeEmbeddings
from mini_langchain.llms import FakeLLM
from mini_langchain.retrieval import (
    RecursiveCharacterTextSplitter,
    RetrievalQA,
)
from mini_langchain.vectorstores import InMemoryVectorStore


def demo_basic_rag() -> None:
    """1. 基本 RAG 流程。"""
    print("【1】基本 RAG 流程")
    print("-" * 40)

    store = InMemoryVectorStore(FakeEmbeddings(dim=64))
    store.add_texts(
        [
            "猫是哺乳动物，会捉老鼠",
            "狗是哺乳动物，是人类的朋友",
            "太阳是恒星，距离地球1.5亿公里",
            "月亮是卫星，距离地球38万公里",
        ]
    )

    llm = FakeLLM(response_func=lambda p: "根据资料: " + p.split("问题:")[-1].split("\n")[0])
    rag = RetrievalQA.from_llm_and_retriever(
        llm=llm,
        retriever=store.as_retriever(k=2),
    )

    answer = rag.invoke("猫是什么？")
    print("  问题: 猫是什么？")
    print(f"  回答: {answer}")
    print()


def demo_text_splitting() -> None:
    """2. 文档切分 + RAG。"""
    print("【2】文档切分 + RAG")
    print("-" * 40)

    long_text = (
        "Python 是一种高级编程语言。它由 Guido van Rossum 创建。"
        "Python 强调代码可读性。Python 支持多种编程范式。"
        "Python 有丰富的标准库。Python 广泛用于数据科学和人工智能。"
    )

    splitter = RecursiveCharacterTextSplitter(chunk_size=30)
    chunks = splitter.split_text(long_text)
    print(f"  原文长度: {len(long_text)} 字符")
    print(f"  切分块数: {len(chunks)} 块")

    store = InMemoryVectorStore(FakeEmbeddings(dim=64))
    store.add_texts(chunks)

    llm = FakeLLM(response_func=lambda p: "Python 是一种高级编程语言")
    rag = RetrievalQA.from_llm_and_retriever(
        llm=llm,
        retriever=store.as_retriever(k=1),
    )

    answer = rag.invoke("Python 是什么？")
    print("  问题: Python 是什么？")
    print(f"  回答: {answer}")
    print()


def main() -> None:
    print("=" * 50)
    print("Mini-LangChain RAG 示例")
    print("=" * 50)
    print()

    demo_basic_rag()
    demo_text_splitting()

    print("=" * 50)
    print("RAG 示例完成!")


if __name__ == "__main__":
    main()
