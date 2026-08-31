"""InMemoryVectorStore 测试。"""

from __future__ import annotations

from mini_langchain.embeddings import FakeEmbeddings
from mini_langchain.vectorstores import Document, InMemoryVectorStore, VectorStore


class TestDocument:
    """Document 数据类测试。"""

    def test_basic(self) -> None:
        doc = Document(text="你好", metadata={"source": "test"})
        assert doc.text == "你好"
        assert doc.metadata == {"source": "test"}

    def test_default_metadata(self) -> None:
        doc = Document(text="你好")
        assert doc.metadata == {}

    def test_repr_short(self) -> None:
        doc = Document(text="短文本")
        assert "短文本" in repr(doc)

    def test_repr_long(self) -> None:
        doc = Document(text="A" * 100)
        r = repr(doc)
        assert "..." in r


class TestInMemoryVectorStore:
    """InMemoryVectorStore 测试。"""

    def test_is_vector_store(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        assert isinstance(store, VectorStore)

    def test_empty_search(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        results = store.similarity_search("查询", k=2)
        assert results == []

    def test_add_and_search(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["猫是动物", "狗是动物", "太阳是恒星"])
        results = store.similarity_search("猫", k=2)
        assert len(results) == 2
        assert all(isinstance(doc, Document) for doc in results)

    def test_search_returns_results(self) -> None:
        """查询应返回结果（FakeEmbeddings 无语义，不假设最相似）。"""
        store = InMemoryVectorStore(FakeEmbeddings(dim=128))
        texts = ["苹果是水果", "香蕉是水果", "汽车是交通工具"]
        store.add_texts(texts)
        results = store.similarity_search("苹果是水果", k=1)
        assert len(results) == 1
        assert results[0].text in texts

    def test_k_larger_than_size(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["文本1", "文本2"])
        results = store.similarity_search("查询", k=10)
        assert len(results) == 2

    def test_add_with_metadata(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(
            ["文本1", "文本2"],
            metadatas=[{"page": 1}, {"page": 2}],
        )
        results = store.similarity_search("文本1", k=2)
        pages = {doc.metadata.get("page") for doc in results}
        assert pages == {1, 2}

    def test_add_empty_texts(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts([])
        assert store.size == 0

    def test_size(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        assert store.size == 0
        store.add_texts(["a", "b", "c"])
        assert store.size == 3

    def test_as_retriever(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["猫", "狗", "鸟"])
        retriever = store.as_retriever(k=2)
        results = retriever("猫")
        assert len(results) == 2
        assert all(isinstance(doc, Document) for doc in results)

    def test_incremental_add(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["文本1"])
        store.add_texts(["文本2"])
        assert store.size == 2
        results = store.similarity_search("文本1", k=2)
        assert len(results) == 2

    def test_repr(self) -> None:
        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["a", "b"])
        assert "2" in repr(store)
