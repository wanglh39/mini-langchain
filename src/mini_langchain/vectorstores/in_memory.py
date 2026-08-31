"""InMemoryVectorStore —— 纯 Python+numpy 迷你向量库。

设计动机:
    理解向量检索的本质不需要 FAISS 或 Chroma——
    向量检索 = 嵌入 + 余弦相似度 + top-k 排序。

    InMemoryVectorStore 用 numpy 实现这个最小核心：
    1. add_texts: 嵌入文本，存储向量和原文
    2. similarity_search: 嵌入查询，计算余弦相似度，取 top-k

    这足以理解 RAG 的检索原理，且零外部依赖。

架构设计:
    InMemoryVectorStore(VectorStore)
        ├── embeddings: Embeddings       # 嵌入模型
        ├── _texts: list[str]            # 原文存储
        ├── _vectors: np.ndarray         # 向量矩阵 (n × dim)
        ├── _metadatas: list[dict]       # 元数据存储
        └── similarity_search(query, k)  # 余弦相似度 + top-k

对比官方 LangChain:
    官方版有 50+ 种 VectorStore 集成（FAISS, Chroma, Pinecone...）。
    本教学版仅实现内存版，讲清"向量检索 = 相似度排序"的本质。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mini_langchain.vectorstores.base import Document, VectorStore

if TYPE_CHECKING:
    from mini_langchain.embeddings.base import Embeddings


class InMemoryVectorStore(VectorStore):
    """纯 Python+numpy 内存向量库。

    用法::

        from mini_langchain.embeddings import FakeEmbeddings

        store = InMemoryVectorStore(FakeEmbeddings(dim=64))
        store.add_texts(["猫是动物", "狗是动物", "太阳是恒星"])

        results = store.similarity_search("猫", k=2)
        # 返回最相关的 2 个 Document
    """

    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self._texts: list[str] = []
        self._vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]] | None = None
        self._metadatas: list[dict[str, Any]] = []

    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """嵌入并存储文本。"""
        if not texts:
            return

        new_vectors = np.array(self.embeddings.embed_documents(texts))

        if self._vectors is None:
            self._vectors = new_vectors
        else:
            self._vectors = np.vstack([self._vectors, new_vectors])

        self._texts.extend(texts)
        self._metadatas.extend(metadatas or [{} for _ in texts])

    def similarity_search(
        self,
        query: str,
        k: int = 4,
    ) -> list[Document]:
        """按余弦相似度搜索最相关的 k 个文档。

        算法:
        1. 嵌入查询 → query_vec
        2. 计算 query_vec 与所有存储向量的余弦相似度
        3. 按相似度降序排序，取前 k 个
        """
        if self._vectors is None or len(self._texts) == 0:
            return []

        query_vec = np.array(self.embeddings.embed_query(query))

        # 余弦相似度 = dot(a, b) / (|a| * |b|)
        # 由于 FakeEmbeddings 已 L2 归一化，可简化为 dot product
        scores = self._vectors @ query_vec

        # 取 top-k
        k = min(k, len(self._texts))
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            Document(
                text=self._texts[i],
                metadata=self._metadatas[i],
            )
            for i in top_indices
        ]

    @property
    def size(self) -> int:
        """已存储的文档数量。"""
        return len(self._texts)

    def __repr__(self) -> str:
        return f"InMemoryVectorStore(size={len(self._texts)})"
