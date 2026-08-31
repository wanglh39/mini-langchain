"""VectorStore —— 向量存储抽象与 Document 数据类。

设计动机:
    RAG 的第二步是**存储和检索向量**。VectorStore 抽象了这个接口：
    - add_texts: 将文本嵌入并存储
    - similarity_search: 按相似度检索最相关的文档

架构设计:
    Document(text, metadata)        # 文档数据类
    VectorStore                     # 向量库抽象
        ├── add_texts(texts, metadatas)
        ├── similarity_search(query, k) → list[Document]
        └── as_retriever() → Callable   # 转为检索器函数
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass


@dataclass
class Document:
    """文档数据类，表示一段文本及其元数据。

    属性:
        text: 文本内容
        metadata: 元数据字典（如来源、页码等）
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return f"Document(text={preview!r})"


class VectorStore:
    """向量存储抽象基类。

    子类需实现:
        - :meth:`add_texts` — 添加文本
        - :meth:`similarity_search` — 相似度搜索
    """

    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """将文本嵌入并添加到向量库。"""
        raise NotImplementedError

    def similarity_search(
        self,
        query: str,
        k: int = 4,
    ) -> list[Document]:
        """按相似度搜索，返回最相关的 k 个文档。"""
        raise NotImplementedError

    def as_retriever(self, k: int = 4) -> Callable[[str], list[Document]]:
        """将向量库转为检索器函数。

        返回一个 `query → list[Document]` 的函数，
        可直接用于 RAG 链。
        """

        def retriever(query: str) -> list[Document]:
            return self.similarity_search(query, k=k)

        return retriever
