"""Layer 5 · 向量存储。

- Document:            文档数据类 (text + metadata)
- VectorStore:         向量库抽象基类
- InMemoryVectorStore: 纯 Python+numpy 迷你实现 (教学首选)
"""

from mini_langchain.vectorstores.base import Document, VectorStore
from mini_langchain.vectorstores.in_memory import InMemoryVectorStore

__all__ = [
    "Document",
    "VectorStore",
    "InMemoryVectorStore",
]
