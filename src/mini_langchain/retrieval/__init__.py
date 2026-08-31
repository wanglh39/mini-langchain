"""Layer 5 · 检索与 RAG。

- TextSplitter:                    文档切分器基类
- CharacterTextSplitter:           按固定分隔符切分
- RecursiveCharacterTextSplitter:  递归按多种分隔符切分
- BaseLoader:                      文档加载器基类
- TextLoader:                      纯文本文件加载器
- TextSplitterLoader:              加载 + 切分组合
- RetrievalQA:                     检索增强问答链
- format_documents:                Document 列表 → 纯文本
"""

from mini_langchain.retrieval.loaders import BaseLoader, TextLoader, TextSplitterLoader
from mini_langchain.retrieval.rag import RetrievalQA, format_documents
from mini_langchain.retrieval.splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TextSplitter,
)

__all__ = [
    "TextSplitter",
    "CharacterTextSplitter",
    "RecursiveCharacterTextSplitter",
    "BaseLoader",
    "TextLoader",
    "TextSplitterLoader",
    "RetrievalQA",
    "format_documents",
]
