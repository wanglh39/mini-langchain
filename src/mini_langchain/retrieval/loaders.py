"""DocumentLoader —— 文档加载器。

设计动机:
    RAG 的第一步是**将外部数据加载为 Document 对象**。
    不同数据源（文本文件、PDF、网页...）需要不同的加载逻辑，
    但最终都产出统一的 ``list[Document]``。

    本教学版仅实现最基础的 TextLoader（纯文本文件加载），
    展示"加载 → Document 列表"这一核心抽象。

架构设计:
    BaseLoader
        ├── load() → list[Document]           # 加载全部
        └── lazy_load() → Iterator[Document]  # 懒加载（大文件）

    TextLoader(BaseLoader)
        └── load() — 读取文本文件，整体作为一个 Document

对比官方 LangChain:
    官方版有 80+ 种 Loader（PDF、HTML、Markdown、Notion...）。
    本教学版仅实现 TextLoader，讲清"加载器 = 数据源 → Document 列表"的本质。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mini_langchain.vectorstores.base import Document

if TYPE_CHECKING:
    from mini_langchain.retrieval.splitters import TextSplitter


class BaseLoader:
    """文档加载器抽象基类。

    子类需实现 :meth:`load` 或 :meth:`lazy_load`。
    """

    def load(self) -> list[Document]:
        """加载文档，返回 Document 列表。"""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """懒加载文档，逐个 yield。

        默认实现调用 :meth:`load`，子类可重写以支持大文件流式加载。
        """
        yield from self.load()


class TextLoader(BaseLoader):
    """纯文本文件加载器。

    将整个文件内容作为一个 Document，metadata 记录来源路径。

    用法::

        loader = TextLoader("docs/readme.txt")
        documents = loader.load()
        # documents = [Document(text="文件全部内容", metadata={"source": "docs/readme.txt"})]
    """

    def __init__(
        self,
        file_path: str | Path,
        encoding: str = "utf-8",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.file_path = Path(file_path)
        self.encoding = encoding
        self._extra_metadata = metadata or {}

    def load(self) -> list[Document]:
        """读取文本文件，返回单个 Document。"""
        text = self.file_path.read_text(encoding=self.encoding)
        metadata = {"source": str(self.file_path), **self._extra_metadata}
        return [Document(text=text, metadata=metadata)]

    def __repr__(self) -> str:
        return f"TextLoader(file_path={self.file_path!s})"


class TextSplitterLoader(BaseLoader):
    """加载并切分：TextLoader + TextSplitter 的组合。

    用法::

        from mini_langchain.retrieval import TextLoader, RecursiveCharacterTextSplitter

        loader = TextSplitterLoader(
            file_path="docs/readme.txt",
            splitter=RecursiveCharacterTextSplitter(chunk_size=200),
        )
        chunks = loader.load()  # 已切分的 Document 列表
    """

    def __init__(
        self,
        file_path: str | Path,
        splitter: TextSplitter,
        encoding: str = "utf-8",
    ) -> None:
        self._loader = TextLoader(file_path, encoding=encoding)
        self.splitter = splitter

    def load(self) -> list[Document]:
        documents = self._loader.load()
        return self.splitter.split_documents(documents)

    def __repr__(self) -> str:
        return f"TextSplitterLoader(loader={self._loader!r}, splitter={self.splitter!r})"
