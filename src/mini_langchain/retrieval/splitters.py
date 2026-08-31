"""TextSplitter —— 文档切分器。

设计动机:
    LLM 的上下文窗口有限，且长文档检索效果差。
    TextSplitter 将长文档切分为小块，每块独立嵌入和检索。

    两种策略:
    - CharacterTextSplitter: 按固定分隔符切分
    - RecursiveCharacterTextSplitter: 递归尝试多种分隔符（段落→句子→字符）
"""

from __future__ import annotations

from mini_langchain.vectorstores.base import Document


class TextSplitter:
    """文档切分器基类。"""

    def split_text(self, text: str) -> list[str]:
        """切分纯文本，返回文本块列表。"""
        raise NotImplementedError

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """切分 Document 列表，保留元数据。"""
        result: list[Document] = []
        for doc in documents:
            chunks = self.split_text(doc.text)
            for chunk in chunks:
                result.append(Document(text=chunk, metadata=doc.metadata.copy()))
        return result


class CharacterTextSplitter(TextSplitter):
    """按固定分隔符切分。

    用法::

        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=200)
        chunks = splitter.split_text(long_text)
    """

    def __init__(
        self,
        separator: str = "\n\n",
        chunk_size: int = 400,
        chunk_overlap: int = 50,
    ) -> None:
        self.separator = separator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """先按分隔符切分，再合并为指定大小的块。"""
        # 1. 按分隔符切分
        splits = text.split(self.separator)
        splits = [s.strip() for s in splits if s.strip()]

        # 2. 合并为 chunk_size 大小的块
        chunks: list[str] = []
        current = ""

        for split in splits:
            candidate = current + self.separator + split if current else split

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = split

        if current:
            chunks.append(current)

        return chunks


class RecursiveCharacterTextSplitter(TextSplitter):
    """递归按多种分隔符切分。

    依次尝试多种分隔符（如段落→换行→空格→字符），
    优先用最粗的分隔符，切不开就降级用更细的。

    用法::

        splitter = RecursiveCharacterTextSplitter(chunk_size=200)
        chunks = splitter.split_text(long_text)
    """

    def __init__(
        self,
        separators: list[str] | None = None,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
    ) -> None:
        self.separators = separators or ["\n\n", "\n", "。", "！", "？", " ", ""]
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """递归切分文本。"""
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        for i, sep in enumerate(separators):
            if sep == "":
                # 最后降级：按字符切
                return self._chunk_by_size(text)

            if sep in text:
                splits = text.split(sep)
                result: list[str] = []
                for split in splits:
                    result.extend(self._split(split, separators[i + 1 :]))
                return self._merge(result)

        return [text]

    def _chunk_by_size(self, text: str) -> list[str]:
        """按固定大小切分。"""
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return chunks

    def _merge(self, chunks: list[str]) -> list[str]:
        """合并过小的块。"""
        if not chunks:
            return []

        merged: list[str] = []
        current = chunks[0]

        for chunk in chunks[1:]:
            if len(current) + len(chunk) <= self.chunk_size:
                current += chunk
            else:
                if current.strip():
                    merged.append(current)
                current = chunk

        if current.strip():
            merged.append(current)

        return merged
