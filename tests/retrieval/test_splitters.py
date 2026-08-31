"""TextSplitter 测试。"""

from __future__ import annotations

from mini_langchain.retrieval import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from mini_langchain.vectorstores import Document


class TestCharacterTextSplitter:
    """CharacterTextSplitter 测试。"""

    def test_split_by_separator(self) -> None:
        """chunk_size 小于单段长度时应切分。"""
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=3)
        text = "段落1\n\n段落2\n\n段落3"
        chunks = splitter.split_text(text)
        assert len(chunks) == 3

    def test_respects_chunk_size(self) -> None:
        splitter = CharacterTextSplitter(separator="\n", chunk_size=20)
        text = "\n".join([f"行{i}" for i in range(10)])
        chunks = splitter.split_text(text)
        for chunk in chunks:
            assert len(chunk) <= 20 or len(chunk) <= 6  # 单行可能短

    def test_empty_text(self) -> None:
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=100)
        assert splitter.split_text("") == []

    def test_single_chunk(self) -> None:
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=1000)
        chunks = splitter.split_text("短文本")
        assert chunks == ["短文本"]

    def test_split_documents_preserves_metadata(self) -> None:
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=3)
        docs = [Document(text="段落1\n\n段落2", metadata={"source": "test.txt"})]
        chunks = splitter.split_documents(docs)
        assert len(chunks) == 2
        for chunk in chunks:
            assert chunk.metadata == {"source": "test.txt"}


class TestRecursiveCharacterTextSplitter:
    """RecursiveCharacterTextSplitter 测试。"""

    def test_split_paragraphs(self) -> None:
        splitter = RecursiveCharacterTextSplitter(chunk_size=100)
        text = "第一段内容。\n\n第二段内容。\n\n第三段内容。"
        chunks = splitter.split_text(text)
        assert len(chunks) >= 1
        assert all(isinstance(c, str) for c in chunks)

    def test_short_text_returns_self(self) -> None:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
        chunks = splitter.split_text("短文本")
        assert chunks == ["短文本"]

    def test_empty_text(self) -> None:
        splitter = RecursiveCharacterTextSplitter(chunk_size=100)
        assert splitter.split_text("") == []

    def test_falls_back_to_char_split(self) -> None:
        """超长无分隔符文本应按字符切分。"""
        splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=0)
        text = "A" * 50
        chunks = splitter.split_text(text)
        assert len(chunks) > 1

    def test_chinese_separators(self) -> None:
        """中文标点应作为分隔符。"""
        splitter = RecursiveCharacterTextSplitter(chunk_size=20)
        text = "第一句。第二句。第三句。"
        chunks = splitter.split_text(text)
        assert len(chunks) >= 1

    def test_custom_separators(self) -> None:
        splitter = RecursiveCharacterTextSplitter(
            separators=["|", ";", ""],
            chunk_size=10,
        )
        text = "a|b|c|d|e"
        chunks = splitter.split_text(text)
        assert len(chunks) >= 1

    def test_split_documents(self) -> None:
        splitter = RecursiveCharacterTextSplitter(chunk_size=50)
        docs = [
            Document(
                text="段落1内容。\n\n段落2内容。\n\n段落3内容。",
                metadata={"page": 1},
            )
        ]
        chunks = splitter.split_documents(docs)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.metadata == {"page": 1}
