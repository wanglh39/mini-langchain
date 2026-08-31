"""DocumentLoader 测试。"""

from __future__ import annotations

from pathlib import Path

from mini_langchain.retrieval import (
    BaseLoader,
    TextLoader,
    TextSplitterLoader,
)


class TestTextLoader:
    """TextLoader 测试。"""

    def test_is_base_loader(self) -> None:
        loader = TextLoader("dummy.txt")
        assert isinstance(loader, BaseLoader)

    def test_load_file(self, tmp_path: Path) -> None:
        file = tmp_path / "test.txt"
        file.write_text("文件内容", encoding="utf-8")
        loader = TextLoader(file)
        docs = loader.load()
        assert len(docs) == 1
        assert docs[0].text == "文件内容"
        assert docs[0].metadata["source"] == str(file)

    def test_metadata(self, tmp_path: Path) -> None:
        file = tmp_path / "test.txt"
        file.write_text("内容", encoding="utf-8")
        loader = TextLoader(file, metadata={"author": "张三"})
        docs = loader.load()
        assert docs[0].metadata["author"] == "张三"
        assert docs[0].metadata["source"] == str(file)

    def test_encoding(self, tmp_path: Path) -> None:
        file = tmp_path / "test.txt"
        file.write_text("中文内容", encoding="gbk")
        loader = TextLoader(file, encoding="gbk")
        docs = loader.load()
        assert docs[0].text == "中文内容"

    def test_lazy_load(self, tmp_path: Path) -> None:
        file = tmp_path / "test.txt"
        file.write_text("内容", encoding="utf-8")
        loader = TextLoader(file)
        docs = list(loader.lazy_load())
        assert len(docs) == 1
        assert docs[0].text == "内容"

    def test_repr(self, tmp_path: Path) -> None:
        loader = TextLoader(tmp_path / "test.txt")
        assert "test.txt" in repr(loader)


class TestTextSplitterLoader:
    """TextSplitterLoader 测试。"""

    def test_load_and_split(self, tmp_path: Path) -> None:
        file = tmp_path / "test.txt"
        file.write_text("段落1\n\n段落2\n\n段落3", encoding="utf-8")
        loader = TextSplitterLoader(
            file_path=file,
            splitter=character_text_splitter_stub(chunk_size=3),
        )
        docs = loader.load()
        assert len(docs) == 3
        for doc in docs:
            assert "source" in doc.metadata


def character_text_splitter_stub(chunk_size: int = 400):
    """避免循环导入的便捷函数。"""
    from mini_langchain.retrieval import CharacterTextSplitter

    return CharacterTextSplitter(separator="\n\n", chunk_size=chunk_size)
