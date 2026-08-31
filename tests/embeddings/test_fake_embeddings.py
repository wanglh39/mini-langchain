"""FakeEmbeddings 测试。"""

from __future__ import annotations

import numpy as np

from mini_langchain.embeddings import Embeddings, FakeEmbeddings


class TestFakeEmbeddings:
    """FakeEmbeddings 测试。"""

    def test_is_embeddings(self) -> None:
        embeddings = FakeEmbeddings(dim=64)
        assert isinstance(embeddings, Embeddings)

    def test_embed_query_dimension(self) -> None:
        embeddings = FakeEmbeddings(dim=64)
        vec = embeddings.embed_query("你好")
        assert len(vec) == 64

    def test_embed_documents(self) -> None:
        embeddings = FakeEmbeddings(dim=32)
        vecs = embeddings.embed_documents(["文本1", "文本2", "文本3"])
        assert len(vecs) == 3
        for vec in vecs:
            assert len(vec) == 32

    def test_deterministic(self) -> None:
        """相同文本应生成相同向量。"""
        embeddings = FakeEmbeddings(dim=64)
        vec1 = embeddings.embed_query("测试文本")
        vec2 = embeddings.embed_query("测试文本")
        assert vec1 == vec2

    def test_different_text_different_vec(self) -> None:
        """不同文本应生成不同向量。"""
        embeddings = FakeEmbeddings(dim=64)
        vec1 = embeddings.embed_query("猫")
        vec2 = embeddings.embed_query("狗")
        assert vec1 != vec2

    def test_l2_normalized(self) -> None:
        """向量应 L2 归一化（长度为 1）。"""
        embeddings = FakeEmbeddings(dim=64)
        vec = embeddings.embed_query("任意文本")
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 1e-5

    def test_default_dim(self) -> None:
        embeddings = FakeEmbeddings()
        vec = embeddings.embed_query("x")
        assert len(vec) == 128

    def test_repr(self) -> None:
        embeddings = FakeEmbeddings(dim=64)
        assert "64" in repr(embeddings)
