"""Embeddings —— 嵌入模型抽象。

设计动机:
    RAG 的基础是**向量检索**：将文本转为向量，用向量相似度衡量语义相似性。
    Embeddings 负责这个"文本 → 向量"的转换。

    两种嵌入需求:
    - embed_documents: 批量嵌入文档（建库时）
    - embed_query: 嵌入查询（检索时）

    某些模型对文档和查询使用不同的嵌入策略（如不对称嵌入），
    因此分开两个方法。

架构设计:
    Embeddings
        ├── embed_documents(texts) → list[vector]   # 批量嵌入
        └── embed_query(text) → vector              # 查询嵌入

    FakeEmbeddings: 用 SHA256 确定性哈希生成向量，无需 API Key
    OpenAIEmbeddings: 调用 OpenAI Embeddings API（可选）

对比官方 LangChain:
    官方版有 30+ 种 Embeddings 集成。本教学版仅实现 Fake + 接口。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass


class Embeddings:
    """嵌入模型抽象基类。

    子类需实现 :meth:`embed_documents` 和 :meth:`embed_query`。
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入文档文本。

        参数:
            texts: 文档文本列表

        返回:
            向量列表，每个向量是一个 float 列表
        """
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        """嵌入查询文本。

        参数:
            text: 查询文本

        返回:
            查询的向量表示
        """
        raise NotImplementedError


class FakeEmbeddings(Embeddings):
    """教学用假嵌入，用 SHA256 确定性哈希生成向量。

    特点:
    - 无需 API Key，零依赖
    - 确定性：相同文本永远生成相同向量
    - L2 归一化：向量长度为 1，便于余弦相似度计算
    - 语义无关：不真正理解语义，仅用于教学演示

    用法::

        embeddings = FakeEmbeddings(dim=64)
        vec = embeddings.embed_query("你好")
        # vec 是长度为 64 的归一化向量
    """

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        """用 SHA256 确定性哈希生成归一化向量。"""
        needed = self.dim * 4  # 每个float需要4字节
        result = b""
        counter = 0
        while len(result) < needed:
            result += hashlib.sha256(f"{text}:{counter}".encode()).digest()
            counter += 1

        arr = np.frombuffer(result[:needed], dtype=np.float32).astype(np.float64)
        arr = arr[: self.dim]

        # L2 归一化
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm

        return [float(x) for x in arr.tolist()]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def __repr__(self) -> str:
        return f"FakeEmbeddings(dim={self.dim})"


class OpenAIEmbeddings(Embeddings):
    """OpenAI 嵌入模型（可选，需安装 openai 包）。

    用法::

        import os
        os.environ["OPENAI_API_KEY"] = "sk-..."

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vec = embeddings.embed_query("你好")
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._base_url = base_url

    def _get_client(self) -> Any:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "使用 OpenAIEmbeddings 需要安装 openai 包: uv sync --extra openai"
            ) from e

        import os

        return OpenAI(
            api_key=self._api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=self._base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        response = client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def __repr__(self) -> str:
        return f"OpenAIEmbeddings(model={self.model!r})"
