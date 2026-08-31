"""Layer 5 · 嵌入模型。

- Embeddings:      嵌入抽象基类
- FakeEmbeddings:  教学用假嵌入 (SHA256 确定性哈希)
- OpenAIEmbeddings: OpenAI 真实嵌入
"""

from mini_langchain.embeddings.base import Embeddings, FakeEmbeddings, OpenAIEmbeddings

__all__ = [
    "Embeddings",
    "FakeEmbeddings",
    "OpenAIEmbeddings",
]
