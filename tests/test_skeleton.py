"""骨架验证测试。

验证 P0 阶段搭建的项目骨架基本可用:
    - 包可导入
    - 版本号正确
    - 各子包存在
"""

from __future__ import annotations

import importlib

import pytest


def test_package_importable() -> None:
    """主包可正常导入。"""
    import mini_langchain

    assert mini_langchain.__version__ == "0.1.0"


@pytest.mark.parametrize(
    "module_name",
    [
        "mini_langchain.schema",
        "mini_langchain.prompts",
        "mini_langchain.llms",
        "mini_langchain.chains",
        "mini_langchain.memory",
        "mini_langchain.embeddings",
        "mini_langchain.vectorstores",
        "mini_langchain.retrieval",
        "mini_langchain.tools",
        "mini_langchain.agents",
    ],
)
def test_subpackage_importable(module_name: str) -> None:
    """所有子包可正常导入。"""
    module = importlib.import_module(module_name)
    assert module is not None
