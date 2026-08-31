# Mini-LangChain

> 从零复现 LangChain 核心功能的教学项目。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-green.svg)](https://wanglh39.github.io/mini-langchain/)

**[📖 在线文档](https://wanglh39.github.io/mini-langchain/)** — 完整教学文档（18,000+ 行）

## 项目目标

1. **复现骨架** — 逐一实现 LangChain 核心模块（Runnable、Prompt、LLM、Chain、Memory、RAG、Agent），保留架构设计与接口语义
2. **逐行讲透** — 每个模块从设计动机、架构设计、源码解析、应用场景、优势局限五个维度展开
3. **对比官方** — 每章末尾附"简化版 vs 官方版"的对比分析

## 七层架构

```
Layer 7 · 代理        Agent (ReAct / Plan-Exec)
Layer 6 · 工具        Tool (Calculator / Search / REPL)
Layer 5 · 检索        RAG (Embeddings + VectorStore)
Layer 4 · 记忆        Memory (Buffer / Window / Summary)
Layer 3 · 编排        Chains (LCEL / LLMChain)
Layer 2 · 模型 I/O    Prompt Template + LLM Wrapper
Layer 1 · 地基        Runnable + LCEL + Callbacks
```

## 快速开始

```bash
# 安装依赖 (使用 uv)
uv sync

# 运行示例 (默认使用 FakeLLM, 无需 API Key)
uv run python examples/01_quickstart.py
```

切换为真实 OpenAI 模型：

```bash
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY
```

## 项目结构

```
src/mini_langchain/     # 源码包
  schema/               # Layer 1: Runnable + LCEL + Callbacks
  prompts/              # Layer 2: 提示词模板
  llms/                 # Layer 2: LLM 封装 (FakeLLM + ChatOpenAI)
  chains/               # Layer 3: 链式编排
  memory/               # Layer 4: 对话记忆
  embeddings/           # Layer 5: 嵌入模型
  vectorstores/         # Layer 5: 向量存储
  retrieval/            # Layer 5: 检索与 RAG
  tools/                # Layer 6: 工具
  agents/               # Layer 7: 代理
examples/               # 可运行示例
tests/                  # 测试 (镜像 src 结构)
docs/                   # MkDocs 教学文档
```

## 开发命令

```bash
uv sync                 # 安装依赖
uv run pytest           # 运行测试
uv run ruff check .     # 代码检查
uv run ruff format .    # 代码格式化
uv run mypy src/        # 类型检查
uv run mkdocs serve     # 本地预览文档
```

## 教学文档

文档站点使用 MkDocs Material 搭建，部署在 GitHub Pages。

```bash
# 本地预览
uv run mkdocs serve

# 构建静态站点
uv run mkdocs build
```

## 实现路线图

- [x] **P0** 项目初始化
- [x] **P1** Foundation: Runnable + LCEL + Callback + OutputParser
- [x] **P2** Model I/O: Prompt + LLM + FakeLLM + LLMChain
- [x] **P3** Chains: LCEL 完整 + Sequential + Router
- [x] **P4** Memory: Buffer / Window / Summary
- [x] **P5** RAG: Embeddings + VectorStore + RetrievalQA
- [x] **P6** Tools + Agents: BaseTool + ReAct + AgentExecutor
- [x] **P7** 工程化: 测试补全 + CI + GitHub Pages 上线

## License

MIT