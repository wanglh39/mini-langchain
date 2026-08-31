"""ChatOpenAI —— OpenAI 兼容接口的真实实现。

设计动机:
    教学版默认用 FakeLLM，但最终需要对接真实模型验证效果。
    ChatOpenAI 调用 OpenAI 兼容 API，支持:
    - OpenAI 官方接口
    - 第三方兼容接口（如 Azure OpenAI、本地 vLLM 等）

架构设计:
    ChatOpenAI(BaseLLM)
        ├── __init__(model, api_key, temperature, base_url)
        ├── _generate(prompt) → str    # 调用 OpenAI API
        └── ainvoke(prompt) → str      # 原生异步（用 openai.AsyncOpenAI）

    ChatPromptTemplate 输出的格式化字符串会被解析为消息列表:
        "System: 你是助手\\nHuman: 你好"
        → [{"role": "system", "content": "你是助手"},
           {"role": "user", "content": "你好"}]

对比官方 LangChain:
    官方版有完整的流式、function calling、tool use、
    token 计数、重试等。本教学版仅实现基本对话。
"""

from __future__ import annotations

import os

from mini_langchain.llms.base import BaseLLM


class ChatOpenAI(BaseLLM):
    """OpenAI 兼容接口的 LLM 封装。

    需要安装 openai 包: ``uv sync --extra openai``

    用法::

        import os
        os.environ["OPENAI_API_KEY"] = "sk-..."

        llm = ChatOpenAI(model="gpt-4o-mini")
        result = llm.invoke("你好")

    在管道中使用::

        chain = prompt | ChatOpenAI() | parser
        chain.invoke({"topic": "猫"})

    支持第三方兼容接口::

        llm = ChatOpenAI(
            model="local-model",
            base_url="http://localhost:8080/v1",
            api_key="not-needed",
        )
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        temperature: float = 0.7,
        base_url: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.base_url = base_url
        self.max_tokens = max_tokens
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")

    @property
    def llm_type(self) -> str:
        return f"chat-openai({self.model})"

    def _generate(self, prompt: str) -> str:
        """调用 OpenAI Chat Completion API。

        将 prompt 字符串解析为消息列表，然后调用 API。
        """
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("使用 ChatOpenAI 需要安装 openai 包: uv sync --extra openai") from e

        client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        messages = self._parse_prompt_to_messages(prompt)

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""

    async def _agenerate(self, prompt: str) -> str:
        """异步调用 OpenAI API。"""
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise ImportError("使用 ChatOpenAI 需要安装 openai 包: uv sync --extra openai") from e

        client = AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)
        messages = self._parse_prompt_to_messages(prompt)

        response = await client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""

    @staticmethod
    def _parse_prompt_to_messages(prompt: str) -> list[dict[str, str]]:
        """将格式化字符串解析为 OpenAI 消息列表。

        输入格式（ChatPromptTemplate 输出）::

            System: 你是助手
            Human: 你好

        输出::

            [{"role": "system", "content": "你是助手"},
             {"role": "user", "content": "你好"}]

        若不含角色标记，整体作为 user 消息。
        """
        role_mapping = {
            "system": "system",
            "human": "user",
            "user": "user",
            "ai": "assistant",
            "assistant": "assistant",
        }

        messages: list[dict[str, str]] = []
        lines = prompt.strip().split("\n")

        for line in lines:
            parsed = False
            for prefix, openai_role in role_mapping.items():
                marker = f"{prefix.capitalize()}:"
                if line.startswith(marker):
                    content = line[len(marker) :].strip()
                    messages.append({"role": openai_role, "content": content})
                    parsed = True
                    break
            if not parsed:
                messages.append({"role": "user", "content": line})

        return messages if messages else [{"role": "user", "content": prompt}]

    def __repr__(self) -> str:
        return f"ChatOpenAI(model={self.model!r})"
