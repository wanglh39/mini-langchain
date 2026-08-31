"""BaseLLM —— LLM 模型抽象基类。

设计动机:
    不同的 LLM（OpenAI、Anthropic、本地模型、FakeLLM）有完全不同的
    API 调用方式，但对上层来说它们都是 ``str → str`` 的函数。

    BaseLLM 统一了这个接口，并集成了回调系统：
    - 子类只需实现 ``_generate(prompt) → response``
    - ``invoke`` 自动处理回调触发（on_llm_start / on_llm_end / on_error）

    这是**模板方法模式**：invoke 定义执行骨架，_generate 是可变部分。

架构设计:
    BaseLLM(Runnable[str, str])
        ├── _generate(prompt) → str        # 子类实现：实际调用模型
        ├── invoke(prompt, config) → str   # 模板方法：回调 + _generate
        └── llm_type: str                  # 模型类型标识

对比官方 LangChain:
    官方版区分 BaseLLM（补全模型）和 BaseChatModel（对话模型），
    有完整的 token 计数、停止条件、流式生成等。
    本教学版统一为 BaseLLM，足够理解抽象与回调集成。
"""

from __future__ import annotations

from mini_langchain.schema.callbacks import ensure_callback_manager
from mini_langchain.schema.runnable import Runnable, RunnableConfig


class BaseLLM(Runnable[str, str]):
    """LLM 抽象基类。

    子类只需实现 :meth:`_generate` 方法::

        class MyLLM(BaseLLM):
            def _generate(self, prompt: str) -> str:
                return call_api(prompt)

    invoke 会自动触发回调::

        llm = MyLLM()
        result = llm.invoke("你好", config={"callbacks": manager})
        # 内部流程: on_llm_start → _generate → on_llm_end
    """

    @property
    def llm_type(self) -> str:
        """模型类型标识，默认为类名。"""
        return type(self).__name__

    def _generate(self, prompt: str) -> str:
        """实际调用模型，返回回复文本。子类必须实现。

        参数:
            prompt: 完整的提示词字符串

        返回:
            模型回复文本
        """
        raise NotImplementedError(f"{type(self).__name__} 未实现 _generate 方法")

    def invoke(self, input: str, config: RunnableConfig | None = None) -> str:
        """模板方法：回调包裹 _generate。

        执行流程:
        1. 触发 ``on_llm_start`` 回调
        2. 调用 ``_generate`` 实际执行
        3. 成功 → 触发 ``on_llm_end``，返回结果
        4. 失败 → 触发 ``on_error``，重新抛出异常
        """
        manager = ensure_callback_manager(config)

        run_id = None
        if manager:
            run_id = manager.on_llm_start(
                serialized={"name": self.llm_type},
                prompts=[input],
            )

        try:
            result = self._generate(input)
        except Exception as e:
            if manager and run_id:
                manager.on_error(error=e, run_id=run_id)
            raise

        if manager and run_id:
            manager.on_llm_end(response=result, run_id=run_id)

        return result

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
