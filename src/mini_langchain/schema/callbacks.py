"""回调系统。

为整个框架提供钩子机制，用于日志、监控、LangSmith 集成等。
每个组件在执行的关键节点触发回调事件。

设计动机:
    LLM 应用的调试和监控极其困难——你无法"步进"进入一个 API 调用。
    回调系统提供了"观察"执行过程的统一手段:
    - 记录每次 LLM 调用的输入输出
    - 追踪链的执行路径
    - 捕获异常和性能数据
    - 对接 LangSmith 等监控平台

架构设计:
    BaseCallbackHandler (定义钩子接口)
        ↓ 被多个实现继承
    CallbackManager (聚合多个 handler, 转发事件)
        ↓ 传入 RunnableConfig
    Runnable.invoke(input, config={"callbacks": manager})

对比官方 LangChain:
    官方版定义了 ~20 个钩子方法（含异步版本），支持线程安全、
    run tree 嵌套追踪。本教学版保留 8 个同步钩子，足以理解设计思想。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

if TYPE_CHECKING:
    pass


class BaseCallbackHandler:
    """回调处理器基类。

    子类按需重写钩子方法。未重写的方法默认空实现（no-op）。
    每个钩子都接收 ``run_id`` 用于关联同一次执行的事件。
    """

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """链开始执行时触发。"""

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """链执行完成时触发。"""

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """LLM 开始调用时触发。"""

    def on_llm_end(
        self,
        response: Any,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """LLM 调用完成时触发。"""

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """工具开始执行时触发。"""

    def on_tool_end(
        self,
        output: Any,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """工具执行完成时触发。"""

    def on_text(
        self,
        text: str,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """任意文本事件（如 Agent 的中间思考）。"""

    def on_error(
        self,
        error: BaseException,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """执行出错时触发。"""


class CallbackManager:
    """回调管理器：聚合多个 handler，统一转发事件。

    用法::

        manager = CallbackManager([handler1, handler2])
        config = {"callbacks": manager}
        chain.invoke(input, config=config)

    每个事件方法返回 ``run_id``，方便调用方关联事件。
    若未传入 ``run_id``，则自动生成一个新的 UUID。
    """

    def __init__(self, handlers: list[BaseCallbackHandler] | None = None) -> None:
        self.handlers: list[BaseCallbackHandler] = handlers or []

    def add_handler(self, handler: BaseCallbackHandler) -> None:
        """添加回调处理器。"""
        self.handlers.append(handler)

    def _trigger(self, method_name: str, *args: Any, **kwargs: Any) -> None:
        """转发事件给所有 handler 的内部辅助方法。"""
        for handler in self.handlers:
            getattr(handler, method_name)(*args, **kwargs)

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_chain_start", serialized, inputs, rid, **kwargs)
        return rid

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_chain_end", outputs, rid, **kwargs)
        return rid

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_llm_start", serialized, prompts, rid, **kwargs)
        return rid

    def on_llm_end(
        self,
        response: Any,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_llm_end", response, rid, **kwargs)
        return rid

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_tool_start", serialized, input_str, rid, **kwargs)
        return rid

    def on_tool_end(
        self,
        output: Any,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_tool_end", output, rid, **kwargs)
        return rid

    def on_text(
        self,
        text: str,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_text", text, rid, **kwargs)
        return rid

    def on_error(
        self,
        error: BaseException,
        run_id: UUID | None = None,
        **kwargs: Any,
    ) -> UUID:
        rid = run_id or uuid4()
        self._trigger("on_error", error, rid, **kwargs)
        return rid


class LoggingCallbackHandler(BaseCallbackHandler):
    """简单的日志回调处理器：将所有事件打印到控制台。

    教学示例中最常用的 handler，帮助理解回调触发时机。
    """

    def __init__(self, *, verbose: bool = True) -> None:
        self.verbose = verbose

    def _log(self, event: str, run_id: UUID, **data: Any) -> None:
        if self.verbose:
            print(f"[回调] {event} | run_id={run_id.hex[:8]} | {data}")

    def on_chain_start(
        self, serialized: dict[str, Any], inputs: dict[str, Any], run_id: UUID, **kwargs: Any
    ) -> None:
        self._log("链开始", run_id, name=serialized.get("name"), inputs=inputs)

    def on_chain_end(self, outputs: dict[str, Any], run_id: UUID, **kwargs: Any) -> None:
        self._log("链结束", run_id, outputs=outputs)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._log("LLM开始", run_id, name=serialized.get("name"), prompts=prompts)

    def on_llm_end(self, response: Any, run_id: UUID, **kwargs: Any) -> None:
        self._log("LLM结束", run_id, response=response)

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, run_id: UUID, **kwargs: Any
    ) -> None:
        self._log("工具开始", run_id, name=serialized.get("name"), input=input_str)

    def on_tool_end(self, output: Any, run_id: UUID, **kwargs: Any) -> None:
        self._log("工具结束", run_id, output=output)

    def on_text(self, text: str, run_id: UUID, **kwargs: Any) -> None:
        self._log("文本", run_id, text=text[:100])

    def on_error(self, error: BaseException, run_id: UUID, **kwargs: Any) -> None:
        self._log("错误", run_id, error=str(error))


def ensure_callback_manager(
    config: dict[str, Any] | None,
) -> CallbackManager | None:
    """从 config 字典中提取 CallbackManager。

    若 config 为 None 或不含 "callbacks" 键，返回 None。
    若 "callbacks" 是单个 handler，包装为 CallbackManager。
    """
    if config is None:
        return None
    callbacks = config.get("callbacks")
    if callbacks is None:
        return None
    if isinstance(callbacks, CallbackManager):
        return callbacks
    if isinstance(callbacks, BaseCallbackHandler):
        return CallbackManager([callbacks])
    if isinstance(callbacks, list):
        return CallbackManager(callbacks)
    return None
