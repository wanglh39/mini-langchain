"""回调系统测试。

覆盖:
    - BaseCallbackHandler 默认 no-op
    - CallbackManager 事件转发
    - LoggingCallbackHandler 输出
    - ensure_callback_manager 工具函数
"""

from __future__ import annotations

from uuid import uuid4

from mini_langchain.schema.callbacks import (
    BaseCallbackHandler,
    CallbackManager,
    LoggingCallbackHandler,
    ensure_callback_manager,
)


class TestBaseCallbackHandler:
    """BaseCallbackHandler 基类测试。"""

    def test_all_hooks_are_noop(self) -> None:
        """未重写的钩子方法应为 no-op（不抛异常）。"""
        handler = BaseCallbackHandler()
        run_id = uuid4()

        handler.on_chain_start({}, {}, run_id)
        handler.on_chain_end({}, run_id)
        handler.on_llm_start({}, ["prompt"], run_id)
        handler.on_llm_end("response", run_id)
        handler.on_tool_start({}, "input", run_id)
        handler.on_tool_end("output", run_id)
        handler.on_text("text", run_id)
        handler.on_error(Exception("test"), run_id)


class TestCallbackManager:
    """CallbackManager 测试。"""

    def test_event_forwarding(self) -> None:
        """事件应转发给所有 handler。"""
        events: list[str] = []

        class TrackingHandler(BaseCallbackHandler):
            def on_chain_start(self, serialized, inputs, run_id, **kwargs):
                events.append("chain_start")

            def on_chain_end(self, outputs, run_id, **kwargs):
                events.append("chain_end")

        manager = CallbackManager([TrackingHandler(), TrackingHandler()])
        manager.on_chain_start({}, {})
        manager.on_chain_end({})

        assert events == ["chain_start", "chain_start", "chain_end", "chain_end"]

    def test_add_handler(self) -> None:
        manager = CallbackManager()
        assert len(manager.handlers) == 0

        manager.add_handler(BaseCallbackHandler())
        assert len(manager.handlers) == 1

    def test_run_id_generation(self) -> None:
        """未传入 run_id 时自动生成。"""
        manager = CallbackManager([BaseCallbackHandler()])
        rid = manager.on_chain_start({}, {})
        assert rid is not None

    def test_run_id_passthrough(self) -> None:
        """传入 run_id 时原样返回。"""
        manager = CallbackManager([BaseCallbackHandler()])
        custom_id = uuid4()
        rid = manager.on_chain_start({}, {}, run_id=custom_id)
        assert rid == custom_id

    def test_multiple_handlers(self) -> None:
        results: list[int] = []

        class HandlerA(BaseCallbackHandler):
            def on_text(self, text, run_id, **kwargs):
                results.append(1)

        class HandlerB(BaseCallbackHandler):
            def on_text(self, text, run_id, **kwargs):
                results.append(2)

        manager = CallbackManager([HandlerA(), HandlerB()])
        manager.on_text("hello")
        assert results == [1, 2]


class TestLoggingCallbackHandler:
    """LoggingCallbackHandler 测试。"""

    def test_verbose_output(self, capsys) -> None:
        handler = LoggingCallbackHandler(verbose=True)
        manager = CallbackManager([handler])
        manager.on_text("测试文本")
        captured = capsys.readouterr()
        assert "回调" in captured.out
        assert "文本" in captured.out

    def test_silent_mode(self, capsys) -> None:
        handler = LoggingCallbackHandler(verbose=False)
        manager = CallbackManager([handler])
        manager.on_text("测试文本")
        captured = capsys.readouterr()
        assert captured.out == ""


class TestEnsureCallbackManager:
    """ensure_callback_manager 工具函数测试。"""

    def test_none_config(self) -> None:
        assert ensure_callback_manager(None) is None

    def test_no_callbacks_key(self) -> None:
        assert ensure_callback_manager({}) is None

    def test_with_callback_manager(self) -> None:
        manager = CallbackManager()
        result = ensure_callback_manager({"callbacks": manager})
        assert result is manager

    def test_with_single_handler(self) -> None:
        handler = BaseCallbackHandler()
        result = ensure_callback_manager({"callbacks": handler})
        assert isinstance(result, CallbackManager)
        assert len(result.handlers) == 1

    def test_with_handler_list(self) -> None:
        handlers = [BaseCallbackHandler(), BaseCallbackHandler()]
        result = ensure_callback_manager({"callbacks": handlers})
        assert isinstance(result, CallbackManager)
        assert len(result.handlers) == 2
