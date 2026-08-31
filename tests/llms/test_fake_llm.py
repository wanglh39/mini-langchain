"""BaseLLM 与 FakeLLM 测试。"""

from __future__ import annotations

import pytest

from mini_langchain.llms import BaseLLM, FakeLLM
from mini_langchain.schema import CallbackManager, LoggingCallbackHandler


class TestFakeLLM:
    """FakeLLM 三种模式测试。"""

    def test_echo_mode(self) -> None:
        """默认模式：回显输入。"""
        llm = FakeLLM()
        result = llm.invoke("你好")
        assert result == "FakeLLM 收到: 你好"

    def test_list_mode(self) -> None:
        """列表模式：按顺序返回。"""
        llm = FakeLLM(responses=["回复1", "回复2", "回复3"])
        assert llm.invoke("任何") == "回复1"
        assert llm.invoke("任何") == "回复2"
        assert llm.invoke("任何") == "回复3"
        # 列表耗尽后回退到 echo
        assert "FakeLLM" in llm.invoke("任何")

    def test_func_mode(self) -> None:
        """函数模式：自定义逻辑。"""
        llm = FakeLLM(response_func=str.upper)
        assert llm.invoke("hello") == "HELLO"

    def test_remaining_responses(self) -> None:
        llm = FakeLLM(responses=["a", "b"])
        assert llm.remaining_responses == 2
        llm.invoke("x")
        assert llm.remaining_responses == 1

    def test_repr(self) -> None:
        assert "FakeLLM" in repr(FakeLLM())
        assert "func" in repr(FakeLLM(response_func=str.upper))
        assert "list" in repr(FakeLLM(responses=["a"]))

    def test_in_pipe(self) -> None:
        """FakeLLM 在管道中。"""
        from mini_langchain.schema import RunnableLambda, StrOutputParser

        chain = (
            RunnableLambda(lambda x: f"问: {x}")
            | FakeLLM(response_func=str.upper)
            | StrOutputParser()
        )
        result = chain.invoke("你好")
        assert result == "问: 你好"


class TestBaseLLMCallbacks:
    """BaseLLM 回调集成测试。"""

    def test_on_llm_start_and_end(self) -> None:
        """invoke 应触发 on_llm_start 和 on_llm_end。"""
        events: list[str] = []

        class TrackingHandler(LoggingCallbackHandler):
            def __init__(self):
                super().__init__(verbose=False)
                self.events = events

            def on_llm_start(self, serialized, prompts, run_id, **kwargs):
                events.append("start")

            def on_llm_end(self, response, run_id, **kwargs):
                events.append("end")

        llm = FakeLLM(response_func=str.upper)
        manager = CallbackManager([TrackingHandler()])
        result = llm.invoke("hello", config={"callbacks": manager})

        assert result == "HELLO"
        assert events == ["start", "end"]

    def test_on_error(self) -> None:
        """_generate 抛异常时应触发 on_error。"""
        events: list[str] = []

        class ErrorHandler(LoggingCallbackHandler):
            def __init__(self):
                super().__init__(verbose=False)

            def on_error(self, error, run_id, **kwargs):
                events.append("error")

        class ErrorLLM(BaseLLM):
            def _generate(self, prompt: str) -> str:
                raise RuntimeError("模拟错误")

        llm = ErrorLLM()
        manager = CallbackManager([ErrorHandler()])

        with pytest.raises(RuntimeError, match="模拟错误"):
            llm.invoke("test", config={"callbacks": manager})

        assert events == ["error"]

    def test_no_callbacks(self) -> None:
        """无回调时正常工作。"""
        llm = FakeLLM(response_func=str.upper)
        assert llm.invoke("hello") == "HELLO"

    def test_llm_type(self) -> None:
        assert FakeLLM().llm_type == "FakeLLM"
