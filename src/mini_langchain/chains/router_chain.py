"""RouterChain —— 动态路由链。

设计动机:
    有些场景需要根据输入**动态选择**不同的处理链:
    - 数学问题 → 计算器链
    - 历史问题 → 知识检索链
    - 闲聊 → 直接回复链

    RouterChain 用一个路由函数判断输入类型，然后分发到对应的链。
    这是**策略模式**在 LLM 应用中的体现。

架构设计:
    RouterChain(Runnable[dict, Any])
        ├── routes: dict[str, Runnable]    # 路由表: 名称 → 链
        ├── router_func: Callable          # 路由函数: input → 路由名称
        └── default_key: str               # 默认路由（兜底）

    执行流程:
        key = router_func(input)
        chain = routes.get(key, routes[default_key])
        return chain.invoke(input)

对比 LCEL:
    LCEL 是静态组合（编译时确定流程），
    RouterChain 是动态分发（运行时确定流程）。
    两者可以嵌套使用::

        router = RouterChain(
            routes={
                "math": math_prompt | llm | parser,
                "chat": chat_prompt | llm | parser,
            },
            router_func=classify,
        )
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mini_langchain.schema.runnable import Runnable, RunnableConfig

if TYPE_CHECKING:
    from collections.abc import Callable


class RouterChain(Runnable[dict[str, Any], Any]):
    """路由链：根据输入动态选择不同的链执行。

    用法::

        from mini_langchain import PromptTemplate, FakeLLM

        math_chain = PromptTemplate("计算: {question}") | FakeLLM()
        chat_chain = PromptTemplate("聊天: {question}") | FakeLLM()

        router = RouterChain(
            routes={"math": math_chain, "chat": chat_chain},
            router_func=lambda x: "math" if "计算" in x["question"] else "chat",
        )

        result = router.invoke({"question": "计算 1+1"})
        # 路由到 math_chain
    """

    def __init__(
        self,
        routes: dict[str, Runnable[Any, Any]],
        router_func: Callable[[dict[str, Any]], str],
        default_key: str | None = None,
    ) -> None:
        if not routes:
            raise ValueError("RouterChain 至少需要一条路由")
        self.routes: dict[str, Runnable[Any, Any]] = routes
        self.router_func = router_func
        self.default_key = default_key

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> Any:
        """路由并执行。

        1. 调用 router_func 得到路由键
        2. 从 routes 中查找对应链
        3. 若未找到，使用 default_key 对应的链
        4. 若 default 也未找到，抛出 KeyError
        """
        key = self.router_func(input)

        chain = self.routes.get(key)
        if chain is None and self.default_key is not None:
            chain = self.routes.get(self.default_key)
        if chain is None:
            raise KeyError(f"路由键 '{key}' 未找到，且默认路由 '{self.default_key}' 也未配置")

        return chain.invoke(input, config)

    def __repr__(self) -> str:
        keys = ", ".join(self.routes.keys())
        return f"RouterChain(routes=[{keys}])"
