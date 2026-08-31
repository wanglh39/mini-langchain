"""PromptTemplate —— 提示词模板。

设计动机:
    LLM 的输入是纯文本，但应用中很少写死整段文本。
    通常有一个固定模板 + 若干动态变量::

        "请用{language}写一个关于{topic}的{style}"

    PromptTemplate 负责变量插值，将模板 + 变量 → 完整提示词。

    关键设计：**PromptTemplate 是 Runnable[dict, str]**。
    输入是变量字典，输出是格式化后的字符串。
    因此它能直接参与 LCEL 管道::

        chain = prompt | llm | parser
        chain.invoke({"topic": "猫"})  # prompt 先把 dict → str

架构设计:
    PromptTemplate(Runnable[dict, str])
        ├── template: str              # 模板字符串（含 {variable} 占位符）
        ├── input_variables: list[str] # 变量名列表（可自动提取）
        ├── partial_variables: dict    # 预填充变量
        ├── invoke(dict) → str         # Runnable 接口
        └── partial(**kwargs)          # 预填充，返回新模板

对比官方 LangChain:
    官方版支持 jinja2 模板引擎、MessagesPlaceholder、
    必须验证所有变量都已提供等。本教学版用 str.format，简洁够用。
"""

from __future__ import annotations

import string
from typing import Any, TypeVar

from mini_langchain.schema.runnable import Runnable, RunnableConfig

Input = TypeVar("Input")
Output = TypeVar("Output")


class PromptTemplate(Runnable[dict[str, Any], str]):
    """提示词模板：变量插值 → 格式化字符串。

    用法::

        prompt = PromptTemplate("讲一个关于{topic}的笑话")
        result = prompt.invoke({"topic": "猫"})
        # "讲一个关于猫的笑话"

    在管道中使用::

        chain = prompt | llm | parser
        chain.invoke({"topic": "猫"})

    预填充部分变量::

        prompt = PromptTemplate("用{language}写关于{topic}的内容")
        chinese_prompt = prompt.partial(language="中文")
        chinese_prompt.invoke({"topic": "猫"})
        # "用中文写关于猫的内容"
    """

    def __init__(
        self,
        template: str,
        input_variables: list[str] | None = None,
        partial_variables: dict[str, Any] | None = None,
    ) -> None:
        self.template = template
        self._formatter = string.Formatter()
        self.input_variables: list[str] = (
            input_variables if input_variables is not None else self._extract_variables(template)
        )
        self.partial_variables: dict[str, Any] = partial_variables or {}

    @staticmethod
    def _extract_variables(template: str) -> list[str]:
        """从模板字符串中自动提取变量名。

        例如 ``"你好{name}，你{age}岁"`` → ``["name", "age"]``
        """
        formatter = string.Formatter()
        return [field_name for _, field_name, _, _ in formatter.parse(template) if field_name]

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> str:
        """格式化模板：合并 partial_variables 和 input，插值。

        参数:
            input: 变量字典，键应覆盖 input_variables
            config: 运行配置（暂未使用）

        返回:
            格式化后的字符串
        """
        variables = {**self.partial_variables, **input}
        return self.template.format(**variables)

    def partial(self, **kwargs: Any) -> PromptTemplate:
        """预填充部分变量，返回新的 PromptTemplate。

        原模板不变，返回新实例。这在需要分步填充变量时很有用::

            prompt = PromptTemplate("{style}关于{topic}的内容")
            funny = prompt.partial(style="搞笑地写")
            funny.invoke({"topic": "猫"})  # "搞笑地写关于猫的内容"
        """
        new_partial = {**self.partial_variables, **kwargs}
        return PromptTemplate(
            template=self.template,
            input_variables=self.input_variables,
            partial_variables=new_partial,
        )

    @classmethod
    def from_template(cls, template: str) -> PromptTemplate:
        """从模板字符串创建 PromptTemplate（自动提取变量）。

        等价于直接调用构造函数，但语义更清晰::

            prompt = PromptTemplate.from_template("你好{name}")
        """
        return cls(template=template)

    def __repr__(self) -> str:
        return f"PromptTemplate(template={self.template!r})"
