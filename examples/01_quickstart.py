"""快速开始示例。

本示例展示 Mini-LangChain 的最基本用法。
默认使用 FakeLLM, 无需任何 API Key 即可运行。

运行方式:
    uv run python examples/01_quickstart.py
"""

from __future__ import annotations

from mini_langchain import (
    FakeLLM,
    LLMChain,
    PromptTemplate,
    StrOutputParser,
)


def demo_prompt_template() -> None:
    """1. 提示词模板。"""
    print("【1】提示词模板")
    print("-" * 40)

    prompt = PromptTemplate("讲一个关于{topic}的{style}")
    result = prompt.invoke({"topic": "猫", "style": "笑话"})
    print(f"  模板: {prompt.template}")
    print(f"  变量: {prompt.input_variables}")
    print(f"  结果: {result}")
    print()


def demo_fake_llm() -> None:
    """2. FakeLLM 三种模式。"""
    print("【2】FakeLLM 三种模式")
    print("-" * 40)

    # echo 模式
    llm_echo = FakeLLM()
    print(f"  echo: {llm_echo.invoke('你好')}")

    # func 模式
    llm_func = FakeLLM(response_func=lambda p: f"收到: {p}")
    print(f"  func: {llm_func.invoke('你好')}")

    # list 模式
    llm_list = FakeLLM(responses=["第一个回复", "第二个回复"])
    print(f"  list: {llm_list.invoke('x')} → {llm_list.invoke('x')}")
    print()


def demo_lcel_chain() -> None:
    """3. LCEL 管道: prompt | llm | parser。"""
    print("【3】LCEL 管道")
    print("-" * 40)

    prompt = PromptTemplate("用中文回答: {question}")
    llm = FakeLLM(response_func=lambda p: f"答案是: {p.split(': ')[-1]}")
    parser = StrOutputParser()

    chain = prompt | llm | parser
    result = chain.invoke({"question": "1+1等于几?"})
    print("  链: prompt | llm | parser")
    print("  输入: {'question': '1+1等于几?'}")
    print(f"  结果: {result}")
    print()


def demo_llm_chain() -> None:
    """4. LLMChain (语法糖)。"""
    print("【4】LLMChain (语法糖)")
    print("-" * 40)

    chain = LLMChain(
        prompt=PromptTemplate("翻译以下文本: {text}"),
        llm=FakeLLM(response_func=lambda p: f"翻译: {p.split(': ')[-1]}"),
    )
    result = chain.invoke({"text": "hello world"})
    print("  输入: {'text': 'hello world'}")
    print(f"  结果: {result}")
    print()


def main() -> None:
    """示例主函数。"""
    print("Mini-LangChain 快速开始")
    print("=" * 50)
    print()

    demo_prompt_template()
    demo_fake_llm()
    demo_lcel_chain()
    demo_llm_chain()

    print("=" * 50)
    print("全部示例运行完成! 无需任何 API Key。")


if __name__ == "__main__":
    main()
