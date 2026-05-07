from __future__ import annotations

import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from agent import ReActAgent
from llm_client import HelloAgentsLLM
from tools import ToolExecutor, mock_search, serper_search


def _configure_console_encoding() -> None:
    """Avoid UnicodeEncodeError on Windows terminals with non-UTF-8 encoding."""
    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def main() -> None:
    _configure_console_encoding()

    env_path = Path(__file__).resolve().with_name(".env")
    load_dotenv(env_path)

    llm_client = HelloAgentsLLM()

    tool_executor = ToolExecutor()
    search_tool = serper_search if os.getenv("SERPER_API_KEY") else mock_search
    search_description = (
        "使用 Serper API 检索给定主题的联网搜索结果。"
        if os.getenv("SERPER_API_KEY")
        else "用于检索给定主题的模拟搜索结果。"
    )
    tool_executor.registerTool(
        "Search",
        search_description,
        search_tool,
    )

    agent = ReActAgent(
        llm_client=llm_client,
        tool_executor=tool_executor,
        max_steps=5,
    )

    question = input("请输入问题: ")
    print(f"用户问题: {question}")

    result = agent.run(question)
    if result:
        print(f"\n最终结果:\n{result}")
    else:
        print("\n未能成功完成任务。")


if __name__ == "__main__":
    main()
