from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

import requests
from dotenv import load_dotenv


ToolFunc = Callable[[str], str]
SERPER_API_URL = "https://google.serper.dev/search"


class ToolExecutor:
    """Register and execute external tools used by the agent."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolFunc] = {}
        self._descriptions: Dict[str, str] = {}

    def registerTool(self, name: str, description: str, func: ToolFunc) -> None:
        if name in self._tools:
            print(f"Warning: tool '{name}' already exists and will be overwritten.")

        self._tools[name] = func
        self._descriptions[name] = description

    def getTool(self, name: str) -> Optional[ToolFunc]:
        return self._tools.get(name)

    def getAvailableTools(self) -> str:
        if not self._tools:
            return "- No tools available"

        return "\n".join(
            f"- {name}: {self._descriptions[name]}" for name in self._tools
        )


def mock_search(query: str) -> str:
    print(f"🤔 正在搜索: {query}")
    return "\n".join(
        [
            f"1. AI Weekly: 最新关于“{query}”的趋势总结，涵盖模型能力、成本和应用落地。",
            f"2. Tech Insights: 围绕“{query}”的行业观察，重点分析企业采用与工具链变化。",
            f"3. Research Brief: 与“{query}”相关的研究动态，包含方法更新和潜在风险讨论。",
        ]
    )


def serper_search(query: str) -> str:
    """Search the web with Serper and return a concise text summary."""
    env_path = Path(__file__).resolve().with_name(".env")
    load_dotenv(env_path)

    api_key = os.getenv("SERPER_API_KEY")
    timeout_raw = os.getenv("SERPER_TIMEOUT", "30")

    if not api_key:
        return "缺少 SERPER_API_KEY，无法执行真实搜索。"

    try:
        timeout = float(timeout_raw)
    except ValueError:
        print(f"Warning: invalid SERPER_TIMEOUT={timeout_raw!r}, fallback to 30.")
        timeout = 30.0

    print(f"🤔 正在通过 Serper 搜索: {query}")

    try:
        response = requests.post(
            SERPER_API_URL,
            headers={
                "X-API-KEY": api_key,
                "Content-Type": "application/json",
            },
            json={"q": query, "num": 3},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        return f"Serper 搜索失败: {exc}"
    except ValueError:
        return "Serper 返回了无法解析的 JSON 响应。"

    results: List[str] = []

    answer_box = data.get("answerBox")
    if isinstance(answer_box, dict):
        answer = answer_box.get("answer") or answer_box.get("snippet")
        if answer:
            results.append(f"1. AnswerBox: {answer}")

    organic_results = data.get("organic", [])
    start_index = len(results) + 1
    for offset, item in enumerate(organic_results[:3], start=start_index):
        title = item.get("title") or "Untitled"
        snippet = item.get("snippet") or item.get("link") or "No summary available."
        results.append(f"{offset}. {title}: {snippet}")

    if not results:
        return f"未检索到关于“{query}”的有效搜索结果。"

    return "\n".join(results[:3])
