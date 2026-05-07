from __future__ import annotations

import re
from datetime import datetime
from typing import List, Optional, Tuple

from llm_client import HelloAgentsLLM
from tools import ToolExecutor


REACT_PROMPT_TEMPLATE = """
你是一个有能力调用外部工具的智能助手。

你可以使用以下工具：
{tools}

今天的日期是：{current_date}

请严格遵守以下输出规则：
- 只能输出 `Thought:` 和 `Action:` 这两个字段
- `Action:` 只能出现一次
- 不要输出 `<think>`、解释性前言、额外总结或多余代码块
- 如果用户的问题包含“最近”“近一周”“今天”等时间范围，必须严格围绕该时间范围行动，不要擅自改成其他年份或更宽泛的时间范围

请严格按照下面的格式输出，不要添加额外字段：
Thought: （思考过程）
Action: （行动）

Action 的合法格式只有两种：
1. ToolName[tool_input]
2. Finish[最终答案]

当信息已经足够回答用户问题时，你必须使用 Finish。

用户问题：
{question}

历史记录：
{history}
""".strip()


class ReActAgent:
    def __init__(
        self,
        llm_client: HelloAgentsLLM,
        tool_executor: ToolExecutor,
        max_steps: int = 5,
    ) -> None:
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history: List[str] = []

    def run(self, question: str) -> Optional[str]:
        self.history = []
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")

            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=self.tool_executor.getAvailableTools(),
                current_date=datetime.now().strftime("%Y-%m-%d"),
                question=question,
                history="\n".join(self.history) if self.history else "无",
            )

            response = self.llm_client.think(
                messages=[{"role": "user", "content": prompt}]
            )
            if not response:
                print("Error: LLM returned an empty response, stopping.")
                break

            cleaned_response = self._sanitize_output(response)
            thought, action = self._parse_output(cleaned_response)
            if thought:
                print(f"🤔 Thought: {thought}")

            if not action:
                observation = (
                    "输出格式错误：必须且只能输出一个 Action，格式为 "
                    "ToolName[tool_input] 或 Finish[最终答案]。请严格按格式重试。"
                )
                print("Warning: no Action found in the LLM output, asking LLM to retry.")
                print(f"👀 观察: {observation}")
                self.history.append("Action: INVALID_OUTPUT")
                self.history.append(f"Observation: {observation}")
                continue

            if action.lower().startswith("finish["):
                match = re.match(r"(?i)Finish\[(.*)\]", action, re.DOTALL)
                if not match:
                    observation = "Finish 动作格式错误，请使用 Finish[最终答案]。"
                    print("Warning: Finish action format is invalid, asking LLM to retry.")
                    print(f"👀 观察: {observation}")
                    self.history.append(f"Action: {action}")
                    self.history.append(f"Observation: {observation}")
                    continue

                final_answer = match.group(1).strip()
                return final_answer

            tool_name, tool_input = self._parse_action(action)
            if not tool_name:
                observation = (
                    "Action 格式错误。请使用 ToolName[tool_input] 或 Finish[最终答案]。"
                )
            else:
                tool = self.tool_executor.getTool(tool_name)
                if tool is None:
                    observation = f"工具 '{tool_name}' 不存在。"
                else:
                    try:
                        observation = tool(tool_input or "")
                    except Exception as exc:
                        observation = f"工具执行失败: {exc}"

            print(f"🎬 行动: {action}")
            print(f"👀 观察: {observation}")

            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        print("已达到最大步数，流程终止")
        return None

    def _sanitize_output(self, text: str) -> str:
        """Remove extra model chatter and keep the structured ReAct payload."""
        without_think = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()

        thought_index = without_think.lower().find("thought:")
        if thought_index >= 0:
            return without_think[thought_index:].strip()

        return without_think

    def _parse_output(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse Thought + Action using a line-oriented state machine.

        Why not regex-only?
        - Models often emit multiple Action lines, markdown fences, or extra chatter.
        - Regex tends to become brittle when boundaries are ambiguous.

        This parser keeps the same external contract as before:
        - Returns (thought_text, action_payload)
        - action_payload looks like ToolName[...] or Finish[...]
        """
        normalized_text = self._normalize_multiline_fields(text)
        lines = normalized_text.splitlines()

        thought_lines: List[str] = []
        action_segments: List[str] = []

        mode: Optional[str] = None
        fence_depth = 0
        mode_before_fence: Optional[str] = None

        for raw_line in lines:
            line = raw_line.rstrip("\n")

            stripped = line.strip()
            if stripped.startswith("```"):
                if fence_depth == 0:
                    mode_before_fence = mode
                    mode = None

                fence_depth ^= 1

                if fence_depth == 0:
                    mode = mode_before_fence
                    mode_before_fence = None

                continue

            if fence_depth:
                continue

            thought_header = re.match(r"(?i)^thought:\s*(.*)$", stripped)
            if thought_header:
                mode = "thought"
                thought_lines.append(thought_header.group(1).lstrip())
                continue

            action_header = re.match(r"(?i)^action:\s*(.*)$", stripped)
            if action_header:
                mode = "action"
                action_segments.append(action_header.group(1).lstrip())
                continue

            if mode == "thought":
                thought_lines.append(line)
            elif mode == "action":
                action_segments.append(line)

        thought = "\n".join(thought_lines).strip() if thought_lines else None

        action_candidates = self._extract_actions_from_segments(action_segments)
        if not action_candidates:
            action_candidates = self._extract_actions_fallback(normalized_text)

        finish_candidates = [
            candidate for candidate in action_candidates if candidate.lower().startswith("finish[")
        ]

        if finish_candidates:
            action = finish_candidates[-1]
        elif action_candidates:
            action = action_candidates[0]
        elif "thought:" not in normalized_text.lower() and normalized_text.strip():
            action = f"Finish[{normalized_text.strip()}]"
        else:
            action = None

        return thought, action

    def _normalize_multiline_fields(self, text: str) -> str:
        """Fix common formatting drift where Thought/Action labels appear mid-line."""
        normalized = text
        normalized = re.sub(r"(?<!\n)Thought:\s*", "\nThought: ", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"(?<!\n)Action:\s*", "\nAction: ", normalized, flags=re.IGNORECASE)
        return normalized

    def _extract_actions_from_segments(self, segments: List[str]) -> List[str]:
        actions: List[str] = []
        if not segments:
            return actions

        combined = "\n".join(segment for segment in segments if segment.strip()).strip()
        if not combined:
            return actions

        for action_line in combined.splitlines():
            stripped = action_line.strip()
            if not stripped:
                continue

            actions.extend(self._extract_bracketed_actions_from_text(stripped))

        if not actions:
            actions.extend(self._extract_bracketed_actions_from_text(combined))

        return actions

    def _extract_actions_fallback(self, text: str) -> List[str]:
        actions = self._extract_bracketed_actions_from_text(text)
        if actions:
            return actions

        loose_match = re.search(r"Finish\s*\[", text, flags=re.IGNORECASE)
        if loose_match:
            sliced = text[loose_match.start() :]
            parsed = self._extract_bracketed_action(sliced.strip())
            if parsed:
                return [parsed]

        return []

    def _extract_bracketed_actions_from_text(self, text: str) -> List[str]:
        actions: List[str] = []
        index = 0

        while index < len(text):
            header_match = re.search(r"\b(\w+)\s*\[", text[index:])
            if not header_match:
                break

            absolute_start = index + header_match.start()
            sliced = text[absolute_start:].lstrip()
            parsed = self._extract_bracketed_action(sliced)
            if not parsed:
                index = absolute_start + 1
                continue

            actions.append(parsed)
            index = absolute_start + len(parsed)

        return actions

    def _extract_bracketed_action(self, text: str) -> Optional[str]:
        header_match = re.match(r"(\w+)\s*\[", text)
        if not header_match:
            return None

        action_name = header_match.group(1)
        start_index = header_match.end() - 1
        bracket_depth = 0

        for index in range(start_index, len(text)):
            current_char = text[index]
            if current_char == "[":
                bracket_depth += 1
            elif current_char == "]":
                bracket_depth -= 1
                if bracket_depth == 0:
                    return f"{action_name}{text[start_index:index + 1]}"

        return None

    def _parse_action(self, action_text: str) -> Tuple[Optional[str], Optional[str]]:
        parsed = self._extract_bracketed_action(action_text.strip())
        if not parsed:
            return None, None

        header_match = re.match(r"(\w+)\s*\[(.*)\]\s*$", parsed, re.DOTALL)
        if not header_match:
            return None, None

        tool_name = header_match.group(1).strip()
        tool_input = header_match.group(2).strip()
        return tool_name, tool_input
