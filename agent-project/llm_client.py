from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)


class HelloAgentsLLM:
    """A small OpenAI-compatible client wrapper for ReAct agents."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        env_path = Path(__file__).resolve().with_name(".env")
        load_dotenv(env_path)

        self.api_key = self._clean_env_text(api_key) or self._clean_env_text(
            os.getenv("LLM_API_KEY")
        )
        self.model_id = self._clean_env_text(model_id) or self._clean_env_text(
            os.getenv("LLM_MODEL_ID")
        )
        self.base_url = self._clean_env_text(base_url) or self._clean_env_text(
            os.getenv("LLM_BASE_URL")
        )
        self.verbose_stream = (
            self._clean_env_text(os.getenv("LLM_VERBOSE_STREAM", "")) or ""
        ).lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.max_retries = self._safe_int(os.getenv("LLM_MAX_RETRIES"), default=2)
        self.retry_delay = self._safe_float(
            os.getenv("LLM_RETRY_DELAY"),
            default=2.0,
        )

        timeout_value = timeout
        if timeout_value is None:
            timeout_raw = os.getenv("LLM_TIMEOUT", "60")
            try:
                timeout_value = float(self._clean_env_text(timeout_raw) or "60")
            except ValueError:
                print(f"Warning: invalid LLM_TIMEOUT={timeout_raw!r}, fallback to 60.")
                timeout_value = 60.0

        client_kwargs: Dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": timeout_value,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self.client = OpenAI(**client_kwargs)

    @staticmethod
    def _clean_env_text(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None

        cleaned = value.strip()
        return cleaned or None

    @staticmethod
    def _safe_int(value: Optional[str], default: int) -> int:
        try:
            cleaned = HelloAgentsLLM._clean_env_text(value)
            return int(cleaned) if cleaned is not None else default
        except ValueError:
            return default

    @staticmethod
    def _safe_float(value: Optional[str], default: float) -> float:
        try:
            cleaned = HelloAgentsLLM._clean_env_text(value)
            return float(cleaned) if cleaned is not None else default
        except ValueError:
            return default

    def _retry_wait_seconds(self, attempt: int) -> float:
        return self.retry_delay * (2 ** max(attempt - 1, 0))

    @staticmethod
    def _looks_like_provider_message(text: str) -> bool:
        lowered = text.lower()
        suspicious_tokens = [
            "free resources",
            "increase the free quota",
            "after recharging",
            "topup",
            "accounts that have not been recharged",
        ]
        return any(token in lowered for token in suspicious_tokens)

    def think(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0,
    ) -> Optional[str]:
        """Call the chat completion API with streaming enabled by default."""
        if not self.api_key:
            print("Error: missing LLM_API_KEY.")
            return None

        if not self.model_id:
            print("Error: missing LLM_MODEL_ID.")
            return None

        for attempt in range(1, self.max_retries + 2):
            try:
                print("🧠 正在向 LLM 请求响应...")
                stream = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    temperature=temperature,
                    stream=True,
                )

                chunks: List[str] = []
                for chunk in stream:
                    delta = ""
                    if chunk.choices:
                        delta = chunk.choices[0].delta.content or ""
                    if delta:
                        if self.verbose_stream:
                            print(delta, end="", flush=True)
                        chunks.append(delta)

                if self.verbose_stream:
                    print()
                else:
                    print("✅ 已收到模型响应。")

                response_text = "".join(chunks).strip()
                if self._looks_like_provider_message(response_text):
                    print("Error: provider returned a quota or billing message instead of a normal model response.")
                    return None

                return response_text
            except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
                if attempt > self.max_retries:
                    print(f"Error: failed to call LLM API: {exc}")
                    return None

                wait_seconds = self._retry_wait_seconds(attempt)
                print(
                    f"Warning: transient LLM error, {wait_seconds:.1f}s 后重试 "
                    f"({attempt}/{self.max_retries})."
                )
                time.sleep(wait_seconds)
            except APIStatusError as exc:
                retryable_statuses = {408, 409, 429, 500, 502, 503, 504}
                if exc.status_code in retryable_statuses and attempt <= self.max_retries:
                    wait_seconds = self._retry_wait_seconds(attempt)
                    print(
                        f"Warning: LLM API status {exc.status_code}, "
                        f"{wait_seconds:.1f}s 后重试 ({attempt}/{self.max_retries})."
                    )
                    time.sleep(wait_seconds)
                    continue

                print(f"Error: failed to call LLM API: {exc}")
                return None
            except Exception as exc:
                if (
                    attempt <= self.max_retries
                    and any(token in str(exc).lower() for token in ["429", "connection"])
                ):
                    wait_seconds = self._retry_wait_seconds(attempt)
                    print(
                        f"Warning: transient LLM error, {wait_seconds:.1f}s 后重试 "
                        f"({attempt}/{self.max_retries})."
                    )
                    time.sleep(wait_seconds)
                    continue

                print(f"Error: failed to call LLM API: {exc}")
                return None

        return None
