"""
LLM interface for SWORD.
Supports OpenAI, with extensibility for other providers.
"""
import os
import time
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import random

# Try to import openai
try:
    import openai
    HAS_OPENAI = True
    from openai import RateLimitError
except ImportError:
    HAS_OPENAI = False


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-5.4-mini-2026-03-17"
    temperature: float = 1.0
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_retries: int = 8
    retry_delay: float = 3.0


class LLMClient:
    """General LLM client for SWORD agents."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self._setup_client()
        self.call_count = 0
        self.token_usage = {"prompt": 0, "completion": 0}

    def _setup_client(self):
        if self.config.provider == "openai":
            if not HAS_OPENAI:
                raise ImportError("OpenAI package not installed. Run: pip install openai")
            api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided")
            self.client = openai.OpenAI(api_key=api_key, base_url=self.config.base_url)
        else:
            raise ValueError(f"Provider {self.config.provider} not yet supported")




    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Send chat messages and return response content."""
        import threading
        import re as _re

        # Global concurrency limiter
        if not hasattr(LLMClient, "_api_semaphore"):
            LLMClient._api_semaphore = threading.Semaphore(8)

        max_retries = kwargs.get("max_retries", 8)

        last_exception = None

        for attempt in range(max_retries):

            try:
                with LLMClient._api_semaphore:

                    params = {
                        "model": self.config.model,
                        "messages": messages,
                        "temperature": kwargs.get(
                            "temperature",
                            self.config.temperature
                        ),
                        "max_completion_tokens": kwargs.get("max_completion_tokens",2000),
                    }

                    response = self.client.chat.completions.create(**params)

                self.call_count += 1

                if response.usage:
                    self.token_usage["prompt"] += response.usage.prompt_tokens
                    self.token_usage["completion"] += response.usage.completion_tokens

                # Safe extraction
                content = response.choices[0].message.content

                if content is None:
                    return ""

                if isinstance(content, str):
                    return content

                # Handle structured content blocks
                if isinstance(content, list):
                    texts = []

                    for block in content:
                        if isinstance(block, dict):
                            txt = block.get("text")
                            if txt:
                                texts.append(txt)

                    return "\n".join(texts)

                return str(content)

            except Exception as e:

                last_exception = e
                err_str = str(e)

                is_rate_limit = (
                    "429" in err_str
                    or "rate_limit" in err_str.lower()
                )

                if is_rate_limit:

                    wait = 5.0

                    m = _re.search(
                        r"try again in ([0-9.]+)([ms]+)",
                        err_str
                    )

                    if m:
                        val, unit = float(m.group(1)), m.group(2)

                        wait = val / 1000.0 if unit == "ms" else val
                        wait = min(wait + 0.5, 60.0)

                    print(
                        f"\r[Rate limit] waiting {wait:.1f}s before retry {attempt+1}...",
                        end="",
                        flush=True
                    )

                    time.sleep(wait)

                elif attempt < max_retries - 1:

                    time.sleep(
                        self.config.retry_delay * (2 ** attempt)
                    )

                else:
                    raise

        # NEVER silently return None
        raise RuntimeError(
            f"LLM chat failed after {max_retries} retries: {last_exception}"
        )

    def complete(self, prompt: str, system: Optional[str] = None, **kwargs) -> str:
        """Simple completion interface."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "calls": self.call_count,
            "token_usage": self.token_usage,
        }
