"""OpenAI-compatible chat LM client (works with vLLM `vllm serve`).

Defaults are the solver settings (Qwen3-8B, non-thinking): temperature 0.6, top_p 0.95, top_k 20.
"""

import os
import threading

from openai import OpenAI


class LM:
    def __init__(
        self,
        model: str = os.environ.get("SOLVER_MODEL", "Qwen/Qwen3-8B"),
        base_url: str = os.environ.get("SOLVER_BASE_URL", "http://localhost:8010/v1"),
        api_key: str = os.environ.get("SOLVER_API_KEY", "EMPTY"),
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        max_tokens: int = 4096,
        enable_thinking: bool = False,
        timeout: float = 600.0,
    ):
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self._local = threading.local()
        # base_url may be a comma-separated list of replica endpoints;
        # threads are assigned round-robin for load balancing.
        self._base_urls = [u.strip() for u in base_url.split(",") if u.strip()]
        self._rr_counter = 0
        self._rr_lock = threading.Lock()
        self._api_key = api_key
        self._timeout = timeout

    def _client(self) -> OpenAI:
        # one client per thread (safe for ThreadPoolExecutor eval)
        if not hasattr(self._local, "client"):
            with self._rr_lock:
                url = self._base_urls[self._rr_counter % len(self._base_urls)]
                self._rr_counter += 1
            self._local.client = OpenAI(
                base_url=url, api_key=self._api_key, timeout=self._timeout
            )
        return self._local.client

    def __call__(self, messages: list[dict], **overrides) -> str:
        extra_body = {}
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k
        # vLLM honors this for Qwen3 chat templates; ignored by other servers.
        extra_body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        resp = self._client().chat.completions.create(
            model=overrides.get("model", self.model),
            messages=messages,
            temperature=overrides.get("temperature", self.temperature),
            top_p=overrides.get("top_p", self.top_p),
            max_tokens=overrides.get("max_tokens", self.max_tokens),
            extra_body=extra_body,
        )
        text = resp.choices[0].message.content or ""
        # strip any leaked <think> block
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        return text.strip()
