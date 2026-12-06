"""Solver client for harness episodes: raw ChatML over an OpenAI-compatible `/v1/completions` endpoint.

The harness owns the conversation. An assistant message is replayed exactly as the harness passes
it, so a reply kept whole (reasoning block included) stays in context the way GlyphBench's RL
recipes keep it (`thinking_retention = "all"`), and a reply the harness stripped costs only what
is left of it. The stock chat template would drop the reasoning of every earlier turn.

Sampling follows `glyphbench.eval_defaults`: temperature 1, top-p 1, no top-k, no penalties.
"""

import threading
from dataclasses import dataclass

from openai import APIConnectionError, APIStatusError, BadRequestError, OpenAI

THINK_OPEN = "<think>\n"
THINK_SKIPPED = "<think>\n\n</think>\n\n"
ROLES = ("system", "user", "assistant")


class ContextLimitExceeded(Exception):
    """The conversation plus the requested reply does not fit the model's context."""


class SolverUnavailable(BaseException):
    """The solver endpoint failed after retries: an infrastructure fault, not an outcome of the
    harness. A BaseException so that a harness's `except Exception` cannot swallow it."""


@dataclass
class Reply:
    text: str
    """The assistant turn as the model wrote it, reasoning block first."""
    finish: str
    prompt_tokens: int
    completion_tokens: int


def as_messages(messages) -> list[dict]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    out = []
    for i, message in enumerate(messages):
        role, content = message["role"], message["content"]
        if role not in ROLES:
            raise ValueError(f"message {i} has role {role!r}; use one of {ROLES}")
        if role == "system" and i:
            raise ValueError("a system message must be the first message")
        if not isinstance(content, str):
            raise ValueError(f"message {i} content must be a string, got {type(content).__name__}")
        out.append({"role": role, "content": content})
    if not out or out[-1]["role"] != "user":
        raise ValueError("the conversation must end with a user message")
    return out


def render_chatml(messages: list[dict], thinking: bool) -> tuple[str, str]:
    """-> (prompt, prefill). The prompt ends with the assistant header and `prefill`, the opening
    of the reasoning block, which the model's reply continues."""
    parts = []
    for message in messages:
        content = message["content"]
        if message["role"] != "assistant":
            content = content.strip()
        parts.append(f"<|im_start|>{message['role']}\n{content}<|im_end|>\n")
    prefill = THINK_OPEN if thinking else THINK_SKIPPED
    return "".join(parts) + "<|im_start|>assistant\n" + prefill, prefill


class Solver:
    def __init__(self, base_url: str, model: str, timeout: float = 600.0):
        # A comma-separated list of replicas; each thread (one episode) keeps one replica, so its
        # growing conversation stays in that replica's prefix cache.
        self.base_urls = [u.strip() for u in base_url.split(",") if u.strip()]
        self.model = model
        self.timeout = timeout
        self.local = threading.local()
        self.lock = threading.Lock()
        self.assigned = 0

    def client(self) -> OpenAI:
        if not hasattr(self.local, "client"):
            with self.lock:
                url = self.base_urls[self.assigned % len(self.base_urls)]
                self.assigned += 1
            self.local.client = OpenAI(base_url=url, api_key="EMPTY", timeout=self.timeout, max_retries=4)
        return self.local.client

    def complete(self, messages, max_tokens: int, thinking: bool = True) -> Reply:
        prompt, prefill = render_chatml(as_messages(messages), thinking)
        try:
            response = self.client().completions.create(
                model=self.model, prompt=prompt, max_tokens=max_tokens, temperature=1.0, top_p=1.0,
                extra_body={"top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0},
            )  # fmt: skip
        except BadRequestError as e:
            if "context length" in str(e) or "maximum" in str(e):
                raise ContextLimitExceeded(str(e)[:200]) from None
            raise SolverUnavailable(f"solver rejected the request: {str(e)[:300]}") from None
        except (APIConnectionError, APIStatusError) as e:
            raise SolverUnavailable(repr(e)[:300]) from None
        choice = response.choices[0]
        return Reply(
            text=prefill + choice.text.removesuffix("<|im_end|>"),
            finish=choice.finish_reason or "",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )
