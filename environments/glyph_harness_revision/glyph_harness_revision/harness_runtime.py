"""Fixed runtime interface for harnesses (provided by the runner).

When a harness runs under executor.py, this module is replaced in sys.modules by the runner's real
implementation: budget-capped, trace-logged primitives. This on-disk stub only documents the
interface and fails loudly if a harness is executed outside the runner.

    model_call(messages, max_tokens=None, thinking=True) -> str
        One language-model call. `messages` is a chat list of
        {"role": "system" | "user" | "assistant", "content": str} that ends with a user message
        (a plain string counts as one user message). Returns the assistant turn as the model wrote
        it: with thinking on, a `<think>...</think>` reasoning block followed by the answer; a reply
        cut at the token cap has no `</think>`. An assistant message passed back whole is replayed
        with its reasoning block; strip the block to save context. Replies are capped at
        game.max_output_tokens tokens, and an episode at 2 calls per turn of game.max_turns.

    last_usage() -> (prompt_tokens, completion_tokens)
        Token counts of the latest model_call of this episode; (0, 0) before the first.

    ContextLimitExceeded
        Raised by model_call when the conversation does not fit game.context_limit tokens.

    CallBudgetExceeded
        Raised by model_call once the episode's call budget is spent.
"""


class ContextLimitExceeded(Exception):
    pass


class CallBudgetExceeded(Exception):
    pass


def model_call(messages, max_tokens=None, thinking=True):
    raise RuntimeError("harness_runtime.model_call is only available when running under executor.py")


def last_usage():
    raise RuntimeError("harness_runtime.last_usage is only available when running under executor.py")
