"""Revision prompt for a GlyphBench harness + code extraction.

The proposer sees the current harness, the rules of the game it is being adapted to, selected
turns of a few episodes the harness played (observation, the solver's reply, the action taken, the
reward) and per-episode feedback, and answers with a short diagnosis followed by one complete
Python code block. The structure follows the multi-hop QA prompt of Harness Learning.
"""

import ast
import re
from collections.abc import Callable

PROMPT_TEMPLATE = """I provided an assistant with the following Python harness code to play the text game `<task_id>` from GlyphBench. Each turn the game shows a text observation (a Unicode [Grid] with a [Legend], and sometimes a [HUD] and a [Message]); the harness decides what to ask a language model and which action to take. The runner provides a FIXED module `harness_runtime` (do not redefine, reimplement, or monkey-patch it) exposing:

    harness_runtime.model_call(messages, max_tokens=None, thinking=True) -> str   # one language-model call. `messages` is a chat list of {"role": "system"|"user"|"assistant", "content": str} ending with a user message. Returns the reply: the model's <think>...</think> reasoning block, then its answer. Replies are capped at <max_output_tokens> tokens; a reply cut at the cap has no </think> and usually no answer. An assistant message passed back whole is replayed with its reasoning block (strip the block to save context). At most <max_calls> calls per episode.
    harness_runtime.last_usage() -> (prompt_tokens, completion_tokens)   # token counts of the latest model_call
    harness_runtime.ContextLimitExceeded   # raised by model_call when the conversation does not fit the model's <context_limit>-token context

The runner calls run(game) once per episode (several episodes run concurrently, so keep per-episode state inside run). The `game` object exposes:

    game.rules, game.actions_text, game.action_names, game.noop_action   # the rule text, the [Actions] menu, the valid action names, the no-op action name
    game.max_turns, game.max_output_tokens, game.context_limit
    game.turn, game.observation, game.done, game.total_reward   # the current state
    game.is_valid(name) -> bool
    game.step(name) -> (observation, reward, done)   # takes the action; an unknown name is replaced by the no-op action

An episode ends when the game ends or after game.max_turns turns, and its score is the sum of its rewards (between -1 and 1). If run() returns or raises before that, the remaining turns are played with the no-op action. The PROMPTS and TOOLS sections of the harness are part of the harness itself: you may rewrite the prompts, change what is kept in the conversation, add game-specific strategy advice, add tools built on the runtime functions (e.g. an observation parser, a memory of past turns, a retry on an invalid reply, a loop detector), or restructure run() entirely.

```python
<harness_code>
```

The rules of the game, as the harness receives them in game.rules<rules_note>:
```
<rules>
```

The following are episodes of this game played with the harness: selected turns of the execution trace (observation, the model's reply, the action taken and its reward), the final state, and feedback on how the episode went:
```
<examples>
```

Your task is to write an improved harness code that reaches a higher score on this game.

First, in 2-3 sentences, diagnose the main failure mode you see in the traces (e.g. replies cut off before the action tag, invalid or missing actions, the model misreading the grid, repeating an action that has no effect, forgetting what happened earlier, the conversation outgrowing the context, missing strategy for this game). Then write the improved code.

IMPORTANT: the new code MUST be meaningfully different from the current harness — returning the same code with cosmetic changes (renamed comments, whitespace, .strip()) is a failure. PREFER SIMPLE CODE: keep the whole harness under about 200 lines; straight-line logic beats generic machinery; avoid deep abstractions and complex regexes; every function you call must be defined in the code (or imported from harness_runtime). Constraints: keep `from harness_runtime import model_call` and the signature `run(game)`; use the game only through the attributes and methods listed above; stay within the runner-enforced budgets; keep taking actions until game.done; the code must be self-contained (imports only from: <allowed_imports>) and robust (no infinite loops, no file or network access).

Provide the complete new harness code within a single ```python block."""

MAX_CODE_LINES = 300
ALLOWED_IMPORTS = (
    "harness_runtime", "re", "math", "random", "collections", "itertools", "functools", "heapq", "json", "string",
    "textwrap", "dataclasses", "typing", "statistics", "enum", "bisect", "operator", "difflib", "copy", "time",
)  # fmt: skip
BANNED_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "globals", "locals", "vars", "breakpoint", "input", "exit", "quit",
})  # fmt: skip
PLAIN_DUNDERS = frozenset({"__init__", "__name__", "__main__", "__doc__", "__len__", "__repr__", "__str__"})

# Trace detail tried in order until the prompt fits the token budget:
# (turns shown per episode, characters per observation, characters per reply, characters of rules)
DETAIL_LEVELS = (
    (8, 1500, 600, 6000), (6, 1200, 450, 4500), (5, 1000, 350, 3000), (4, 800, 250, 2000), (3, 600, 200, 1200),
    (2, 400, 120, 600),
)  # fmt: skip


def _clip(text: str, limit: int, keep: str = "head") -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + " [...]" if keep == "head" else "[...] " + text[-limit:]


def _strip_legend(obs: str) -> str:
    return re.sub(r"\[Legend\]\n.*?(?=\n\n\[|\Z)\n*", "", obs, flags=re.DOTALL)


def select_turns(trace: list[dict], n: int) -> list[int]:
    """Indices of the turns to show: the first, the last the harness played, the ones with a
    reward or an invalid action, then an even spread."""
    played = [i for i, t in enumerate(trace) if not t["auto"]]
    if not played:
        return []
    picks = [played[0], played[-1]]
    picks += [i for i in played if trace[i]["reward"] != 0][:2]
    picks += [i for i in played if not trace[i]["valid"]][:1]
    picks += [played[(len(played) - 1) * k // max(n - 1, 1)] for k in range(n)]
    return sorted(list(dict.fromkeys(picks))[:n])


def build_feedback(rec: dict, max_output_tokens: int, context_limit: int) -> str:
    agent, auto = rec["agent_turns"], rec["auto_turns"]
    parts = [f"Score: {rec['return']:+.3f} (the sum of rewards; between -1 and 1, higher is better)."]
    if rec["terminated"]:
        parts.append(f"The game ended at turn {rec['turns']}.")
    else:
        parts.append(f"The episode reached the {rec['max_turns']}-turn limit without the game ending.")
    if rec["error"]:
        parts.append(f"run() raised {rec['error']} after {agent} turns; the remaining {auto} turns were no-ops.")
    elif auto:
        parts.append(f"run() returned after {agent} turns, before the game was over; the remaining {auto} turns were no-ops.")
    counts = sorted(rec["action_counts"].items(), key=lambda kv: -kv[1])
    parts.append("Actions taken by the harness: " + (", ".join(f"{a} x{c}" for a, c in counts[:8]) or "none") + ".")
    if rec["invalid_actions"]:
        parts.append(f"{rec['invalid_actions']} actions passed to game.step were not valid names and became the no-op.")
    calls = rec["model_calls"]
    if calls:
        parts.append(
            f"{calls} model calls, {rec['completion_tokens'] // calls} reply tokens on average; "
            f"{rec['cut_replies']} replies were cut off at the {max_output_tokens}-token cap."
        )
    else:
        parts.append("The harness made no model calls.")
    if rec["context_hits"]:
        parts.append(f"The conversation hit the {context_limit}-token context limit {rec['context_hits']} time(s).")
    elif calls:
        parts.append(f"Largest prompt: {rec['max_prompt_tokens']} of {context_limit} context tokens.")
    return "\n".join(parts)


def render_episode(i: int, rec: dict, n_turns: int, obs_chars: int, reply_chars: int, limits: tuple[int, int]) -> str:
    trace = rec.get("trace", [])
    shown = select_turns(trace, n_turns)
    lines = [f"# Episode {i}", f"## execution trace ({len(shown)} of {rec['turns']} turns shown)"]
    for k, idx in enumerate(shown):
        t = trace[idx]
        obs = t["obs"] if k == 0 else _strip_legend(t["obs"])
        lines.append(f"- turn {t['turn']} observation:\n{_clip(obs, obs_chars)}")
        for call in t["calls"][:2]:
            if "error" in call:
                lines.append(f"  model_call raised {call['error']}")
            else:
                cut = ", cut off at the token cap" if call["cut"] else ""
                lines.append(f"  model reply ({call['tokens']} tokens{cut}): \"{_clip(call['reply'], reply_chars, 'tail')}\"")
        if not t["calls"]:
            lines.append("  (no model call this turn)")
        note = "" if t["valid"] else f" (requested {t['requested']!r}, not a valid action)"
        lines.append(f"  action: {t['action']}{note} -> reward {t['reward']:+.3f}")
    lines.append("## final observation")
    lines.append(_clip(_strip_legend(rec.get("final_obs", "")), obs_chars) or "(none)")
    lines.append("## feedback")
    lines.append(build_feedback(rec, *limits))
    return "\n".join(lines)


def build_revision_prompt(
    harness_code: str,
    task_id: str,
    rules: str,
    records: list[dict],
    *,
    max_output_tokens: int,
    context_limit: int,
    max_calls: int,
    count_tokens: Callable[[str], int] | None = None,
    max_prompt_tokens: int | None = None,
) -> str:
    """records: the harness's executor records (with traces) on the feedback episodes.
    With `count_tokens` and `max_prompt_tokens`, the trace detail is reduced until the prompt fits."""
    head = (
        PROMPT_TEMPLATE.replace("<task_id>", task_id).replace("<max_output_tokens>", str(max_output_tokens))
        .replace("<context_limit>", str(context_limit)).replace("<max_calls>", str(max_calls))
        .replace("<allowed_imports>", ", ".join(ALLOWED_IMPORTS))
    )  # fmt: skip
    prompt = ""
    for n_turns, obs_chars, reply_chars, rules_chars in DETAIL_LEVELS:
        side = "\n\n".join(
            render_episode(i + 1, rec, n_turns, obs_chars, reply_chars, (max_output_tokens, context_limit))
            for i, rec in enumerate(records)
        )
        prompt = (
            head.replace("<rules_note>", " (truncated)" if len(rules) > rules_chars else "")
            .replace("<rules>", _clip(rules, rules_chars)).replace("<examples>", side)
            .replace("<harness_code>", harness_code)
        )  # fmt: skip
        if count_tokens is None or max_prompt_tokens is None or count_tokens(prompt) <= max_prompt_tokens:
            break
    return prompt


def check_code(tree: ast.AST) -> str | None:
    """Why the code may not run under the executor, or None. The harness shares a process with the
    simulator, so it may only import a few standard modules and may not reach for interpreter internals."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = ["." if node.level else (node.module or "")]
        else:
            modules = []
        for module in modules:
            if module.split(".")[0] not in ALLOWED_IMPORTS:
                return f"import of {module!r}"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of {node.id}()"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in PLAIN_DUNDERS:
            return f"access to .{node.attr}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"__\w+__", node.value):
            if node.value not in PLAIN_DUNDERS:
                return f"the name {node.value!r}"
    return None


def code_from_sampled(sampled: str) -> str | None:
    """The harness in a reply as sampled, which starts inside the proposer's reasoning block.
    The reasoning ends at the FIRST `</think>`: harness code mentions that tag itself (to strip
    the solver's reasoning), so later ones belong to the answer. When nothing valid follows it
    (a reply cut inside its reasoning, whose draft may contain the tag), the whole reply is searched."""
    return extract_code(sampled.split("</think>", 1)[-1]) or extract_code(sampled)


def validate_code(code: str) -> str | None:
    """The harness code as it will run, or None unless it parses, defines run(), has <= 300 lines
    and passes `check_code`."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in ast.walk(tree)):
        return None
    if len(code.splitlines()) > MAX_CODE_LINES:
        return None
    if check_code(tree) is not None:
        return None
    # ensure the runtime import is present (models sometimes omit it; harmless if unused)
    if "from harness_runtime import" not in code:
        code = "from harness_runtime import model_call, ContextLimitExceeded\n\n" + code
    return code


def extract_code(answer: str) -> str | None:
    """Extract the harness from a reply without its reasoning (see `code_from_sampled`): the longest
    ```python block that is a valid harness (`validate_code`), else None."""
    blocks = re.findall(r"```python\n(.*?)```", answer, flags=re.DOTALL) or re.findall(r"```\n(.*?)```", answer, flags=re.DOTALL)
    for block in sorted(blocks, key=len, reverse=True) if blocks else [answer]:
        code = validate_code(block.strip())
        if code is not None:
            return code
    return None
