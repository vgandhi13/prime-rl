"""Revision prompt for harness code + code extraction.

The proposer sees the current harness, its execution traces on a few feedback questions and
per-question feedback (correct or not, the gold answer, which gold supporting documents retrieval
found or missed), and answers with a short diagnosis followed by one complete Python code block.
"""

import ast
import re

# NOTE: the empty lines between the diagnosis request and "IMPORTANT" are kept so that the prompt
# is byte-identical to the one the released proposers were trained and evaluated with.
PROMPT_TEMPLATE = """I provided an assistant with the following Python harness code to answer multi-hop questions over Wikipedia. The runner provides a FIXED module `harness_runtime` (do not redefine, reimplement, or monkey-patch it) exposing:

    harness_runtime.model_call(prompt: str) -> str                 # one language-model call (traced and budget-capped by the runner: <=<max_llm_calls> per question)
    harness_runtime.bm25_search(query: str, k: int) -> list[str]   # BM25 over Wikipedia abstracts, passages formatted "Title | text" (<=<max_searches> per question)

The harness imports these at the top (`from harness_runtime import model_call, bm25_search`) and must define run(question) -> short answer string. The TOOLS section of the harness (llm, search, and any others) is part of the harness itself: you may modify these tools, add new tools built on the runtime functions (e.g. a passage reranker, a query expander, a multi-query retriever, an answer verifier, a snippet extractor), or restructure run() entirely.

```python
<harness_code>
```

The following are examples of questions given to the harness, its execution trace (llm/search calls), its final answer, and feedback on how it could do better:
```
<examples>
```

Your task is to write an improved harness code.

First, in 2-3 sentences, diagnose the main failure mode you see in the traces (e.g. retrieval missing the right documents, key facts getting lost before the answer step, answers not being concise/exact-match-friendly). Then write the improved code.



IMPORTANT: the new code MUST be meaningfully different from the current harness — returning the same code with cosmetic changes (renamed comments, whitespace, .strip()) is a failure. PREFER SIMPLE CODE: keep the whole harness under about 120 lines; straight-line logic beats generic machinery; avoid deep abstractions, long f-strings and complex regexes; every function you call must be defined in the code (or imported from harness_runtime); double-check that variables holding LISTS of passages are joined with "\n".join(...) before being placed inside a prompt string. Constraints: keep `from harness_runtime import model_call, bm25_search` and the signature `run(question)`; stay within the runner-enforced budgets (<max_llm_calls> llm calls, <max_searches> searches per question); always return a short answer string (a few words, or yes/no); the code must be self-contained (standard library only) and robust (no infinite loops).

Provide the complete new harness code within a single ```python block."""

MAX_CODE_LINES = 200


def _render_example(i, ex, rec):
    lines = [f"# Example {i}", "## question", ex["question"], "## execution trace"]
    for t in rec.get("trace", []):
        if t["type"] == "search":
            lines.append(f"- search(query={t['query']!r}) -> top titles: {t['top_titles']}")
        else:
            lines.append(f"- llm(prompt=\"{t['prompt']}...\") -> \"{t['response']}...\"")
    lines.append("## final answer")
    lines.append(rec.get("answer", "") or "(empty)")
    if rec.get("error"):
        lines.append(f"## error\n{rec['error']}")
    lines.append("## feedback")
    lines.append(build_feedback(ex, rec))
    return "\n".join(lines)


def _gold_str(ans):
    # alias lists: show at most 6 (MuSiQue never exceeds 6; 2Wiki Wikidata aliases can reach 20)
    return " / ".join(ans[:6]) if isinstance(ans, list) else str(ans)


def build_feedback(ex, rec):
    gold_titles = {t.strip() for t in ex["supporting_facts"]["title"]}
    t2s = dict(zip(ex["context"]["title"], ex["context"]["sentences"]))
    retrieved = set()
    for t in rec.get("trace", []):
        if t["type"] == "search":
            retrieved.update(t["top_titles"])
    found = gold_titles & retrieved
    missing = gold_titles - retrieved
    parts = []
    if rec["score"]:
        parts.append(f"The answer '{rec.get('answer','')}' is CORRECT.")
    else:
        parts.append(
            f"The answer '{rec.get('answer','')}' is INCORRECT. The correct answer is: '{_gold_str(ex['answer'])}'."
        )
    parts.append(f"Gold supporting documents found by retrieval: {sorted(found)}.")
    if missing:
        parts.append("Gold documents the retrieval NEVER surfaced (with their content):")
        for title in sorted(missing):
            parts.append(f"  {title} | {''.join(t2s[title])}")
    else:
        parts.append("All gold supporting documents were retrieved; the failure (if any) is in summarization or answer extraction.")
    return "\n".join(parts)


def build_revision_prompt(harness_code, examples, records, max_llm_calls=12, max_searches=12):
    """examples: feedback questions; records: the harness's executor records on them (with traces)."""
    by_id = {r["id"]: r for r in records}
    side = "\n\n".join(
        _render_example(i + 1, ex, by_id[ex["id"]]) for i, ex in enumerate(examples)
    )
    return (PROMPT_TEMPLATE.replace("<max_llm_calls>", str(max_llm_calls))
            .replace("<max_searches>", str(max_searches))
            .replace("<harness_code>", harness_code).replace("<examples>", side))


def extract_code(lm_out):
    """Extract the ```python block; None unless it parses, defines run() and has <= 200 lines."""
    m = re.findall(r"```(?:python)?\n(.*?)```", lm_out, flags=re.DOTALL)
    code = max(m, key=len).strip() if m else lm_out.strip()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in ast.walk(tree)):
        return None
    if len(code.splitlines()) > MAX_CODE_LINES:
        return None
    # ensure the runtime import is present (models sometimes omit it; harmless if unused)
    if "from harness_runtime import" not in code:
        code = "from harness_runtime import model_call, bm25_search\n\n" + code
    return code
