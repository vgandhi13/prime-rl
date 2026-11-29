"""Harness executor (run as a subprocess; the caller enforces a wall-clock timeout; not an OS sandbox).

Loads a harness file that defines run(question), runs it on a task file and writes one JSON line
per task: {id, answer, score, error[, trace]}. The harness reaches the solver and the retriever only
through `harness_runtime.model_call` / `harness_runtime.bm25_search`, which are traced and capped
per question; exceeding a cap raises inside run() and the question counts as incorrect.

  python executor.py --harness h.py --tasks tasks.jsonl --out results.jsonl \
      [--threads 16] [--trace] [--max-llm-calls 12] [--max-searches 12]

Env: SOLVER_BASE_URL, SOLVER_MODEL, RETRIEVER_URL.
"""

import argparse
import json
import os
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from multihop import LM, Retriever, answer_exact_match  # noqa: E402

MAX_PASSAGES_PER_SEARCH = 20


class CallBudgetExceeded(Exception):
    pass


# Per-task context (trace + call budgets) lives in a thread-local so the harness
# module can hold fixed, runner-owned primitives while budgets stay per-question.
_ctx = threading.local()


def _require_ctx():
    rec = getattr(_ctx, "rec", None)
    if rec is None:
        raise RuntimeError("tool primitives called outside a task context")
    return rec


def _model_call(prompt):
    """Runner-owned raw LLM primitive: traced + budget-capped, NOT modifiable by the harness."""
    rec = _require_ctx()
    rec["llm"] += 1
    if rec["llm"] > rec["max_llm"]:
        raise CallBudgetExceeded(f"more than {rec['max_llm']} llm calls")
    out = rec["lm"]([{"role": "user", "content": str(prompt)}])
    rec["trace"].append({"type": "llm", "prompt": str(prompt)[:250], "response": out[:250]})
    return out


def _bm25_search(query, k=7):
    """Runner-owned raw retrieval primitive: traced + budget-capped, NOT modifiable."""
    rec = _require_ctx()
    rec["search"] += 1
    if rec["search"] > rec["max_search"]:
        raise CallBudgetExceeded(f"more than {rec['max_search']} searches")
    k = max(1, min(int(k), MAX_PASSAGES_PER_SEARCH))
    passages = Retriever.get().search(str(query), k=k)
    rec["trace"].append({
        "type": "search", "query": str(query)[:200],
        "top_titles": [p.split(" | ")[0] for p in passages[:5]],
    })
    return passages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--max-llm-calls", type=int, default=12)
    ap.add_argument("--max-searches", type=int, default=12)
    ap.add_argument("--llm-timeout", type=float, default=120.0)
    args = ap.parse_args()

    # Register the REAL harness_runtime module (budget-capped primitives) so the
    # harness's `from harness_runtime import model_call, bm25_search` resolves to
    # runner-owned implementations. The on-disk harness_runtime.py is only a stub.
    rt = types.ModuleType("harness_runtime")
    rt.model_call = _model_call
    rt.bm25_search = _bm25_search
    sys.modules["harness_runtime"] = rt

    ns = {}
    exec(compile(open(args.harness).read(), args.harness, "exec"), ns)
    run = ns["run"]

    tasks = [json.loads(line) for line in open(args.tasks)]
    lm = LM(max_tokens=2048, timeout=args.llm_timeout)

    def run_one(ex):
        trace_log = []
        _ctx.rec = {"trace": trace_log, "llm": 0, "search": 0,
                    "max_llm": args.max_llm_calls, "max_search": args.max_searches, "lm": lm}
        rec = {"id": ex["id"]}
        try:
            rec["answer"] = str(run(ex["question"])).strip()
            rec["error"] = None
        except Exception as e:
            rec["answer"] = ""
            rec["error"] = repr(e)[:300]
        finally:
            _ctx.rec = None
        rec["score"] = bool(answer_exact_match(ex, rec["answer"]))
        if args.trace:
            rec["trace"] = trace_log
        return rec

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        results = list(pool.map(run_one, tasks))

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    em = sum(r["score"] for r in results) / len(results)
    print(f"EM={em:.4f} n={len(results)} errors={sum(1 for r in results if r['error'])}")


if __name__ == "__main__":
    main()
