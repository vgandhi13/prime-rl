"""Fixed runtime interface for harnesses (provided by the runner).

When a harness runs under executor.py, this module is replaced in sys.modules
by the runner's real implementation: budget-capped, trace-logged primitives.
This on-disk stub only documents the interface and fails loudly if a harness
is executed outside the runner.

    model_call(prompt: str) -> str
        One language-model call. Budget: at most 12 per question.

    bm25_search(query: str, k: int = 7) -> list[str]
        BM25 retrieval over the benchmark corpus; passages formatted
        "Title | text", at most 20 per call. Budget: at most 12 per question.
"""


def model_call(prompt):
    raise RuntimeError("harness_runtime.model_call is only available when running under executor.py")


def bm25_search(query, k=7):
    raise RuntimeError("harness_runtime.bm25_search is only available when running under executor.py")
