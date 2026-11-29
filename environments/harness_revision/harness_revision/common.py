"""Shared helpers for evolve.py and single_step.py: datasets, harness runs (executor subprocess), proposer."""

import json
import os
import subprocess
import sys

from multihop import LM

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
DATASETS = {  # name -> (development pool for feedback + screening, held-out test set)
    "hotpot": ("hotpot_dev500.jsonl", "hotpot_test300.jsonl"),
    "musique": ("musique_dev500.jsonl", "musique_test300.jsonl"),
    "2wiki": ("2wiki_dev500.jsonl", "2wiki_test300.jsonl"),
}


def load_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def run_harness(harness_path, tasks, out_path, threads=16, trace=False, timeout=600, max_searches=12):
    """Run executor.py in a subprocess (call budgets + wall timeout; not an OS sandbox) -> (em, records, error).

    A crash or timeout of the whole run scores 0.0."""
    tasks_path = out_path + ".tasks.jsonl"
    with open(tasks_path, "w") as f:
        for ex in tasks:
            f.write(json.dumps(ex) + "\n")
    cmd = [sys.executable, os.path.join(BASE, "executor.py"), "--harness", harness_path,
           "--tasks", tasks_path, "--out", out_path, "--threads", str(threads),
           "--max-searches", str(max_searches)]
    if trace:
        cmd.append("--trace")
    try:
        subprocess.run(cmd, timeout=timeout, capture_output=True, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
        return 0.0, [], repr(e)[:200]
    results = load_jsonl(out_path)
    return sum(r["score"] for r in results) / len(results), results, None


def make_proposer():
    """Proposer client: temperature 1.0, top_p 1.0, thinking enabled."""
    return LM(
        model=os.environ.get("PROPOSER_MODEL", "proposer"),
        base_url=os.environ.get("PROPOSER_URL", "http://localhost:8004/v1"),
        temperature=1.0, top_p=1.0, top_k=None, max_tokens=10240, enable_thinking=True,
    )


def propose(proposer, prompt):
    """One proposer sample; the response budget (<= 10,240 tokens) leaves room for the prompt
    inside the proposer's 32k context."""
    budget = max(2048, min(10240, 30000 - len(prompt) // 3))
    return proposer([{"role": "user", "content": prompt}], max_tokens=budget)
