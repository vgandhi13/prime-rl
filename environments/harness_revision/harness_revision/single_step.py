"""Matched-budget single-step test: how good is ONE revision of the seed harness, without search?

The proposer sees the seed harness plus execution feedback once and writes proposals; every
proposal is scored on the full held-out test set, without selection.

  1. seed harness -> test set (seed EM) and S feedback sets WITH traces. These seed rollouts are
     cached per dataset (<out>/../_seed) so every proposer sees identical feedback. Both <out> and _seed
     record the settings they were made with (FINGERPRINT.json: seed code, data files, sampling, budgets,
     solver, retrieval, and for <out> the proposer and n); a run with other settings stops instead of reusing
     them. Retrieval is identified by RETRIEVAL_ID (scripts/run_eval.sh sets it from the index files), else by
     RETRIEVER_URL or the local index path, which do not notice a changed index at the same place. Models are
     identified by their path or name: a retrained model at the same path needs a new results root.
  2. S revision prompts x n samples -> S*n proposals (raw generations are saved).
  3. every runnable proposal -> dev screening questions (for best-of-n selection; skip with
     --skip-screen) and the full test set. A failed edit (no runnable code) counts as EM 0.
  4. summary.json: seed EM, mean EM of individual proposals, failed / zero-score rates, fraction
     above the seed, best-of-n selected on dev, oracle best-of-n and oracle pass@k.

Feedback sets and screening questions use random.Random(1001), i.e. exactly round 1 of evolve.py,
so results are paired with the multi-round runs. The matched-budget comparison with ten rounds of
best-of-8 (80 proposals per chain) uses `--n 20 --skip-screen`: 4 x 20 = 80 proposals, reported as
the best test EM among them (`oracle_pass_at_k["80"]`, an oracle upper bound on selection).

  python single_step.py --dataset hotpot --out results/single_step/hotpot/<tag> [--n 20 --skip-screen]
Env: PROPOSER_URL, PROPOSER_MODEL, SOLVER_BASE_URL, SOLVER_MODEL, RETRIEVER_URL
"""

import argparse
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from math import comb

from common import BASE, DATA, DATASETS, load_jsonl, make_proposer, propose, run_harness
from multihop.retriever import INDEX_DIR
from revision import build_revision_prompt, extract_code


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_cache(d, fp):
    """Reuse cached results in d only if they were made with the same settings (fingerprint fp).

    A new directory gets FINGERPRINT.json; a directory with results but another or no fingerprint is refused."""
    path = os.path.join(d, "FINGERPRINT.json")
    if os.path.exists(path):
        old = json.load(open(path))
        if old != fp:
            diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
            raise SystemExit(f"{d} holds results made with other settings ({', '.join(diff)}): use another --out or remove it")
        return
    if any(f.endswith((".jsonl", ".txt", ".py")) for f in os.listdir(d)):
        raise SystemExit(f"{d} holds results without FINGERPRINT.json, so they cannot be checked: use another --out or remove it")
    with open(path, "w") as f:
        json.dump(fp, f, indent=1, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", required=True, help="output dir for this (dataset, proposer)")
    ap.add_argument("--seed-file", default=os.path.join(BASE, "seed_harness.py"))
    ap.add_argument("--num-feedback-sets", type=int, default=4)
    ap.add_argument("--feedback-size", type=int, default=6)
    ap.add_argument("--n", type=int, default=8, help="proposals per feedback set")
    ap.add_argument("--screen-size", type=int, default=64, help="dev screening questions for best-of-n")
    ap.add_argument("--skip-screen", action="store_true",
                    help="score proposals on the test set only (no dev screening, so no dev-selected best-of-n)")
    ap.add_argument("--rng-seed", type=int, default=1001, help="1001 = round 1 of evolve.py")
    ap.add_argument("--max-searches", type=int, default=12, help="per-question retrieval budget")
    args = ap.parse_args()

    dev = load_jsonl(os.path.join(DATA, DATASETS[args.dataset][0]))
    test = load_jsonl(os.path.join(DATA, DATASETS[args.dataset][1]))
    out = os.path.abspath(args.out)
    seed_dir = os.path.join(os.path.dirname(out), "_seed")
    os.makedirs(out, exist_ok=True)
    os.makedirs(seed_dir, exist_ok=True)
    S, n = args.num_feedback_sets, args.n
    # cache identity: the seed results in _seed are shared by every proposer of this dataset, the rest is per --out
    seed_fp = {
        "dataset": args.dataset, "seed_sha256": _sha256(args.seed_file), "rng_seed": args.rng_seed,
        "dev_sha256": _sha256(os.path.join(DATA, DATASETS[args.dataset][0])),
        "test_sha256": _sha256(os.path.join(DATA, DATASETS[args.dataset][1])),
        "num_feedback_sets": S, "feedback_size": args.feedback_size, "screen_size": args.screen_size,
        "max_searches": args.max_searches, "solver": os.environ.get("SOLVER_MODEL_DIR", os.environ.get("SOLVER_MODEL", "")),
        "retrieval": os.environ.get("RETRIEVAL_ID") or (f"url:{os.environ['RETRIEVER_URL']}" if os.environ.get("RETRIEVER_URL")
                                                        else f"local:{os.path.abspath(INDEX_DIR)}"),
    }
    check_cache(seed_dir, seed_fp)
    check_cache(out, dict(seed_fp, n=n, skip_screen=args.skip_screen,
                          proposer=os.environ.get("PROPOSER_MODEL_DIR", os.environ.get("PROPOSER_MODEL", ""))))

    def cached_run(harness, tasks, out_path, **kw):
        """run_harness, reusing a complete result file from an earlier (interrupted) run."""
        if os.path.exists(out_path):
            recs = load_jsonl(out_path)
            if [r["id"] for r in recs] == [t["id"] for t in tasks]:
                return sum(r["score"] for r in recs) / len(recs), recs, None
        return run_harness(harness, tasks, out_path, max_searches=args.max_searches, **kw)

    rng = random.Random(args.rng_seed)
    pool = rng.sample(dev, args.feedback_size * S)
    fb_sets = [pool[i * args.feedback_size:(i + 1) * args.feedback_size] for i in range(S)]
    fb_ids = {ex["id"] for ex in pool}
    screen = rng.sample([ex for ex in dev if ex["id"] not in fb_ids], args.screen_size)

    # 1. seed harness: test EM + feedback rollouts (shared by every proposer on this dataset)
    seed_path = os.path.join(seed_dir, "seed_harness.py")
    seed_code = open(args.seed_file).read()
    with open(seed_path, "w") as f:
        f.write(seed_code)
    seed_em, _, err = cached_run(seed_path, test, os.path.join(seed_dir, "test.jsonl"), threads=64, timeout=1800)
    assert not err, f"seed harness failed on the test set: {err}"
    seed_dev, _, _ = cached_run(seed_path, screen, os.path.join(seed_dir, "screen.jsonl"), threads=32)
    print(f"[seed] test EM {seed_em:.4f}  dev-screen EM {seed_dev:.4f}", flush=True)

    def fb_rollout(i):
        _, recs, err = cached_run(seed_path, fb_sets[i], os.path.join(seed_dir, f"fb{i}.jsonl"), threads=10, trace=True)
        assert not err, f"seed feedback rollout {i} failed: {err}"
        return recs

    with ThreadPoolExecutor(S) as ex:
        fb_recs = list(ex.map(fb_rollout, range(S)))

    # 2. proposals (one revision each; raw generations kept for qualitative analysis)
    proposer = make_proposer()

    def gen(k):
        gpath = os.path.join(out, f"gen{k}.txt")
        if os.path.exists(gpath):
            return extract_code(open(gpath).read())
        prompt = build_revision_prompt(seed_code, fb_sets[k // n], fb_recs[k // n], max_searches=args.max_searches)
        try:
            text = propose(proposer, prompt)
        except Exception as e:
            print(f"[gen {k}] error: {e!r}"[:200], flush=True)
            return None
        with open(gpath, "w") as f:
            f.write(text)
        return extract_code(text)

    with ThreadPoolExecutor(8) as ex:
        cands = list(ex.map(gen, range(S * n)))
    print(f"[propose] {sum(1 for c in cands if c)}/{len(cands)} proposals parsed+compiled", flush=True)

    # 3. score every runnable proposal on dev-screen and on the full test set
    first = {}  # code hash -> first index with that code (duplicates share its scores)
    for k, code in enumerate(cands):
        if code:
            with open(os.path.join(out, f"cand{k}.py"), "w") as f:
                f.write(code)
            first.setdefault(hashlib.md5(code.encode()).hexdigest(), k)

    def score(k):
        path = os.path.join(out, f"cand{k}.py")
        dev_em, e1 = None, None
        if not args.skip_screen:
            dev_em, _, e1 = cached_run(path, screen, os.path.join(out, f"cand{k}.screen.jsonl"), threads=32)
        test_em, recs, e2 = cached_run(path, test, os.path.join(out, f"cand{k}.test.jsonl"), threads=32, timeout=1800)
        errs = sum(bool(r.get("error")) for r in recs) / len(recs) if recs else 1.0
        return k, dict(dev_em=dev_em, test_em=test_em, test_error_rate=round(errs, 4), exec_error=e1 or e2)

    with ThreadPoolExecutor(8) as ex:
        scores = dict(ex.map(score, sorted(first.values())))

    rows = []
    for k, code in enumerate(cands):
        row = {"idx": k, "group": k // n}
        if not code:
            row.update(status="failed_edit", dev_em=None if args.skip_screen else 0.0, test_em=0.0)
        else:
            src = first[hashlib.md5(code.encode()).hexdigest()]
            row.update(status="ok", dup_of=src if src != k else None, unchanged=code.strip() == seed_code.strip(), **scores[src])
        rows.append(row)
    with open(os.path.join(out, "proposals.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # 4. summary
    N = len(rows)
    t = [r["test_em"] for r in rows]
    groups = [rows[i * n:(i + 1) * n] for i in range(S)]
    nonzero = [x for x in t if x > 0]

    def pass_at(k):  # exact E[max test EM of k proposals drawn without replacement from the N]: oracle best-of-k
        v = sorted(t)
        return sum(v[i] * comb(i, k - 1) for i in range(k - 1, N)) / comb(N, k)

    summary = {
        "dataset": args.dataset, "proposer": os.environ.get("PROPOSER_MODEL_DIR", os.environ.get("PROPOSER_MODEL", "")),
        "n_proposals": N, "n_test": len(test), "seed_test_em": round(seed_em, 4),
        "mean_test_em": round(sum(t) / N, 4),                       # single-step score: no selection, failed edit = 0
        "mean_test_em_nonzero": round(sum(nonzero) / max(1, len(nonzero)), 4),
        "frac_failed_edit": round(sum(r["status"] == "failed_edit" for r in rows) / N, 4),
        "frac_zero_score": round(sum(r["status"] == "ok" and r["test_em"] == 0 for r in rows) / N, 4),
        "frac_above_seed": round(sum(x > seed_em for x in t) / N, 4),
        "bon_selected_test_em": None if args.skip_screen else
        round(sum(max(g, key=lambda r: r["dev_em"])["test_em"] for g in groups) / S, 4),
        "bon_oracle_test_em": round(sum(max(r["test_em"] for r in g) for g in groups) / S, 4),
        "oracle_pass_at_k": {str(k): round(pass_at(k), 4) for k in (1, 2, 4, 8, 16, 32, 64, 80, 160, 320) if k <= N},
        "per_group_mean_test_em": [round(sum(r["test_em"] for r in g) / n, 4) for g in groups],
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
