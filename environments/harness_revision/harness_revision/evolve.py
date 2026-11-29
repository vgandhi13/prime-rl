"""Evaluation protocol: ten rounds of harness revision with a frozen proposer.

Four chains start from the seed harness. Every round:
  1. draw 4 disjoint feedback sets (6 questions each, one per chain) and 64 screening questions,
     disjoint from all feedback questions and shared by the chains, from the development pool;
     the draw is seeded by the round (random.Random(1000 + round)), so every proposer sees the
     same questions in the same round;
  2. run each chain's harness on its feedback set with traces and build its revision prompt;
  3. sample 8 revisions per chain and score each on the screening questions (a revision whose code
     does not parse, does not define run(), exceeds 200 lines or whose run fails scores 0);
  4. every chain adopts its best-scoring revision unconditionally (no acceptance gate against the
     parent; ties go to the first revision) and keeps its harness when that revision has no runnable
     code: when none of the eight has, or when the first is invalid and every runnable one scores 0;
  5. score the four harnesses on the full test set.

curve.jsonl gets one line per round: mean test EM over the chains (`test_em`), per-chain test EM,
per-chain screening EM of the adopted revision, and `best_run_em`, the running maximum over rounds
of the best chain's test EM.

  python evolve.py --dataset hotpot --out results/evolve/hotpot/<tag>
Env: PROPOSER_URL, PROPOSER_MODEL, SOLVER_BASE_URL, SOLVER_MODEL, RETRIEVER_URL
"""

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from common import BASE, DATA, DATASETS, load_jsonl, make_proposer, propose, run_harness
from revision import build_revision_prompt, extract_code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), help="selects --dev-file / --test-file")
    ap.add_argument("--dev-file", help="pool for feedback and screening questions")
    ap.add_argument("--test-file", help="held-out test set (never used for selection)")
    ap.add_argument("--out", required=True, help="state dir: harnesses, per-round outputs, curve.jsonl")
    ap.add_argument("--seed-file", default=os.path.join(BASE, "seed_harness.py"))
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--start-round", type=int, default=1,
                    help="resume: harness_round<start-1>_chain*.py must exist in --out")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--feedback-size", type=int, default=6)
    ap.add_argument("--n", type=int, default=8, help="revisions sampled per chain and round")
    ap.add_argument("--screen-size", type=int, default=64)
    ap.add_argument("--max-searches", type=int, default=12, help="per-question retrieval budget")
    args = ap.parse_args()
    if args.dataset:
        dev_name, test_name = DATASETS[args.dataset]
        args.dev_file = args.dev_file or os.path.join(DATA, dev_name)
        args.test_file = args.test_file or os.path.join(DATA, test_name)
    assert args.dev_file and args.test_file, "pass --dataset or --dev-file/--test-file"

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    dev, test = load_jsonl(args.dev_file), load_jsonl(args.test_file)
    proposer = make_proposer()
    S, n = args.chains, args.n
    curve_path = os.path.join(out, "curve.jsonl")
    run = lambda *a, **kw: run_harness(*a, max_searches=args.max_searches, **kw)  # noqa: E731

    cur_paths = [os.path.join(out, f"harness_round{args.start_round - 1}_chain{i}.py") for i in range(S)]
    if args.start_round == 1:
        seed = open(args.seed_file).read()
        for p in cur_paths:
            with open(p, "w") as g:
                g.write(seed)
        em, _, _ = run(cur_paths[0], test, os.path.join(out, "test_round0.jsonl"), threads=64, timeout=1800)
        best_run = em
        with open(curve_path, "w") as f:
            f.write(json.dumps({"round": 0, "test_em": em, "best_run_em": em, "note": "seed harness"}) + "\n")
        print(f"[round 0] seed harness test EM = {em:.4f}", flush=True)
    else:
        for p in cur_paths:
            assert os.path.exists(p), p
        best_run = max(r["best_run_em"] for r in load_jsonl(curve_path) if r["round"] < args.start_round)

    for rnd in range(args.start_round, args.rounds + 1):
        t0 = time.time()
        rdir = os.path.join(out, f"round{rnd}")
        os.makedirs(rdir, exist_ok=True)
        cur_codes = [open(p).read() for p in cur_paths]
        rng = random.Random(1000 + rnd)
        pool = rng.sample(dev, args.feedback_size * S)
        fb_sets = [pool[i * args.feedback_size:(i + 1) * args.feedback_size] for i in range(S)]
        fb_ids = {ex["id"] for ex in pool}
        screen = rng.sample([ex for ex in dev if ex["id"] not in fb_ids], args.screen_size)

        def fb_rollout(i):
            _, recs, err = run(cur_paths[i], fb_sets[i], os.path.join(rdir, f"fb{i}.jsonl"),
                               threads=10, trace=True)
            if err:
                print(f"[round {rnd}] WARNING feedback rollout {i} failed: {err}", flush=True)
                recs = [{"id": ex["id"], "answer": "", "score": False, "error": err, "trace": []}
                        for ex in fb_sets[i]]
            return build_revision_prompt(cur_codes[i], fb_sets[i], recs, max_searches=args.max_searches)

        with ThreadPoolExecutor(S) as ex:
            prompts = list(ex.map(fb_rollout, range(S)))

        def gen(k):
            try:
                return extract_code(propose(proposer, prompts[k // n]))
            except Exception as e:
                print(f"[round {rnd}] gen error: {e!r}"[:200], flush=True)
                return None

        with ThreadPoolExecutor(8) as ex:
            cands = list(ex.map(gen, range(S * n)))
        valid = sum(1 for c in cands if c)
        print(f"[round {rnd}] {valid}/{len(cands)} candidates parsed+compiled", flush=True)

        dedup = {}  # identical code -> identical screening score (shared screening set)

        def score(k):
            code = cands[k]
            if not code:
                return {"idx": k, "score": 0.0, "note": "invalid code"}
            cpath = os.path.join(rdir, f"cand{k}.py")
            with open(cpath, "w") as f:
                f.write(code)
            h = hashlib.md5(code.encode()).hexdigest()
            if h in dedup:
                return {"idx": k, "score": dedup[h], "note": "dup"}
            em, _, err = run(cpath, screen, os.path.join(rdir, f"cand{k}.jsonl"), threads=32)
            dedup[h] = em
            return {"idx": k, "score": em, "note": err or ""}

        with ThreadPoolExecutor(8) as ex:
            scored = list(ex.map(score, range(len(cands))))
        with open(os.path.join(rdir, "scores.jsonl"), "w") as f:
            for srec in scored:
                f.write(json.dumps(srec) + "\n")

        screen_ems = []
        for i in range(S):
            best = max(scored[i * n:(i + 1) * n], key=lambda s: s["score"])
            nxt = os.path.join(out, f"harness_round{rnd}_chain{i}.py")
            with open(nxt, "w") as f:
                f.write(cands[best["idx"]] or cur_codes[i])
            cur_paths[i] = nxt
            screen_ems.append(best["score"])

        def test_eval(i):
            em, _, err = run(cur_paths[i], test, os.path.join(rdir, f"test_chain{i}.jsonl"),
                             threads=32, timeout=1800)
            if err:
                print(f"[round {rnd}] WARNING test run of chain {i} failed: {err}", flush=True)
            return em

        with ThreadPoolExecutor(S) as ex:
            t_ems = list(ex.map(test_eval, range(S)))
        best_run = max(best_run, max(t_ems))
        point = {"round": rnd, "test_em": sum(t_ems) / S,
                 "test_chains": [round(x, 4) for x in t_ems],
                 "best_run_em": round(best_run, 4),
                 "screen_em_chains": [round(x, 4) for x in screen_ems],
                 "valid_candidates": valid, "elapsed_s": round(time.time() - t0)}
        with open(curve_path, "a") as f:
            f.write(json.dumps(point) + "\n")
        print(f"[round {rnd}] test mean={point['test_em']:.4f} chains={point['test_chains']} "
              f"({point['elapsed_s']}s)", flush=True)

    open(os.path.join(out, "DONE"), "w").close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
