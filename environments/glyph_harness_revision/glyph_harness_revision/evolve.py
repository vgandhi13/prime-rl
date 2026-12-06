"""Evaluation protocol: rounds of harness revision with a frozen proposer, on games it was not trained on.

Every game starts from the seed harness and is adapted on its own. Every round:
  1. draw feedback seeds and disjoint screening seeds from the development seeds; the draw is seeded
     by the round (random.Random(1000 + round)), so every proposer sees the same episodes;
  2. play the game's harness on the feedback seeds with traces and build its revision prompt;
  3. sample n revisions and score each on the screening seeds (a revision that does not pass
     `revision.code_from_sampled` or whose run fails has no score);
  4. the game adopts its best-scoring revision unconditionally (no acceptance gate against the
     parent; ties go to the first revision) and keeps its harness when no revision has a score;
  5. on rounds 0, test_every, 2 * test_every, ... and the last one, score the harness on the test seeds.

<out>/<game>/curve.jsonl gets one line per round; <out>/summary.json the mean test return over
games at every tested round. A finished game is skipped on a rerun; an unfinished one resumes
after its last complete round.

  python -m glyph_harness_revision.evolve --tasks heldout24_tasks.txt --out results/evolve/<tag>
Env: PROPOSER_URL, PROPOSER_MODEL, GLYPH_SOLVER_BASE_URL
"""

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from glyph_harness_revision.chains import ChainStore, GlyphRevisionTaskConfig, game_rules
from glyph_harness_revision.revision import build_revision_prompt, code_from_sampled


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


class Proposer:
    """Proposer client: temperature 1.0, top_p 1.0, thinking enabled, as in training."""

    def __init__(self, max_tokens: int):
        self.client = OpenAI(base_url=os.environ["PROPOSER_URL"], api_key="EMPTY", timeout=3600, max_retries=2)
        self.model = os.environ["PROPOSER_MODEL"]
        self.max_tokens = max_tokens

    def __call__(self, prompt: str) -> str:
        message = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=1.0, top_p=1.0,
            max_tokens=self.max_tokens, extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        ).choices[0].message  # fmt: skip
        # The reply as sampled, as training sees it: a server with a reasoning parser has split it.
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        content = message.content or ""
        if not reasoning:
            return content
        return f"{reasoning}</think>{content}" if content else reasoning


def evolve_game(task_id: str, args, store: ChainStore, proposer: Proposer) -> list[dict]:
    settings = store.settings
    out = Path(args.out) / re.sub(r"[^a-zA-Z0-9_.-]+", "_", task_id).strip("_")
    out.mkdir(parents=True, exist_ok=True)
    curve_path = out / "curve.jsonl"
    if (out / "DONE").exists():
        return read_jsonl(curve_path)
    test_seeds = list(range(args.test_seed_start, args.test_seed_start + args.test_size))
    dev_seeds = range(settings.seed_start, settings.seed_start + settings.num_seeds)
    rules = game_rules(task_id)

    def test(code: str) -> float | None:
        score, _, err = store.play(code, task_id, test_seeds, False)
        if err:
            print(f"[{task_id}] WARNING test run failed: {err}", flush=True)
        return score

    curve = read_jsonl(curve_path)
    if curve:
        code = (out / f"harness_round{curve[-1]['round']}.py").read_text()
    else:
        code = store.seed_code
        (out / "harness_round0.py").write_text(code)
        curve.append({"round": 0, "test_return": test(code), "note": "seed harness"})
        curve_path.write_text(json.dumps(curve[0]) + "\n")
        print(f"[{task_id}] round 0: seed harness test return = {curve[0]['test_return']}", flush=True)

    for rnd in range(curve[-1]["round"] + 1, args.rounds + 1):
        t0 = time.time()
        rdir = out / f"round{rnd}"
        rdir.mkdir(exist_ok=True)
        seeds = random.Random(1000 + rnd).sample(dev_seeds, args.feedback_size + args.screen_size)
        feedback, screen = seeds[: args.feedback_size], seeds[args.feedback_size :]
        _, recs, err = store.play(code, task_id, feedback, True)
        if err:
            print(f"[{task_id}] round {rnd}: WARNING feedback run failed: {err}", flush=True)
            recs = [store.failed_record(task_id, seed, err) for seed in feedback]
        prompt = build_revision_prompt(
            code, task_id, rules, recs,
            max_output_tokens=settings.max_output_tokens, context_limit=settings.context_limit,
            max_calls=settings.calls_per_turn * settings.max_turns,
            count_tokens=store.count_tokens, max_prompt_tokens=settings.max_prompt_tokens,
        )  # fmt: skip
        (rdir / "prompt.txt").write_text(prompt)

        def candidate(k: int) -> dict:
            try:
                raw = proposer(prompt)
            except Exception as e:
                print(f"[{task_id}] round {rnd}: proposer error {e!r}"[:300], flush=True)
                raw = ""
            (rdir / f"cand{k}.txt").write_text(raw)
            cand = code_from_sampled(raw)
            if cand is None:
                return {"idx": k, "score": None, "note": "invalid code"}
            (rdir / f"cand{k}.py").write_text(cand)
            score, _, err = store.play(cand, task_id, screen, False)
            return {"idx": k, "score": score, "note": err or ""}

        with ThreadPoolExecutor(args.n) as pool:
            scored = list(pool.map(candidate, range(args.n)))
        (rdir / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scored))
        runnable = [s for s in scored if s["score"] is not None]
        point = {"round": rnd, "valid_candidates": len(runnable), "screen_return": None}
        if runnable:
            best = max(runnable, key=lambda s: s["score"])
            code = (rdir / f"cand{best['idx']}.py").read_text()
            point["screen_return"] = best["score"]
        (out / f"harness_round{rnd}.py").write_text(code)
        if rnd % args.test_every == 0 or rnd == args.rounds:
            point["test_return"] = test(code)
        point["elapsed_s"] = round(time.time() - t0)
        curve.append(point)
        with open(curve_path, "a") as f:
            f.write(json.dumps(point) + "\n")
        print(f"[{task_id}] round {rnd}: {point}", flush=True)

    (out / "DONE").touch()
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="file with one GlyphBench task id per line")
    ap.add_argument("--out", required=True, help="state dir: per-game harnesses, per-round outputs, curve.jsonl")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--n", type=int, default=8, help="revisions sampled per round")
    ap.add_argument("--feedback-size", type=int, default=2)
    ap.add_argument("--screen-size", type=int, default=8)
    ap.add_argument("--test-size", type=int, default=16)
    ap.add_argument("--test-seed-start", type=int, default=1_000_000, help="GlyphBench's evaluation seed pool")
    ap.add_argument("--test-every", type=int, default=5)
    ap.add_argument("--parallel", type=int, default=4, help="games adapted at the same time")
    ap.add_argument("--proposer-max-tokens", type=int, default=8192)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    store = ChainStore(GlyphRevisionTaskConfig(task_file=args.tasks, state_dir=out / "_state"))
    proposer = Proposer(args.proposer_max_tokens)
    with ThreadPoolExecutor(args.parallel) as pool:
        curves = list(pool.map(lambda task: evolve_game(task, args, store, proposer), store.tasks))

    summary = {"games": len(store.tasks), "rounds": {}}
    for rnd in sorted({p["round"] for curve in curves for p in curve if p.get("test_return") is not None}):
        scores = [p["test_return"] for curve in curves for p in curve if p["round"] == rnd and p.get("test_return") is not None]
        summary["rounds"][rnd] = {"mean_test_return": sum(scores) / len(scores), "games": len(scores)}
    summary["per_game"] = {
        task: {str(p["round"]): p["test_return"] for p in curve if p.get("test_return") is not None}
        for task, curve in zip(store.tasks, curves, strict=True)
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["rounds"], indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
