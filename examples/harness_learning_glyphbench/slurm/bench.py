"""Play the seed harness on a few training games against the running solver and print what it cost:
returns, turns, reply tokens, cut-off replies, context use and wall-clock. Run by slurm/train_node.sh
(BENCH=1) once the servers are up; needs $GLYPH_SOLVER_BASE_URL.

  python slurm/bench.py [--games 8] [--seeds 2] [--out episodes.jsonl]
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from glyph_harness_revision.chains import ChainStore, GlyphRevisionTaskConfig, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=8)
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--out")
args = ap.parse_args()

store = ChainStore(GlyphRevisionTaskConfig())
settings = store.settings
print(f"[bench] solver {settings.solver_base_url} | {settings.max_turns} turns, {settings.max_output_tokens} reply tokens")
t0 = time.time()
seeds = list(range(settings.seed_start, settings.seed_start + args.seeds))
with ThreadPoolExecutor(max_workers=args.games) as pool:
    runs = list(pool.map(lambda task: (task, *store.play(store.seed_code, task, seeds, False)), store.tasks[: args.games]))
wall = time.time() - t0
records = []
for task, score, recs, err in runs:
    stats = summarize(recs)
    records += recs
    print(
        f"[bench] {task:45s} return {score if score is None else round(score, 3)} "
        + (f"turns {stats['turns']:.0f} reply_tokens {stats['reply_tokens']:.0f} cut {stats['cut_reply_rate']:.2f} "
           f"noop {stats['noop_rate']:.2f} max_prompt {stats['max_prompt_tokens']} seconds {stats['eval_seconds']:.0f}"
           if recs else f"FAILED: {err}")
    )  # fmt: skip
if records:
    tokens = sum(r["completion_tokens"] for r in records)
    print(
        f"[bench] {len(records)} episodes in {wall:.0f} s: mean return {sum(r['return'] for r in records) / len(records):+.3f}, "
        f"{tokens} reply tokens ({tokens / wall:.0f}/s), {sum(r['model_calls'] for r in records)} calls"
    )
if args.out:
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
