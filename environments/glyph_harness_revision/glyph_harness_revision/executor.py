"""Harness executor for GlyphBench episodes (run as a subprocess; the caller enforces a wall-clock
timeout; not an OS sandbox).

Loads a harness file that defines run(game), plays one episode per line of an episode file
({"id", "task_id", "seed"}) and writes one JSON line per episode: its return and what happened
[and the per-turn trace]. The harness reaches the solver only through `harness_runtime.model_call`
and the simulator only through the `game` object; both are traced and budget-capped.

The game does not stop when the harness does: if run() returns or raises before the episode is
over, the remaining turns are played with the game's no-op action.

  python executor.py --harness h.py --episodes episodes.jsonl --out results.jsonl \
      [--threads 8] [--trace] [--max-turns 64] [--max-output-tokens 1024] [--context-limit 65536]

Env: SOLVER_BASE_URL, SOLVER_MODEL.
Exit code 75: the solver endpoint failed (an infrastructure fault); no results are written.
"""

import argparse
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import glyphbench  # noqa: F401
except ModuleNotFoundError:  # source checkout: GlyphBench sits next to this package
    sys.path.insert(0, os.path.join(HERE, "..", "..", "glyphbench", "src"))

from glyphbench.core import make_env  # noqa: E402
from solver import ContextLimitExceeded, Solver, SolverUnavailable  # noqa: E402

EX_TEMPFAIL = 75
REPLY_HEAD, REPLY_TAIL = 300, 900  # characters of a reply kept in a trace


class CallBudgetExceeded(Exception):
    pass


class EpisodeTimeout(Exception):
    pass


# The running episode lives in a thread-local: the harness-facing `game` object and the runtime
# primitives hold no reference to the simulator.
_ctx = threading.local()


def _episode() -> "Episode":
    ep = getattr(_ctx, "ep", None)
    if ep is None:
        raise RuntimeError("the game and model_call are only usable from the thread that runs run(game)")
    return ep


class Episode:
    """Runner-side state of one episode."""

    def __init__(self, spec: dict, args, solver: Solver, want_trace: bool):
        self.spec = spec
        native = make_env(spec["task_id"])
        native_turns = native.max_turns
        with suppress(Exception):
            native.close()
        self.env = make_env(spec["task_id"], max_turns=min(native_turns, args.max_turns))
        self.solver = solver
        self.max_output_tokens = args.max_output_tokens
        self.context_limit = args.context_limit
        self.max_calls = args.calls_per_turn * self.env.max_turns
        self.deadline = time.time() + args.episode_timeout
        self.want_trace = want_trace
        actions = self.env.action_spec
        try:
            self.noop_index = actions.index_of(self.env.noop_action_name)
        except KeyError:
            self.noop_index = 0
        self.obs, _ = self.env.reset(int(spec["seed"]))
        self.done = self.terminated = self.truncated = False
        self.total = 0.0
        self.calls = self.cut_replies = self.context_hits = 0
        self.prompt_tokens = self.completion_tokens = self.max_prompt_tokens = 0
        self.usage = (0, 0)
        self.invalid = self.auto_turns = 0
        self.action_counts: dict[str, int] = {}
        self.pending: list[dict] = []  # model calls since the last step
        self.trace: list[dict] = []

    def model_call(self, messages, max_tokens, thinking) -> str:
        if time.time() > self.deadline:
            raise EpisodeTimeout("the episode's wall-clock budget is spent")
        if self.calls >= self.max_calls:
            raise CallBudgetExceeded(f"more than {self.max_calls} model calls in this episode")
        self.calls += 1
        n = self.max_output_tokens if max_tokens is None else max(1, min(int(max_tokens), self.max_output_tokens))
        try:
            reply = self.solver.complete(messages, n, bool(thinking))
        except ContextLimitExceeded:
            self.context_hits += 1
            self.pending.append({"error": "ContextLimitExceeded"})
            raise
        self.usage = (reply.prompt_tokens, reply.completion_tokens)
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        self.max_prompt_tokens = max(self.max_prompt_tokens, reply.prompt_tokens)
        self.cut_replies += reply.finish == "length"
        text = reply.text
        if len(text) > REPLY_HEAD + REPLY_TAIL:
            text = text[:REPLY_HEAD] + "\n[...]\n" + text[-REPLY_TAIL:]
        self.pending.append({"reply": text, "tokens": reply.completion_tokens, "cut": reply.finish == "length"})
        return reply.text

    def step(self, name, auto: bool = False) -> tuple[str, float, bool]:
        if self.done:
            return self.obs, 0.0, True
        actions = self.env.action_spec
        try:
            index, valid = actions.index_of(str(name)), True
        except KeyError:
            index, valid = self.noop_index, False
        turn, before = self.env.turn, self.obs
        self.obs, reward, self.terminated, self.truncated, _ = self.env.step(index)
        self.done = bool(self.terminated or self.truncated)
        self.total += reward
        self.invalid += not valid
        self.auto_turns += auto
        applied = actions.names[index]
        if not auto:
            self.action_counts[applied] = self.action_counts.get(applied, 0) + 1
        if self.want_trace:
            self.trace.append({
                "turn": turn, "obs": before, "calls": self.pending, "requested": str(name)[:60],
                "action": applied, "valid": valid, "auto": auto, "reward": reward,
            })  # fmt: skip
        self.pending = []
        return self.obs, reward, self.done

    def record(self, error: str | None, seconds: float) -> dict:
        rec = {
            "id": self.spec["id"], "task_id": self.spec["task_id"], "seed": self.spec["seed"],
            "return": self.total, "turns": self.env.turn, "max_turns": self.env.max_turns,
            "agent_turns": self.env.turn - self.auto_turns, "auto_turns": self.auto_turns,
            "terminated": bool(self.terminated), "truncated": bool(self.truncated),
            "invalid_actions": self.invalid, "action_counts": self.action_counts,
            "noop_action": self.env.action_spec.names[self.noop_index],
            "model_calls": self.calls, "cut_replies": self.cut_replies, "context_hits": self.context_hits,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "max_prompt_tokens": self.max_prompt_tokens, "error": error, "seconds": round(seconds, 1),
        }  # fmt: skip
        if self.want_trace:
            rec["trace"] = self.trace
            rec["final_obs"] = self.obs
        return rec


class Game:
    """One episode as the harness sees it."""

    def __init__(self, ep: Episode, task_id: str):
        env = ep.env
        self.task_id = task_id
        self.rules = env.system_prompt().rstrip()
        self.actions_text = env.action_spec.render_for_prompt().strip()
        self.action_names = tuple(env.action_spec.names)
        self.noop_action = env.action_spec.names[ep.noop_index]
        self.max_turns = env.max_turns
        self.max_output_tokens = ep.max_output_tokens
        self.context_limit = ep.context_limit

    @property
    def turn(self) -> int:
        return _episode().env.turn

    @property
    def observation(self) -> str:
        return _episode().obs

    @property
    def done(self) -> bool:
        return _episode().done

    @property
    def total_reward(self) -> float:
        return _episode().total

    def is_valid(self, name) -> bool:
        try:
            _episode().env.action_spec.index_of(str(name))
        except KeyError:
            return False
        return True

    def step(self, name) -> tuple[str, float, bool]:
        """Take the named action -> (observation, reward, done). An unknown name is replaced by the no-op."""
        return _episode().step(name)


def _model_call(messages, max_tokens=None, thinking=True):
    """Runner-owned LLM primitive: traced and budget-capped, not modifiable by the harness."""
    return _episode().model_call(messages, max_tokens, thinking)


def _last_usage():
    return _episode().usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--max-turns", type=int, default=64)
    ap.add_argument("--max-output-tokens", type=int, default=1024)
    ap.add_argument("--context-limit", type=int, default=65536)
    ap.add_argument("--calls-per-turn", type=int, default=2)
    ap.add_argument("--episode-timeout", type=float, default=2400.0)
    ap.add_argument("--llm-timeout", type=float, default=600.0)
    args = ap.parse_args()

    # Register the REAL harness_runtime module so the harness's `from harness_runtime import ...`
    # resolves to runner-owned implementations. The on-disk harness_runtime.py is only a stub.
    rt = types.ModuleType("harness_runtime")
    rt.model_call = _model_call
    rt.last_usage = _last_usage
    rt.ContextLimitExceeded = ContextLimitExceeded
    rt.CallBudgetExceeded = CallBudgetExceeded
    sys.modules["harness_runtime"] = rt

    ns = {"__name__": "harness"}
    exec(compile(open(args.harness).read(), args.harness, "exec"), ns)
    run = ns["run"]

    specs = [json.loads(line) for line in open(args.episodes)]
    solver = Solver(os.environ["SOLVER_BASE_URL"], os.environ["SOLVER_MODEL"], timeout=args.llm_timeout)
    unavailable: list[str] = []

    def run_one(spec):
        t0 = time.time()
        ep = Episode(spec, args, solver, args.trace)
        _ctx.ep = ep
        error = None
        try:
            run(Game(ep, spec["task_id"]))
        except SolverUnavailable as e:
            unavailable.append(str(e))
            return None
        except (Exception, SystemExit) as e:
            error = repr(e)[:300]
        try:
            while not ep.done:
                ep.step(ep.env.action_spec.names[ep.noop_index], auto=True)
        finally:
            _ctx.ep = None
            with suppress(Exception):
                ep.env.close()
        return ep.record(error, time.time() - t0)

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        results = list(pool.map(run_one, specs))
    if unavailable:
        print(f"solver unavailable: {unavailable[0]}", file=sys.stderr)
        sys.exit(EX_TEMPFAIL)

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    n = len(results)
    print(
        f"return={sum(r['return'] for r in results) / n:+.4f} n={n} errors={sum(1 for r in results if r['error'])} "
        f"calls={sum(r['model_calls'] for r in results)} completion_tokens={sum(r['completion_tokens'] for r in results)} "
        f"seconds={max(r['seconds'] for r in results)}"
    )


if __name__ == "__main__":
    main()
