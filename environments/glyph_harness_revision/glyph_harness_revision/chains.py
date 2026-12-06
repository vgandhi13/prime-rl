"""Chain state and harness evaluation for proposer RL on GlyphBench.

Dataset row r belongs to chain c = r % n_chains and slot r // n_chains. Chain c adapts the harness
to one game, `tasks[c % len(tasks)]`. Rows are consumed in order, so every chain is visited once
every n_chains / (groups per step) steps.

First episode of row r (under the chain's file lock):
  1. commit the chain's previous row: among its candidates the one with the highest scoring-slice
     return becomes the new parent; the chain keeps its parent if no candidate executes;
  2. draw feedback seeds and disjoint scoring seeds from the game's training seeds, seeded by
     (chain, row); play the parent on the feedback seeds with traces and build the revision prompt.
     The parent's scoring-slice return is also measured, for monitoring only.
Every episode records its revision as a candidate of the row.

Chain state lives in `state_dir`, which must be node-local (fcntl locks; every env worker runs on
one node), and is optionally mirrored to `mirror_dir` on a shared filesystem.
"""

import fcntl
import functools
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import verifiers.v1 as vf
from pydantic import Field, model_validator

from glyph_harness_revision.revision import build_revision_prompt

PACKAGE_DIR = Path(__file__).parent
EXECUTOR = PACKAGE_DIR / "executor.py"
GLYPHBENCH_DIR = PACKAGE_DIR.parents[1] / "glyphbench"
EX_TEMPFAIL = 75


class SolverUnavailable(RuntimeError):
    """The solver endpoint failed: the rollout has no outcome and must be replaced."""


class GlyphRevisionTaskConfig(vf.TaskConfig):
    task_file: Path = GLYPHBENCH_DIR / "configs" / "rl" / "qwen35-4b-glyphbench" / "hero100_tasks.txt"
    """Games the chains adapt to, one GlyphBench task id per line (the paper's 100-task training mixture)."""
    seed_start: int = 42
    num_seeds: int = Field(512, ge=1)
    """Episode seeds the feedback and scoring slices are drawn from (GlyphBench's training seed pool)."""
    state_dir: Path = Field(default_factory=lambda: Path(tempfile.gettempdir()) / "glyph_harness_rl" / "state")
    """Live chain state. Node-local, and empty at the start of a run."""
    mirror_dir: Path | None = None
    """Copy of each chain file on a shared filesystem, for inspection after the job."""
    seed_file: Path = PACKAGE_DIR / "seed_harness.py"
    solver_base_url: str = Field(
        default_factory=lambda: os.environ.get("GLYPH_SOLVER_BASE_URL", "http://localhost:8010/v1,http://localhost:8011/v1")
    )
    """Solver endpoint(s); a comma-separated list is spread over the episodes round-robin.
    Defaults to $GLYPH_SOLVER_BASE_URL, so a job can pick its ports when it starts."""
    solver_model: str = "Qwen/Qwen3.5-4B"
    feedback_size: int = Field(2, ge=1)
    scoring_size: int = Field(8, ge=1)
    validity_bonus: float = 0.1
    max_turns: int = Field(64, ge=1)
    """Turn cap of an episode (a game with a shorter native horizon keeps it)."""
    max_output_tokens: int = Field(1024, ge=1)
    """Token cap of one solver reply."""
    context_limit: int = 65536
    """The solver's context size, as served."""
    calls_per_turn: int = Field(2, ge=1)
    """An episode may make this many solver calls per turn of its turn cap."""
    base_seed: int = 20260909
    episode_timeout: float = 2400
    """Seconds after which an episode gets no more solver calls and is finished with no-ops."""
    eval_timeout: float = 3000
    """Seconds after which a whole harness evaluation is killed (the harness then counts as not executing)."""
    tokenizer: str = "Qwen/Qwen3.5-4B"
    """Tokenizer of the proposer, to decode its sampled tokens and to size the revision prompt."""
    max_prompt_tokens: int = 12000
    """The revision prompt's trace detail is reduced until it fits this many tokens."""

    @model_validator(mode="after")
    def absolute_paths(self):
        """Env workers do not share the launch directory."""
        for field in ("task_file", "state_dir", "mirror_dir", "seed_file"):
            path = getattr(self, field)
            if path is not None:
                setattr(self, field, path.resolve())
        return self


class Locked:
    """Exclusive fcntl lock on the chain's lock file."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.fh = open(self.path, "a+")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


TOKENIZER_LOCK = threading.Lock()


@functools.cache
def _load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def load_tokenizer(name: str):
    # Rows are prepared in threads: a first import of transformers from two of them at once fails.
    with TOKENIZER_LOCK:
        return _load_tokenizer(name)


def game_rules(task_id: str) -> str:
    from glyphbench.core import make_env

    game = make_env(task_id)
    try:
        return game.system_prompt().rstrip()
    finally:
        game.close()


class ChainStore:
    def __init__(self, settings: GlyphRevisionTaskConfig):
        self.settings = settings
        self.tmp_dir = settings.state_dir / "tmp"
        self.cand_dir = settings.state_dir / "cands"
        for directory in (self.tmp_dir, self.cand_dir, settings.mirror_dir):
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)
        lines = (line.strip() for line in settings.task_file.read_text().splitlines())
        self.tasks = [line for line in lines if line and not line.startswith("#")]
        if not self.tasks:
            raise ValueError(f"no tasks in {settings.task_file}")
        self.seed_code = settings.seed_file.read_text()

    def game_of(self, c: int) -> str:
        return self.tasks[c % len(self.tasks)]

    def episode_reward(self, score: float | None) -> float:
        """score: mean scoring-slice return of the revision (in [-1, 1]), None if it has no runnable
        code or its scoring run failed. A harness that executes always beats one that does not."""
        return 0.0 if score is None else (score + 1) / 2 + self.settings.validity_bonus

    def count_tokens(self, text: str) -> int:
        return len(load_tokenizer(self.settings.tokenizer).encode(text))

    def play(self, code: str, task_id: str, seeds: list[int], want_trace: bool) -> tuple[float | None, list[dict], str | None]:
        """Play harness `code` on `seeds` of one game in the executor subprocess -> (mean return, recs, err)."""
        settings = self.settings
        tag = uuid.uuid4().hex[:12]
        cpath = self.tmp_dir / f"h_{tag}.py"
        epath = self.tmp_dir / f"h_{tag}.episodes.jsonl"
        opath = self.tmp_dir / f"h_{tag}.jsonl"
        cpath.write_text(code)
        with open(epath, "w") as f:
            for seed in seeds:
                f.write(json.dumps({"id": f"{task_id}#seed={seed}", "task_id": task_id, "seed": seed}) + "\n")
        cmd = [
            sys.executable, str(EXECUTOR), "--harness", str(cpath), "--episodes", str(epath), "--out", str(opath),
            "--threads", str(len(seeds)), "--max-turns", str(settings.max_turns),
            "--max-output-tokens", str(settings.max_output_tokens), "--context-limit", str(settings.context_limit),
            "--calls-per-turn", str(settings.calls_per_turn), "--episode-timeout", str(settings.episode_timeout),
        ]  # fmt: skip
        if want_trace:
            cmd.append("--trace")
        env = dict(os.environ)
        env["SOLVER_BASE_URL"] = settings.solver_base_url
        env["SOLVER_MODEL"] = settings.solver_model
        # A harness that crashes or times out is an outcome of the episode (reward 0), not an infrastructure error.
        try:
            subprocess.run(cmd, timeout=settings.eval_timeout, capture_output=True, check=True, env=env)
            recs = [json.loads(line) for line in open(opath)]
            return sum(r["return"] for r in recs) / len(recs), recs, None
        except subprocess.CalledProcessError as e:
            stderr = (e.stderr or b"").decode(errors="replace")[-300:]
            if e.returncode == EX_TEMPFAIL:
                raise SolverUnavailable(stderr) from None
            return None, [], stderr
        except subprocess.TimeoutExpired:
            return None, [], "evaluation timed out"
        finally:
            for p in (cpath, epath, opath):
                p.unlink(missing_ok=True)

    def chain_path(self, c: int) -> Path:
        return self.settings.state_dir / f"chain_{c}.json"

    def locked(self, c: int) -> Locked:
        return Locked(self.settings.state_dir / f"chain_{c}.lock")

    def load_chain(self, c: int) -> dict:
        p = self.chain_path(c)
        if p.exists():
            return json.load(open(p))
        return {"chain": c, "task_id": self.game_of(c), "code": self.seed_code, "depth": 0, "history": [], "pending": {}}

    def save_chain(self, st: dict) -> None:
        p = self.chain_path(st["chain"])
        tmp = p.with_suffix(".json.tmp")
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, p)
        if self.settings.mirror_dir is not None:
            # The mirror is only for inspection: a hiccup of the shared filesystem must not fail a rollout.
            try:
                shutil.copy(p, self.settings.mirror_dir / p.name)
            except OSError:
                pass

    def commit_older(self, st: dict, row: int) -> None:
        """Advance the chain with the best candidate of any pending row older than `row`."""
        for r_old in sorted(int(k) for k in st["pending"] if int(k) < row):
            pend = st["pending"].pop(str(r_old))
            cands = [x for x in pend["cands"] if x["score"] is not None]
            rec = {
                "row": r_old, "depth_before": st["depth"], "parent_score": pend["parent_score"],
                "n_cands": len(pend["cands"]), "n_valid": len(cands),
            }  # fmt: skip
            if cands:
                best = max(cands, key=lambda x: x["score"])
                st["code"] = open(best["code_path"]).read()
                st["depth"] += 1
                rec.update(chosen_score=best["score"], chosen_path=best["code_path"])
            else:
                rec.update(chosen_score=None, note="no candidate executes: parent kept")
            st["history"].append(rec)
            print(
                f"[chain {st['chain']}] row {r_old}: -> depth {st['depth']} "
                f"(chosen return {rec['chosen_score']}, {len(cands)}/{len(pend['cands'])} valid)",
                flush=True,
            )

    def prepare_row(self, c: int, row: int) -> dict:
        """First caller (per chain, per row) commits older rows and builds this row's prompt.
        -> the row's pending record (prompt, task_id, scoring_seeds, parent_score)."""
        settings = self.settings
        with self.locked(c):
            st = self.load_chain(c)
            self.commit_older(st, row)
            key = str(row)
            if key not in st["pending"]:
                task_id = st["task_id"]
                rng = random.Random(settings.base_seed + 7919 * c + row)
                seeds = rng.sample(range(settings.seed_start, settings.seed_start + settings.num_seeds),
                                   settings.feedback_size + settings.scoring_size)  # fmt: skip
                feedback, scoring = seeds[: settings.feedback_size], seeds[settings.feedback_size :]
                # The feedback run and the parent's monitoring run are independent: play them side by side.
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fb = pool.submit(self.play, st["code"], task_id, feedback, True)
                    parent = pool.submit(self.play, st["code"], task_id, scoring, False)
                    (_, recs, err), (parent_score, parent_recs, _) = fb.result(), parent.result()
                if err is not None:
                    # A parent that no longer runs (it ran when it was chosen) still gets a revision prompt.
                    recs = [self.failed_record(task_id, seed, err) for seed in feedback]
                prompt = build_revision_prompt(
                    st["code"], task_id, game_rules(task_id), recs,
                    max_output_tokens=settings.max_output_tokens, context_limit=settings.context_limit,
                    max_calls=settings.calls_per_turn * settings.max_turns,
                    count_tokens=self.count_tokens, max_prompt_tokens=settings.max_prompt_tokens,
                )  # fmt: skip
                st["pending"][key] = {
                    "task_id": task_id, "feedback_seeds": feedback, "scoring_seeds": scoring,
                    "parent_score": parent_score, "feedback_score": None if err else sum(r["return"] for r in recs) / len(recs),
                    "parent_stats": summarize(parent_recs), "depth": st["depth"], "prompt": prompt, "cands": [],
                }  # fmt: skip
                print(
                    f"[chain {c}] row {row}: {task_id} depth {st['depth']} parent_return={parent_score} "
                    f"prompt_chars={len(prompt)}",
                    flush=True,
                )
                self.save_chain(st)
            return st["pending"][key]

    def failed_record(self, task_id: str, seed: int, err: str) -> dict:
        return {
            "id": f"{task_id}#seed={seed}", "task_id": task_id, "seed": seed, "return": 0.0, "turns": 0,
            "max_turns": self.settings.max_turns, "agent_turns": 0, "auto_turns": 0, "terminated": False,
            "truncated": False, "invalid_actions": 0, "action_counts": {}, "noop_action": "", "model_calls": 0,
            "cut_replies": 0,
            "context_hits": 0, "prompt_tokens": 0, "completion_tokens": 0, "max_prompt_tokens": 0,
            "error": f"the harness did not run: {err}", "seconds": 0.0, "trace": [], "final_obs": "",
        }  # fmt: skip

    def record_candidate(self, c: int, row: int, code: str | None, score: float | None) -> None:
        code_path = None
        if code is not None:
            code_path = str(self.cand_dir / f"c{c}_r{row}_{uuid.uuid4().hex[:8]}.py")
            with open(code_path, "w") as f:
                f.write(code)
        with self.locked(c):
            st = self.load_chain(c)
            pend = st["pending"].get(str(row))
            if pend is not None:
                pend["cands"].append({"score": score, "code_path": code_path})
                self.save_chain(st)


def summarize(recs: list[dict]) -> dict[str, float]:
    """Per-episode means of what a harness evaluation did, for monitoring."""
    if not recs:
        return {}
    n = len(recs)
    turns = max(sum(r["turns"] for r in recs), 1)
    calls = max(sum(r["model_calls"] for r in recs), 1)
    return {
        "turns": sum(r["turns"] for r in recs) / n,
        "auto_turn_rate": sum(r["auto_turns"] for r in recs) / turns,
        "noop_rate": sum(r["action_counts"].get(r["noop_action"], 0) + r["auto_turns"] for r in recs) / turns,
        "episode_error_rate": sum(1 for r in recs if r["error"]) / n,
        "model_calls": sum(r["model_calls"] for r in recs) / n,
        "cut_reply_rate": sum(r["cut_replies"] for r in recs) / calls,
        "context_hit_rate": sum(1 for r in recs if r["context_hits"]) / n,
        "reply_tokens": sum(r["completion_tokens"] for r in recs) / calls,
        "solver_tokens": sum(r["completion_tokens"] for r in recs) / n,
        "max_prompt_tokens": max(r["max_prompt_tokens"] for r in recs),
        "eval_seconds": max(r["seconds"] for r in recs),
    }
