"""Chain state and harness evaluation for proposer RL.

Dataset row r belongs to chain c = r % n_chains and slot r // n_chains. Rows are consumed in order,
so every chain is visited once every n_chains / (groups per step) steps.

First episode of row r (under the chain's file lock):
  1. commit the chain's previous row: among its candidates the one with the highest scoring-slice
     EM becomes the new parent; the chain keeps its parent if no candidate executes;
  2. draw a feedback slice and a disjoint scoring slice from the training pool, seeded by
     (chain, row); run the parent on the feedback slice with traces and build the revision prompt.
     The parent's scoring-slice EM is also measured, for monitoring only.
Every episode records its revision as a candidate of the row.

Chain state lives in `state_dir`, which must be node-local (fcntl locks; every env worker runs on
one node), and is optionally mirrored to `mirror_dir` on a shared filesystem.
"""

import fcntl
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import verifiers.v1 as vf
from pydantic import Field, model_validator

from harness_revision.revision import build_revision_prompt

PACKAGE_DIR = Path(__file__).parent
EXECUTOR = PACKAGE_DIR / "executor.py"


class RevisionTaskConfig(vf.TaskConfig):
    train_file: Path = PACKAGE_DIR / "data" / "hotpot_train2000.jsonl"
    """Training pool (jsonl) the feedback and scoring slices are drawn from."""
    state_dir: Path = Field(default_factory=lambda: Path(tempfile.gettempdir()) / "harness_rl" / "state")
    """Live chain state. Node-local, and empty at the start of a run."""
    mirror_dir: Path | None = None
    """Copy of each chain file on a shared filesystem, for inspection after the job."""
    seed_file: Path = PACKAGE_DIR / "seed_harness.py"
    solver_base_url: str = "http://localhost:8010/v1"
    """Solver endpoint(s); a comma-separated list is load-balanced round-robin."""
    solver_model: str = "Qwen/Qwen3-8B"
    retriever_url: str = "http://localhost:8001"
    feedback_size: int = 6
    scoring_size: int = 64
    validity_bonus: float = 0.1
    max_searches: int = 12
    base_seed: int = 20260909
    eval_threads: int = 16
    eval_timeout: float = 900
    tokenizer: str = "Qwen/Qwen3-4B"
    """Tokenizer of the proposer, to decode its sampled tokens."""
    max_prompt_tokens: int = 10240
    """Prompts are expected to stay under this; `prompt_over_limit` reports the ones that do not."""

    @model_validator(mode="after")
    def absolute_paths(self):
        """Env workers do not share the launch directory."""
        for field in ("train_file", "state_dir", "mirror_dir", "seed_file"):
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


class ChainStore:
    def __init__(self, settings: RevisionTaskConfig):
        self.settings = settings
        self.tmp_dir = settings.state_dir / "tmp"
        self.cand_dir = settings.state_dir / "cands"
        for directory in (self.tmp_dir, self.cand_dir, settings.mirror_dir):
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)
        self.train = [json.loads(line) for line in open(settings.train_file) if line.strip()]
        self.by_id = {ex["id"]: ex for ex in self.train}
        self.seed_code = settings.seed_file.read_text()

    def episode_reward(self, em: float | None) -> float:
        """em: scoring-slice EM of the revision, None if it has no runnable code or its scoring run failed."""
        return 0.0 if em is None else em + self.settings.validity_bonus

    def eval_tasks(
        self, code: str, tasks: list[dict], want_trace: bool, threads: int | None = None
    ) -> tuple[float | None, list[dict], str | None]:
        """Run harness `code` on task dicts in the executor subprocess -> (em, recs, err)."""
        settings = self.settings
        tag = uuid.uuid4().hex[:12]
        cpath = self.tmp_dir / f"h_{tag}.py"
        tpath = self.tmp_dir / f"h_{tag}.tasks.jsonl"
        opath = self.tmp_dir / f"h_{tag}.jsonl"
        cpath.write_text(code)
        with open(tpath, "w") as f:
            for ex in tasks:
                f.write(json.dumps(ex) + "\n")
        cmd = [
            sys.executable, str(EXECUTOR), "--harness", str(cpath), "--tasks", str(tpath), "--out", str(opath),
            "--threads", str(min(threads or settings.eval_threads, len(tasks))),
            "--max-searches", str(settings.max_searches),
        ]  # fmt: skip
        if want_trace:
            cmd.append("--trace")
        env = dict(os.environ)
        env["SOLVER_BASE_URL"] = settings.solver_base_url
        env["SOLVER_MODEL"] = settings.solver_model
        env["RETRIEVER_URL"] = settings.retriever_url
        # A harness that crashes or times out is an outcome of the episode (reward 0), not an infrastructure error.
        try:
            subprocess.run(cmd, timeout=settings.eval_timeout, capture_output=True, check=True, env=env)
            recs = [json.loads(line) for line in open(opath)]
            return sum(r["score"] for r in recs) / len(recs), recs, None
        except subprocess.CalledProcessError as e:
            return None, [], (e.stderr or b"").decode()[-300:]
        except subprocess.TimeoutExpired:
            return None, [], "evaluation timed out"
        finally:
            for p in (cpath, tpath, opath):
                p.unlink(missing_ok=True)

    def chain_path(self, c: int) -> Path:
        return self.settings.state_dir / f"chain_{c}.json"

    def locked(self, c: int) -> Locked:
        return Locked(self.settings.state_dir / f"chain_{c}.lock")

    def load_chain(self, c: int) -> dict:
        p = self.chain_path(c)
        if p.exists():
            return json.load(open(p))
        return {"chain": c, "code": self.seed_code, "depth": 0, "history": [], "pending": {}}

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
            cands = [x for x in pend["cands"] if x["em"] is not None]
            rec = {
                "row": r_old, "depth_before": st["depth"], "parent_em": pend["parent_em"],
                "n_cands": len(pend["cands"]), "n_valid": len(cands),
            }  # fmt: skip
            if cands:
                best = max(cands, key=lambda x: x["em"])
                st["code"] = open(best["code_path"]).read()
                st["depth"] += 1
                rec.update(chosen_em=best["em"], chosen_path=best["code_path"])
            else:
                rec.update(chosen_em=None, note="no candidate executes: parent kept")
            st["history"].append(rec)
            print(
                f"[chain {st['chain']}] row {r_old}: -> depth {st['depth']} "
                f"(chosen EM {rec['chosen_em']}, {len(cands)}/{len(pend['cands'])} valid)",
                flush=True,
            )

    def prepare_row(self, c: int, row: int) -> tuple[str, list[str], float | None]:
        """First caller (per chain, per row) commits older rows and builds this row's prompt."""
        settings = self.settings
        with self.locked(c):
            st = self.load_chain(c)
            self.commit_older(st, row)
            key = str(row)
            if key not in st["pending"]:
                rng = random.Random(settings.base_seed + 7919 * c + row)
                fb = rng.sample(self.train, settings.feedback_size)
                fb_ids = {ex["id"] for ex in fb}
                scoring = rng.sample([ex for ex in self.train if ex["id"] not in fb_ids], settings.scoring_size)
                _, recs, err = self.eval_tasks(st["code"], fb, True, threads=6)
                if err is not None:
                    recs = [{"id": ex["id"], "answer": "", "score": False, "error": err, "trace": []} for ex in fb]
                parent_em = err2 = None
                for _ in range(2):
                    parent_em, _, err2 = self.eval_tasks(st["code"], scoring, False)
                    if err2 is None:
                        break
                prompt = build_revision_prompt(st["code"], fb, recs, max_searches=settings.max_searches)
                st["pending"][key] = {
                    "fb_ids": [ex["id"] for ex in fb], "scoring_ids": [ex["id"] for ex in scoring],
                    "parent_em": parent_em, "depth": st["depth"], "prompt": prompt, "cands": [],
                }  # fmt: skip
                print(
                    f"[chain {c}] row {row}: depth {st['depth']} parent_em={parent_em} prompt_chars={len(prompt)}",
                    flush=True,
                )
                self.save_chain(st)
            pend = st["pending"][key]
            return pend["prompt"], pend["scoring_ids"], pend["parent_em"]

    def record_candidate(self, c: int, row: int, code: str | None, em: float | None) -> None:
        code_path = None
        if code is not None:
            code_path = str(self.cand_dir / f"c{c}_r{row}_{uuid.uuid4().hex[:8]}.py")
            with open(code_path, "w") as f:
                f.write(code)
        with self.locked(c):
            st = self.load_chain(c)
            pend = st["pending"].get(str(row))
            if pend is not None:
                pend["cands"].append({"em": em, "code_path": code_path})
                self.save_chain(st)
