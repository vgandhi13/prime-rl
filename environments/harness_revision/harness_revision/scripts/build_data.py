#!/usr/bin/env python
"""Rebuild the training and evaluation data (and the small retrieval corpora) from the public sources.

  python scripts/build_data.py                     # all three datasets
  python scripts/build_data.py --dataset musique   # one dataset

Writes data/<ds>_dev500.jsonl (feedback + screening pool) and data/<ds>_test300.jsonl, for HotpotQA
also data/hotpot_train2000.jsonl (the RL training pool), and for MuSiQue / 2WikiMultihopQA also
indexes/<ds>/ (corpus + BM25 index). The HotpotQA corpus is the 5.23M Wikipedia abstracts: build it
separately with scripts/build_index.py --dataset hotpot.
Every written file is checked against the sha256 in data/CHECKSUMS.json, so a rebuilt copy is
guaranteed to be the data the reported numbers were computed on.

Sources
  hotpot  : Hugging Face dataset hotpotqa/hotpot_qa (fullwiki, train split, HF order)
  musique : Hugging Face dataset dgslibisey/MuSiQue (validation = MuSiQue-Ans dev, 2,417 questions)
  2wiki   : official release data_ids_april7.zip (github.com/Alab-NII/2wikimultihop): dev.json + id_aliases.json
Splits are deterministic (fixed seeds) and mutually disjoint within a dataset.
"""
import argparse, hashlib, json, os, random, sys, urllib.request, zipfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, SRC = os.path.join(ROOT, "data"), os.path.join(ROOT, "sources")
TWOWIKI_URL = "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1"
CHECKSUMS = json.load(open(os.path.join(DATA, "CHECKSUMS.json"))) if os.path.exists(os.path.join(DATA, "CHECKSUMS.json")) else {}
bad = []


def write_jsonl(relpath, rows, ensure_ascii=True):
    path = os.path.join(ROOT, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=ensure_ascii) + "\n")
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    want = CHECKSUMS.get(relpath)
    status = "no reference checksum" if want is None else "OK, identical to the reference" if want == sha else "MISMATCH"
    if status == "MISMATCH":
        bad.append(relpath)
    print(f"  wrote {relpath} ({len(rows)} rows) sha256 {sha[:12]}  [{status}]")


def build_index(ds, docs, ensure_ascii):
    """docs: [{'title', 'text': [sentences]}] -> indexes/<ds>/ (bm25s k1=0.9 b=0.4, English stemmer + stopwords)."""
    import bm25s, Stemmer
    write_jsonl(f"indexes/{ds}/wiki.abstracts.2017.jsonl", docs, ensure_ascii)
    corpus = [f"{d['title']} | {' '.join(d['text'])}" for d in docs]
    tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False)
    r = bm25s.BM25(k1=0.9, b=0.4); r.index(tokens)
    r.save(os.path.join(ROOT, "indexes", ds, "bm25s_retriever"))
    print(f"  index: {len(docs)} passages -> indexes/{ds}/bm25s_retriever")


def hotpot():
    from datasets import load_dataset
    keep = ["id", "question", "answer", "type", "level", "supporting_facts", "context"]
    full = load_dataset("hotpotqa/hotpot_qa", "fullwiki")["train"]
    n = len(full)
    print(f"  HotpotQA fullwiki train: {n} questions")
    # HF order, three disjoint slices: first 40% -> test, next 40% -> dev, last 20% -> RL training
    first, middle, last = range(0, int(0.4 * n)), range(int(0.4 * n), int(0.8 * n)), range(int(0.8 * n), n)
    pick = lambda idx: [{k: full[i][k] for k in keep} for i in idx]
    rng = random.Random(); rng.seed(1)
    test300 = pick(rng.sample(list(first), 300))
    rng = random.Random(); rng.seed(1)
    held_out = set(rng.sample(list(middle), 300))         # 300 questions of the middle slice, not in the dev pool
    dev500 = pick(random.Random(12).sample([i for i in middle if i not in held_out], 500))
    train2000 = pick(random.Random(11).sample(list(last), 2000))
    write_jsonl("data/hotpot_test300.jsonl", test300)
    write_jsonl("data/hotpot_dev500.jsonl", dev500)
    write_jsonl("data/hotpot_train2000.jsonl", train2000)


def musique():
    from datasets import load_dataset
    recs = [dict(r) for r in load_dataset("dgslibisey/MuSiQue", split="validation")]
    assert len(recs) == 2417, len(recs)

    def convert(rec):
        paras = rec["paragraphs"]
        answers = [rec["answer"]] + [a for a in rec.get("answer_aliases", []) if a and a != rec["answer"]]
        return {"id": rec["id"], "question": rec["question"], "answer": answers if len(answers) > 1 else rec["answer"],
                "type": rec["id"].split("_")[0],
                "supporting_facts": {"title": [p["title"] for p in paras if p["is_supporting"]],
                                     "sent_id": [0 for p in paras if p["is_supporting"]]},
                "context": {"title": [p["title"] for p in paras], "sentences": [[p["paragraph_text"]] for p in paras]}}

    rng = random.Random(2024)
    by_hop = defaultdict(list)
    for r in recs:
        by_hop[r["id"][0]].append(r)                      # '2' / '3' / '4' hops
    test, dev = [], []
    for hop, g in sorted(by_hop.items()):                 # hop-stratified; the first slice is a 150-question set not used here
        rng.shuffle(g)
        a, b, c = (round(k * len(g) / len(recs)) for k in (150, 300, 500))
        test += g[a:a + b]; dev += g[a + b:a + b + c]
    write_jsonl("data/musique_test300.jsonl", [convert(r) for r in test])
    write_jsonl("data/musique_dev500.jsonl", [convert(r) for r in dev])
    seen, docs = set(), []
    for r in recs:
        for p in r["paragraphs"]:
            if (p["title"], p["paragraph_text"]) not in seen:
                seen.add((p["title"], p["paragraph_text"])); docs.append({"title": p["title"], "text": [p["paragraph_text"]]})
    build_index("musique", docs, ensure_ascii=True)


def twowiki():
    d = os.path.join(SRC, "2wiki"); os.makedirs(d, exist_ok=True)
    if not all(os.path.exists(os.path.join(d, f)) for f in ("dev.json", "id_aliases.json")):
        z = os.path.join(d, "data_ids_april7.zip")
        if not os.path.exists(z):
            print("  downloading", TWOWIKI_URL, "(259 MB)"); urllib.request.urlretrieve(TWOWIKI_URL, z)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if os.path.basename(m) in ("dev.json", "id_aliases.json"):
                    with zf.open(m) as s, open(os.path.join(d, os.path.basename(m)), "wb") as t:
                        t.write(s.read())
    recs = json.load(open(os.path.join(d, "dev.json")))
    aliases = {}
    for line in open(os.path.join(d, "id_aliases.json")):
        e = json.loads(line); aliases[e["Q_id"]] = e

    def convert(rec):                                     # gold set of the official evaluation script: answer + aliases + demonyms
        answers = [rec["answer"]]
        e = aliases.get(rec.get("answer_id"))
        if e:
            answers += sorted({a for a in e["aliases"] + e["demonyms"] if a and a != rec["answer"]})
        return {"id": rec["_id"], "question": rec["question"], "answer": answers if len(answers) > 1 else rec["answer"],
                "type": rec["type"],
                "supporting_facts": {"title": [t for t, _ in rec["supporting_facts"]], "sent_id": [s for _, s in rec["supporting_facts"]]},
                "context": {"title": [t for t, _ in rec["context"]], "sentences": [s for _, s in rec["context"]]}}

    def counts(by_type, n):                               # largest-remainder allocation, proportional to type frequency
        total = sum(len(g) for g in by_type.values())
        raw = {t: n * len(g) / total for t, g in by_type.items()}
        c = {t: int(v) for t, v in raw.items()}
        for t in sorted(raw, key=lambda t: raw[t] - c[t], reverse=True)[:n - sum(c.values())]:
            c[t] += 1
        return c

    rng = random.Random(2024)
    by_type = defaultdict(list)
    for r in recs:
        by_type[r["type"]].append(r)
    for t in sorted(by_type):
        rng.shuffle(by_type[t])
    n_te, n_dev = counts(by_type, 300), counts(by_type, 500)
    test, dev = [], []
    for t in sorted(by_type):
        test += by_type[t][:n_te[t]]; dev += by_type[t][n_te[t]:n_te[t] + n_dev[t]]
    rng.shuffle(test); rng.shuffle(dev)
    write_jsonl("data/2wiki_test300.jsonl", [convert(r) for r in test], ensure_ascii=False)
    write_jsonl("data/2wiki_dev500.jsonl", [convert(r) for r in dev], ensure_ascii=False)
    seen, docs = set(), []
    for r in recs:
        for title, sents in r["context"]:
            if (title, " ".join(sents)) not in seen:
                seen.add((title, " ".join(sents))); docs.append({"title": title, "text": sents})
    build_index("2wiki", docs, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all", choices=["all", "hotpot", "musique", "2wiki"])
    a = ap.parse_args()
    for name, fn in [("hotpot", hotpot), ("musique", musique), ("2wiki", twowiki)]:
        if a.dataset in ("all", name):
            print(f"[{name}]"); fn()
    if bad:
        sys.exit(f"CHECKSUM MISMATCH: {bad} differ from the reference data (source dataset changed upstream?)")
    print("done")
