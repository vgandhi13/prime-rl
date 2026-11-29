#!/usr/bin/env python
"""Build a BM25 index under indexes/<dataset>/ (bm25s, k1=0.9, b=0.4, English stemmer + stopwords).

  hotpot : downloads the 5.23M-abstract wiki.abstracts.2017 corpus (~600 MB, ~3.5 GB on disk, ~20 min)
  musique, 2wiki : normally built by scripts/build_data.py; use this only to rebuild the index from an
                   existing corpus file (pass --force).
  python scripts/build_index.py --dataset hotpot
"""
import argparse, os, shutil, tarfile, urllib.request
import bm25s, Stemmer, ujson

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_URL = "https://huggingface.co/dspy/cache/resolve/main/wiki.abstracts.2017.tar.gz"
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["hotpot", "musique", "2wiki"])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
d = os.path.join(ROOT, "indexes", a.dataset); os.makedirs(d, exist_ok=True)
jsonl, idx = os.path.join(d, "wiki.abstracts.2017.jsonl"), os.path.join(d, "bm25s_retriever")
if not os.path.exists(jsonl):
    assert a.dataset == "hotpot", f"{jsonl} missing: run scripts/build_data.py --dataset {a.dataset}"
    tar = os.path.join(d, "wiki.abstracts.2017.tar.gz")
    if not os.path.exists(tar):
        print("downloading", CORPUS_URL); urllib.request.urlretrieve(CORPUS_URL, tar)
    with tarfile.open(tar, "r:gz") as t:
        t.extractall(path=d)
if os.path.exists(idx) and not a.force:
    print("index exists:", idx); raise SystemExit
corpus = []
with open(jsonl) as f:
    for line in f:
        line = ujson.loads(line); corpus.append(f"{line['title']} | {' '.join(line['text'])}")
print(len(corpus), "documents; tokenizing ...")
tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=Stemmer.Stemmer("english"))
r = bm25s.BM25(k1=0.9, b=0.4); r.index(tokens)
shutil.rmtree(idx, ignore_errors=True); r.save(idx)
print("done:", idx)
