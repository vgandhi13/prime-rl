"""BM25 retrieval (bm25s, k1=0.9, b=0.4, English stemmer + stopwords) with a diskcache memo.

The index directory holds `wiki.abstracts.2017.jsonl` (one {title, text: [sentences]} per line) and
`bm25s_retriever/`; passages are rendered "Title | text". RETRIEVAL_INDEX_DIR selects the corpus
(default indexes/hotpot). If RETRIEVER_URL is set (see retrieval_server.py), searches go over HTTP
instead of loading the index in-process.
"""

import json
import os
import threading
import urllib.parse
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.environ.get("RETRIEVAL_INDEX_DIR", os.path.join(BASE, "indexes", "hotpot"))
# query cache; put it on a local disk (networked filesystems can stall diskcache)
CACHE_DIR = os.environ.get("RETRIEVER_CACHE_DIR", os.path.join(INDEX_DIR, "retriever_cache"))

_cache = None
_cache_lock = threading.Lock()


def _get_cache():
    # lazy: only needed for local (non-HTTP) search
    global _cache
    with _cache_lock:
        if _cache is None:
            from diskcache import Cache

            # default size_limit (1GB) causes eviction-transaction stalls once full,
            # which can freeze the whole service on networked filesystems
            _cache = Cache(CACHE_DIR, size_limit=int(8e9))
        return _cache


class Retriever:
    _singleton = None
    _lock = threading.Lock()

    def __init__(self, index_dir: str = INDEX_DIR):
        self.index_dir = index_dir
        self.retriever = None
        self.corpus = None
        self.stemmer = None
        self._init_lock = threading.Lock()
        self._query_lock = threading.Lock()

    @classmethod
    def get(cls) -> "Retriever":
        with cls._lock:
            if cls._singleton is None:
                cls._singleton = Retriever()
            return cls._singleton

    def _ensure_loaded(self):
        if self.retriever is not None:
            return
        with self._init_lock:
            if self.retriever is not None:
                return
            import bm25s
            import Stemmer
            import ujson

            jsonl = os.path.join(self.index_dir, "wiki.abstracts.2017.jsonl")
            index = os.path.join(self.index_dir, "bm25s_retriever")
            assert os.path.exists(jsonl) and os.path.exists(index), (
                f"Retrieval index not found under {self.index_dir}. "
                f"Run scripts/build_index.py / scripts/build_data.py first."
            )
            corpus = []
            with open(jsonl) as f:
                for line in f:
                    line = ujson.loads(line)
                    corpus.append(f"{line['title']} | {' '.join(line['text'])}")
            self.corpus = corpus
            self.retriever = bm25s.BM25.load(index)
            self.stemmer = Stemmer.Stemmer("english")

    def search(self, query: str, k: int = 7) -> list[str]:
        remote = os.environ.get("RETRIEVER_URL")
        if remote:
            url = f"{remote.rstrip('/')}/search?" + urllib.parse.urlencode(
                {"query": query, "k": k}
            )
            with urllib.request.urlopen(url, timeout=120) as resp:
                return json.loads(resp.read())["passages"]
        import bm25s

        cache = _get_cache()
        cached = cache.get(("search", query, k))
        if cached is not None:
            return cached
        self._ensure_loaded()
        tokens = bm25s.tokenize(query, stopwords="en", stemmer=self.stemmer, show_progress=False)
        with self._query_lock:
            results, scores = self.retriever.retrieve(
                tokens, k=k, n_threads=1, show_progress=False
            )
        run = {self.corpus[doc]: float(score) for doc, score in zip(results[0], scores[0])}
        passages = list(run.keys())[:k]
        cache.set(("search", query, k), passages)
        return passages
