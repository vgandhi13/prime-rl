"""Persistent BM25 retrieval HTTP service.

Loads the index once and serves searches, so the many executor subprocesses don't each pay the
index load (~1 min / ~4 GB RAM for the 5.23M-abstract HotpotQA corpus).

  RETRIEVAL_INDEX_DIR=indexes/hotpot python retrieval_server.py --port 8001
  GET /search?query=...&k=7  ->  {"passages": [...]}

Clients: set RETRIEVER_URL=http://<host>:8001 (see multihop/retriever.py).
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from multihop.retriever import Retriever


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/health":
            self._send(200, {"status": "ok"})
            return
        if url.path != "/search":
            self._send(404, {"error": "not found"})
            return
        q = parse_qs(url.query)
        query = q.get("query", [""])[0]
        k = int(q.get("k", ["7"])[0])
        try:
            passages = Retriever.get().search(query, k=k)
            self._send(200, {"passages": passages})
        except Exception as e:
            self._send(500, {"error": repr(e)})

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    print("loading index ...")
    Retriever.get().search("warmup query", k=1)
    print(f"serving on :{args.port}")
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
