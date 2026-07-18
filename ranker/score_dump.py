"""Dump per-(tid, qid, day) gate signals (bm25_top, dense_top) for the
whole collection in one pass.

With novelty disabled, the gate decision for any (BM25_SCORE_GATE,
DENSE_COS_GATE) pair is a pure threshold test on these two numbers -- no
path dependence through TopicMemory -- so a single dump makes the entire
gate frontier computable offline in milliseconds instead of one ~hour
rerun per threshold pair. Doc-level recall follows exactly, because doc
rankings don't depend on the gate at all and the always-report ceiling run
showed every known-relevant doc lands in the top-100 of its own cell.

Output: JSONL rows {"tid", "qid", "day", "bm25_top", "dense_top"}.
"""

import argparse
import json
import sqlite3

import numpy as np

from ranker.bm25 import GlobalBM25Stats, build_day_index, score_day_bm25, tokenize
from ranker.embed_cache import EmbedCache
from ranker.embeddings import Embedder
from ranker.query import build_bm25_query, build_dense_query
from ranker.run import load_topics


def main():
    ap = argparse.ArgumentParser(description="Dump per-question-day gate signals")
    ap.add_argument("--topics", default="data/dev-topics.jsonl")
    ap.add_argument("--db", default="docs.db")
    ap.add_argument("--stop-after-n-days", type=int, default=None)
    ap.add_argument("--out", default="score_dump.jsonl")
    args = ap.parse_args()

    topics = load_topics(args.topics)
    con = sqlite3.connect(args.db)
    days = [r[0] for r in con.execute("SELECT day FROM days ORDER BY seq_day")]
    if args.stop_after_n_days:
        days = days[: args.stop_after_n_days]

    embedder = Embedder()
    embed_cache = EmbedCache(embedder)
    bm25_stats = GlobalBM25Stats()

    # Query embeddings are day-independent -- compute once.
    dense_qvecs = {
        (t["tid"], q["qid"]): embedder.embed_queries([build_dense_query(t, q)])[0]
        for t in topics
        for q in t["questions"]
    }
    bm25_terms = {
        (t["tid"], q["qid"]): tokenize(build_bm25_query(t, q))
        for t in topics
        for q in t["questions"]
    }

    with open(args.out, "w") as f:
        for i, day in enumerate(days, start=1):
            rows = con.execute(
                "SELECT id, text FROM documents WHERE day = ?", (day,)
            ).fetchall()
            if not rows:
                continue
            doc_ids = [r[0] for r in rows]
            texts = [r[1] for r in rows]
            tokenized = {d: tokenize(t) for d, t in zip(doc_ids, texts)}
            bm25_stats.update(list(tokenized.values()))
            day_index = build_day_index(tokenized)
            doc_embeddings = embed_cache.get_or_embed(day, doc_ids, texts)
            emb_matrix = np.stack([doc_embeddings[d] for d in doc_ids])

            for topic in topics:
                tid = topic["tid"]
                for q in topic["questions"]:
                    qid = q["qid"]
                    scores = score_day_bm25(bm25_terms[(tid, qid)], day_index, bm25_stats)
                    bm25_top = max(scores.values(), default=0.0)
                    dense_top = float((emb_matrix @ dense_qvecs[(tid, qid)]).max())
                    print(
                        json.dumps(
                            {
                                "tid": tid,
                                "qid": qid,
                                "day": day,
                                "bm25_top": round(bm25_top, 4),
                                "dense_top": round(dense_top, 4),
                            }
                        ),
                        file=f,
                    )
            if i % 100 == 0:
                print(f"day {i}/{len(days)} ({day})", flush=True)

    con.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
