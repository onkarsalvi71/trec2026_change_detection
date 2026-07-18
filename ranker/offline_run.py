"""Fast, server-free run producer for iteration.

Walks docs.db day-by-day calling score_topic_day directly and writes a run
file in the same shape finalize_run produces, so ranker/eval.py can score
it without standing up the API server.

FIDELITY: this loop must stay a faithful mirror of ranker/run.py's day
loop (bm25 update -> build index -> embed -> per-topic score -> end-of-day
memory flush), or we'd be evaluating a different system than we submit. The
real run file (scripts/run_server.sh + scripts/run_ranker.sh) remains the
zero-drift source of truth; this is the fast convenience. See the
offline/real fidelity check in the eval-harness plan before trusting it.
"""

import argparse
import json
import sqlite3

import numpy as np

from ranker.bm25 import GlobalBM25Stats, build_day_index, tokenize
from ranker.embed_cache import EmbedCache
from ranker.embeddings import Embedder
from ranker.memory import TopicMemory
from ranker.run import RUN_DESCRIPTION, load_topics
from ranker.scoring import score_topic_day

DEFAULT_DB = "docs.db"


def offline_run(topics, db_path=DEFAULT_DB, stop_after_n_days=None, progress_every=100):
    """Returns run_records: list of per-topic dicts matching finalize_run's
    output ({"topic": tid, "results": {day: [qr_dict, ...]}})."""
    con = sqlite3.connect(db_path)
    days = [r[0] for r in con.execute("SELECT day FROM days ORDER BY seq_day")]
    if stop_after_n_days is not None:
        days = days[:stop_after_n_days]

    embedder = Embedder()
    embed_cache = EmbedCache(embedder)
    # Fresh every run, same rationale as run.py: state is rebuilt by
    # replaying days 1..N, never loaded from a checkpoint.
    bm25_stats = GlobalBM25Stats()
    memory = TopicMemory(dim=embedder.dim)

    results_by_topic = {t["tid"]: {} for t in topics}

    for i, day in enumerate(days, start=1):
        rows = con.execute(
            "SELECT id, text FROM documents WHERE day = ?", (day,)
        ).fetchall()
        if not rows:
            continue
        doc_ids = [r[0] for r in rows]
        texts = [r[1] for r in rows]
        day_docs_tokenized = {d: tokenize(t) for d, t in zip(doc_ids, texts)}

        bm25_stats.update(list(day_docs_tokenized.values()))
        day_index = build_day_index(day_docs_tokenized)

        doc_embeddings = embed_cache.get_or_embed(day, doc_ids, texts)
        emb_matrix = np.stack([doc_embeddings[d] for d in doc_ids])

        pending_memory_adds = []
        for topic in topics:
            results, mem_doc_ids = score_topic_day(
                topic,
                day_index,
                doc_embeddings,
                doc_ids,
                emb_matrix,
                bm25_stats,
                memory,
                embedder,
            )
            if results:
                results_by_topic[topic["tid"]][day] = [
                    qr.model_dump() for qr in results
                ]
            pending_memory_adds.append((topic["tid"], mem_doc_ids))

        for tid, mem_doc_ids in pending_memory_adds:
            if mem_doc_ids:
                mem_embs = np.stack([doc_embeddings[d] for d in mem_doc_ids])
                memory.add(tid, mem_doc_ids, mem_embs)

        if progress_every and i % progress_every == 0:
            print(f"day {i}/{len(days)} ({day})", flush=True)

    con.close()
    return [
        {"topic": tid, "extra": None, "results": results_by_topic[tid]}
        for tid in results_by_topic
    ]


def main():
    ap = argparse.ArgumentParser(description="Server-free run producer for eval")
    ap.add_argument("--topics", default="data/dev-topics.jsonl")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--stop-after-n-days", type=int, default=None)
    ap.add_argument("--runtag", default="offline")
    ap.add_argument("--out", default="offline.jsonl")
    args = ap.parse_args()

    topics = load_topics(args.topics)
    records = offline_run(
        topics, db_path=args.db, stop_after_n_days=args.stop_after_n_days
    )

    metadata = {
        "runtag": args.runtag,
        "description": RUN_DESCRIPTION,
        "run_type": "automatic",
        "models": [],
        "extern": "No external data used.",
        "extra": None,
    }
    with open(args.out, "w") as f:
        print(json.dumps(metadata), file=f)
        for rec in records:
            print(json.dumps(rec), file=f)
    print(f"wrote {args.out} ({len(records)} topics)")


if __name__ == "__main__":
    main()
