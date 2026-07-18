import argparse
import json

import numpy as np
from cdet_api.client import CDetClient, NoMoreDaysException
from cdet_api.types import DayResults, RunMetadata

from ranker.bm25 import GlobalBM25Stats, build_day_index, tokenize
from ranker.config import CACHE_DIR, CHECKPOINT_EVERY_N_DAYS
from ranker.embed_cache import EmbedCache
from ranker.embeddings import Embedder
from ranker.memory import TopicMemory
from ranker.scoring import score_topic_day

RUN_DESCRIPTION = (
    "Hybrid retrieval: BM25 (local per-day term frequency, global "
    "cumulative idf/avgdl across all days seen so far) + dense cosine "
    "similarity (model2vec potion-base-8M static embeddings), combined via "
    "reciprocal rank fusion. Per-question relevance gating on fixed "
    "BM25/cosine score thresholds (novelty-free); a per-topic novelty "
    "memory orders gate-passing questions but does not gate them. No LLM "
    "calls."
)


def load_topics(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser(description="Hybrid BM25+dense ranking client")
    ap.add_argument("topics", nargs="?", default="data/dev-topics.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--stop-after-n-days", type=int, default=None)
    ap.add_argument("--runtag", default="hybrid-v1")
    args = ap.parse_args()

    topics = load_topics(args.topics)

    run_def = RunMetadata(
        runtag=args.runtag,
        description=RUN_DESCRIPTION,
        run_type="automatic",
        models=[],
        extern="No external data used.",
    )

    client = CDetClient(base_url=args.base_url)
    token = client.start_run(api_key="abc123", metadata=run_def)

    embedder = Embedder()
    embed_cache = EmbedCache(embedder)
    # Fresh every run, deliberately not loaded from a checkpoint: start_run
    # always begins a new token at day 1 (no server-side resume), so a
    # restart naturally replays days 1..N and rebuilds identical state.
    # Loading a stale checkpoint here would double-count. embed_cache is
    # the only thing that legitimately persists across restarts, since it
    # saves real embedding compute rather than cheap-to-recompute stats.
    bm25_stats = GlobalBM25Stats()
    memory = TopicMemory(dim=embedder.dim)

    day_count = 0
    try:
        while True:
            docs = client.next_day(token)
            day_count += 1
            if args.stop_after_n_days and day_count > args.stop_after_n_days:
                break
            if not docs:
                continue

            day = docs[0].day
            doc_ids = [d.id for d in docs]
            texts = [d.text for d in docs]
            day_docs_tokenized = {d.id: tokenize(d.text) for d in docs}

            bm25_stats.update(list(day_docs_tokenized.values()))
            day_index = build_day_index(day_docs_tokenized)

            doc_embeddings = embed_cache.get_or_embed(day, doc_ids, texts)
            emb_matrix = np.stack([doc_embeddings[d] for d in doc_ids])

            pending_memory_adds: list[tuple[str, list[str]]] = []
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
                    client.retrieval(
                        token=token,
                        topic=topic["tid"],
                        retrieval_results=DayResults(results=results),
                    )
                pending_memory_adds.append((topic["tid"], mem_doc_ids))

            for tid, mem_doc_ids in pending_memory_adds:
                if mem_doc_ids:
                    mem_embs = np.stack([doc_embeddings[d] for d in mem_doc_ids])
                    memory.add(tid, mem_doc_ids, mem_embs)

            if day_count % CHECKPOINT_EVERY_N_DAYS == 0:
                bm25_stats.save(CACHE_DIR / "bm25_stats.json")
                memory.save()
                print(f"day {day_count} ({day}): checkpoint saved")

    except NoMoreDaysException:
        pass

    bm25_stats.save(CACHE_DIR / "bm25_stats.json")
    memory.save()

    output_filename = f"{args.runtag}.jsonl"
    client.finalize_run(token, output_filename=output_filename)
    print(f"run finalized -> {output_filename} ({day_count} days processed)")


if __name__ == "__main__":
    main()
