import numpy as np
from cdet_api.types import Hit, QuestionResults

from ranker.bm25 import DayIndex, GlobalBM25Stats, score_day_bm25, tokenize
from ranker.config import (
    MAX_DOCS_PER_QUESTION,
    MEMORY_TOPK_PER_QUESTION,
    NOVELTY_FLOOR,
    NOVELTY_TOP_K,
)
from ranker.embeddings import Embedder
from ranker.fusion import reciprocal_rank_fusion
from ranker.gating import QuestionSignal, is_high_confidence, rank_questions
from ranker.memory import TopicMemory
from ranker.query import build_bm25_query, build_dense_query


def score_topic_day(
    topic: dict,
    day_index: DayIndex,
    doc_embeddings: dict[str, np.ndarray],
    doc_ids: list[str],
    emb_matrix: np.ndarray,
    bm25_stats: GlobalBM25Stats,
    topic_memory: TopicMemory,
    embedder: Embedder,
) -> tuple[list[QuestionResults], list[str]]:
    """Score one topic against one day's docs. Returns (gate-passing
    QuestionResults ready to POST via client.retrieval, doc_ids to add to
    this topic's memory once the day's other topics/questions are also
    done -- see ranker.memory.TopicMemory.add for why the flush is
    end-of-day, not per-question)."""
    signals: dict[str, QuestionSignal] = {}
    bm25_by_qid: dict[str, dict[str, float]] = {}

    for question in topic["questions"]:
        qid = question["qid"]

        bm25_terms = tokenize(build_bm25_query(topic, question))
        bm25_scores = score_day_bm25(bm25_terms, day_index, bm25_stats)
        bm25_by_qid[qid] = bm25_scores

        dense_query_vec = embedder.embed_queries([build_dense_query(topic, question)])[0]
        dense_sims = emb_matrix @ dense_query_vec
        dense_scores = dict(zip(doc_ids, dense_sims.tolist()))

        top_dense_ids = sorted(dense_scores, key=lambda d: -dense_scores[d])[:NOVELTY_TOP_K]
        if top_dense_ids:
            top_embeds = np.stack([doc_embeddings[d] for d in top_dense_ids])
            novelty_scores = topic_memory.novelty(topic["tid"], top_dense_ids, top_embeds)
            novelty_factor = max(float(np.mean(novelty_scores)), NOVELTY_FLOOR)
        else:
            novelty_factor = 1.0

        signals[qid] = QuestionSignal(
            qid=qid,
            question_text=question["question"],
            bm25_scores=bm25_scores,
            dense_scores=dense_scores,
            novelty_factor=novelty_factor,
        )

    ranked = rank_questions(list(signals.values()))

    results: list[QuestionResults] = []
    memory_doc_ids: set[str] = set()

    for rank, sig in enumerate(ranked, start=1):
        bm25_ranking = sorted(sig.bm25_scores, key=lambda d: -sig.bm25_scores[d])
        dense_ranking = sorted(sig.dense_scores, key=lambda d: -sig.dense_scores[d])
        fused = reciprocal_rank_fusion([bm25_ranking, dense_ranking])
        top_fused = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:MAX_DOCS_PER_QUESTION]

        results.append(
            QuestionResults(
                qid=sig.qid,
                question_rank=rank,
                question_text=sig.question_text,
                doc_ranking=[Hit(doc_id=doc_id, score=score) for doc_id, score in top_fused],
            )
        )
        if is_high_confidence(sig):
            memory_doc_ids.update(doc_id for doc_id, _ in top_fused[:MEMORY_TOPK_PER_QUESTION])

    return results, list(memory_doc_ids)
