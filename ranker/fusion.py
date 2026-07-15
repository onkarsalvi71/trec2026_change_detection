from ranker.config import RRF_K


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = RRF_K,
) -> dict[str, float]:
    """Combine multiple already-sorted (best-first) doc_id rankings into a
    single fused score: sum(1 / (k + rank)) across the rankings a doc
    appears in (1-indexed rank). A doc missing from a ranking simply gets
    no contribution from it."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores
