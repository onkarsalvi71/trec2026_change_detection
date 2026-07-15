from dataclasses import dataclass

from ranker.config import BM25_SCORE_GATE, DENSE_COS_GATE, RELEVANCE_GATE_THRESHOLD


@dataclass
class QuestionSignal:
    qid: str
    question_text: str
    bm25_scores: dict[str, float]  # doc_id -> score, nonzero entries only
    dense_scores: dict[str, float]  # doc_id -> cosine sim, covers full day
    novelty_factor: float  # see ranker.memory; 1.0 if nothing to compare against


def relevance_score(sig: QuestionSignal) -> float:
    """OR (not AND/average) between modalities -- a strong hit on either
    axis alone justifies reporting; a weak match on one shouldn't be
    diluted by the other."""
    bm25_top = max(sig.bm25_scores.values(), default=0.0)
    dense_top = max(sig.dense_scores.values(), default=0.0)
    base = max(bm25_top / BM25_SCORE_GATE, dense_top / DENSE_COS_GATE)
    return base * sig.novelty_factor


def passes_gate(sig: QuestionSignal) -> bool:
    return relevance_score(sig) >= RELEVANCE_GATE_THRESHOLD


def is_high_confidence(sig: QuestionSignal) -> bool:
    """Both signals independently clear their gate -- stricter than
    passes_gate's OR. Used to decide what gets written into topic memory
    (see ranker.memory), not what gets reported: reporting stays
    recall-friendly (OR), but memory has a lasting suppressive effect on
    future novelty scoring, so it needs to be more conservative. Dense
    similarity separates background/generic mentions from genuinely
    on-topic days much more cleanly than BM25 does (BM25 alone scores
    high on routine entity mentions, e.g. "Who is Emmanuel Macron?" on a
    day with no election news) -- requiring both prevents that BM25-only
    noise from ever entering memory and permanently deflating novelty for
    later, actually-relevant days asking the same kind of question."""
    bm25_top = max(sig.bm25_scores.values(), default=0.0)
    dense_top = max(sig.dense_scores.values(), default=0.0)
    return bm25_top >= BM25_SCORE_GATE and dense_top >= DENSE_COS_GATE


def rank_questions(signals: list[QuestionSignal]) -> list[QuestionSignal]:
    """Gate-passing questions only, ranked by relevance (descending),
    deterministic tie-break on dense top score then qid."""
    passing = [s for s in signals if passes_gate(s)]
    passing.sort(
        key=lambda s: (
            -relevance_score(s),
            -max(s.dense_scores.values(), default=0.0),
            s.qid,
        )
    )
    return passing
