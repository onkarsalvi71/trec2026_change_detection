import json
import math
import pathlib
import re
from collections import Counter
from dataclasses import dataclass, field

from ranker.config import BM25_B, BM25_K1

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class GlobalBM25Stats:
    """Cumulative corpus statistics carried across days.

    Term frequency and document length stay local to each day (see
    score_day_bm25); only document frequency / doc count / total length
    accumulate globally, so IDF/avgdl reflect all days seen so far.
    """

    n_docs: int = 0
    doc_freq: dict[str, int] = field(default_factory=dict)
    total_doc_len: int = 0

    @property
    def avgdl(self) -> float:
        return self.total_doc_len / self.n_docs if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

    def update(self, day_token_lists: list[list[str]]) -> None:
        for tokens in day_token_lists:
            self.n_docs += 1
            self.total_doc_len += len(tokens)
            for term in set(tokens):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "n_docs": self.n_docs,
                    "doc_freq": self.doc_freq,
                    "total_doc_len": self.total_doc_len,
                }
            )
        )

    @classmethod
    def load(cls, path: pathlib.Path) -> "GlobalBM25Stats":
        data = json.loads(path.read_text())
        return cls(
            n_docs=data["n_docs"],
            doc_freq=data["doc_freq"],
            total_doc_len=data["total_doc_len"],
        )


@dataclass
class DayIndex:
    """Inverted index over one day's tokenized docs: term -> {doc_id: tf}.
    Built once per day (see build_day_index) and reused across every
    question/topic scored against that day, instead of rebuilding term
    frequencies per query -- with ~10-30 questions/day this redundant
    rebuild was the dominant cost of a full run."""

    postings: dict[str, dict[str, int]]
    doc_lens: dict[str, int]


def build_day_index(day_docs_tokenized: dict[str, list[str]]) -> DayIndex:
    postings: dict[str, dict[str, int]] = {}
    doc_lens: dict[str, int] = {}
    for doc_id, tokens in day_docs_tokenized.items():
        doc_lens[doc_id] = len(tokens)
        for term, tf in Counter(tokens).items():
            postings.setdefault(term, {})[doc_id] = tf
    return DayIndex(postings=postings, doc_lens=doc_lens)


def score_day_bm25(
    query_terms: list[str],
    day_index: DayIndex,
    stats: GlobalBM25Stats,
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> dict[str, float]:
    """BM25 score per doc_id using this day's local term frequencies and
    doc lengths, but the corpus-wide (global) idf/avgdl in `stats`. Only
    touches docs that actually contain at least one query term (via the
    inverted index), and skips near-universal terms whose idf has already
    washed out to ~0 -- both matter a lot in practice, since stopword
    postings lists are close to the full day."""
    avgdl = stats.avgdl or 1.0
    scores: dict[str, float] = {}
    for term in set(query_terms):
        idf = stats.idf(term)
        if idf <= 0:
            continue
        postings = day_index.postings.get(term)
        if not postings:
            continue
        for doc_id, tf in postings.items():
            dl = day_index.doc_lens[doc_id]
            contrib = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
            scores[doc_id] = scores.get(doc_id, 0.0) + contrib
    return scores
