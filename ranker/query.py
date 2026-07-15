def build_bm25_query(topic: dict, question: dict) -> str:
    """Short, lexical query: BM25 is bag-of-words exact-match, so padding
    it with the full narrative would dilute term weights."""
    return f"{topic.get('label', '')} {question['question']}".strip()


def build_dense_query(topic: dict, question: dict) -> str:
    """Richer, contextual query: embedding similarity tolerates -- and
    benefits from -- extra context that would hurt BM25."""
    return f"{topic.get('narrative', '')} {question['question']}".strip()
