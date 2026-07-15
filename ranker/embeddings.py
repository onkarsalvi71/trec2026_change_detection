import numpy as np
from model2vec import StaticModel

from ranker.config import EMBED_MAX_CHARS, EMBED_MODEL_NAME


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class Embedder:
    """Wraps model2vec's StaticModel. Static embeddings are symmetric (no
    separate query/passage encoding like BGE's instruction-prefixed models),
    so embed_queries and embed_passages both call the same encode()."""

    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model = StaticModel.from_pretrained(model_name)

    @property
    def dim(self) -> int:
        return self.model.dim

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self.model.encode(texts), dtype=np.float32)
        return _normalize(vecs)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        truncated = [t[:EMBED_MAX_CHARS] for t in texts]
        vecs = np.asarray(self.model.encode(truncated), dtype=np.float32)
        return _normalize(vecs)
