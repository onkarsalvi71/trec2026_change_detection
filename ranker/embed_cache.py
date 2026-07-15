import pathlib

import numpy as np

from ranker.config import CACHE_DIR
from ranker.embeddings import Embedder


class EmbedCache:
    """Per-day on-disk cache of passage embeddings. A given day's doc set
    is deterministic (fixed by docs.db), so a re-run after a crash can skip
    re-embedding any day already processed in a prior attempt."""

    def __init__(self, embedder: Embedder, cache_dir: pathlib.Path = CACHE_DIR / "emb"):
        self.embedder = embedder
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_or_embed(self, day: str, doc_ids: list[str], texts: list[str]) -> dict[str, np.ndarray]:
        path = self.cache_dir / f"{day}.npz"
        if path.exists():
            data = np.load(path, allow_pickle=False)
            return dict(zip(data["doc_ids"].tolist(), data["vectors"]))

        vectors = self.embedder.embed_passages(texts)
        np.savez(path, doc_ids=np.array(doc_ids), vectors=vectors)
        return dict(zip(doc_ids, vectors))
