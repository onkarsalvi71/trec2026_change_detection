import pathlib

import numpy as np

from ranker.config import CACHE_DIR, MEMORY_MAX_PER_TOPIC


class TopicMemory:
    """Per-topic memory of previously-reported docs' embeddings, used only
    for novelty scoring (never for retrieval — retrieval is always
    restricted to the current day's docs by the server)."""

    def __init__(self, dim: int, cache_dir: pathlib.Path = CACHE_DIR / "memory"):
        self.dim = dim
        self.cache_dir = cache_dir
        self._doc_ids: dict[str, list[str]] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def novelty(self, topic_id: str, doc_ids: list[str], embeddings: np.ndarray) -> np.ndarray:
        """1 - max cosine similarity to anything already in this topic's
        memory, clipped to [0, 1]. Empty memory -> novelty 1.0 for everyone."""
        mem_vecs = self._vectors.get(topic_id)
        if mem_vecs is None or len(mem_vecs) == 0:
            return np.ones(len(doc_ids), dtype=np.float32)
        sims = embeddings @ mem_vecs.T
        max_sims = sims.max(axis=1)
        return np.clip(1.0 - max_sims, 0.0, 1.0)

    def add(self, topic_id: str, doc_ids: list[str], embeddings: np.ndarray) -> None:
        """Merge newly-reported docs into memory, deduping by doc_id and
        applying a FIFO cap. Call once at end-of-day, after all of that
        day's gating decisions are final."""
        if not doc_ids:
            return
        existing_ids = self._doc_ids.setdefault(topic_id, [])
        existing_set = set(existing_ids)
        keep_idx = [i for i, d in enumerate(doc_ids) if d not in existing_set]
        if not keep_idx:
            return

        new_ids = [doc_ids[i] for i in keep_idx]
        new_vecs = embeddings[keep_idx]
        if topic_id in self._vectors:
            self._vectors[topic_id] = np.vstack([self._vectors[topic_id], new_vecs])
        else:
            self._vectors[topic_id] = new_vecs
        existing_ids.extend(new_ids)

        overflow = len(existing_ids) - MEMORY_MAX_PER_TOPIC
        if overflow > 0:
            self._doc_ids[topic_id] = existing_ids[overflow:]
            self._vectors[topic_id] = self._vectors[topic_id][overflow:]

    def save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for topic_id, vecs in self._vectors.items():
            np.savez(
                self.cache_dir / f"{topic_id}.npz",
                doc_ids=np.array(self._doc_ids[topic_id]),
                vectors=vecs,
            )

    @classmethod
    def load(cls, dim: int, cache_dir: pathlib.Path = CACHE_DIR / "memory") -> "TopicMemory":
        mem = cls(dim=dim, cache_dir=cache_dir)
        if not cache_dir.exists():
            return mem
        for path in cache_dir.glob("*.npz"):
            topic_id = path.stem
            data = np.load(path, allow_pickle=False)
            mem._doc_ids[topic_id] = data["doc_ids"].tolist()
            mem._vectors[topic_id] = data["vectors"]
        return mem
