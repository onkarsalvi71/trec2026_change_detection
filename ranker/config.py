import pathlib

# BM25
BM25_K1 = 1.5
BM25_B = 0.75

# Reciprocal rank fusion
RRF_K = 60

# Gating thresholds -- calibrated via a full offline gate-frontier sweep
# over all 1093 days against dev-topics-all-docs.jsonl (see
# docs/recall-diagnosis.md). Gate is now novelty-free (see gating.gate_score),
# which is what makes these thresholds meaningful -- with novelty in the
# gate, v1 sat at 1.1% recall regardless of thresholds.
#   dense (0.55): the recall workhorse. NEVER raise it -- most gold cells
#     sit in a narrow 0.55-0.60 cosine band, so 0.60 collapses recall
#     (54.6% -> 22.0%). 0.55 is the floor of the useful range.
#   bm25 (24.0): the volume knob. 24/0.55 => 69.5% doc recall at 28%
#     report volume (balanced primary). 18/0.55 => 85.1% at 44% (a
#     recall-heavy alternative -- see the diagnosis's hedge note; swap in
#     for a second submission if TREC allows multiple runs).
BM25_SCORE_GATE = 24.0
DENSE_COS_GATE = 0.55
RELEVANCE_GATE_THRESHOLD = 1.0

# Novelty / topic memory
# NOTE: novelty no longer affects the report/no-report decision (see
# docs/recall-diagnosis.md -- as a gate multiplier it caused v1's 1.1%
# recall collapse). It now feeds only relevance_score, which orders
# already-gate-passing questions (gating.relevance_score). These constants
# therefore affect question *ordering*, not coverage. Left in place pending
# a proper measurement of question-ranking quality.
NOVELTY_TOP_K = 3
NOVELTY_FLOOR = 0.3
MEMORY_TOPK_PER_QUESTION = 10
MEMORY_MAX_PER_TOPIC = 2000

# Embedding
# Measured on this machine: fastembed/BAAI-bge-small-en-v1.5 (ONNX transformer)
# ran ~2.2 docs/sec on real article-length text -- ~5 days of compute for the
# full 1M-doc corpus, not viable in the time budget. model2vec's static
# embeddings (pure numpy, no transformer inference) measured ~2900 docs/sec
# on the same data (~6 minutes for the full corpus), at some cost in
# semantic sharpness -- an acceptable tradeoff here.
EMBED_MODEL_NAME = "minishlab/potion-base-8M"
EMBED_DIM = 256
EMBED_MAX_CHARS = 2000

# Output
MAX_DOCS_PER_QUESTION = 100

# Caching / checkpointing
CACHE_DIR = pathlib.Path(".ranker_cache")
CHECKPOINT_EVERY_N_DAYS = 50
