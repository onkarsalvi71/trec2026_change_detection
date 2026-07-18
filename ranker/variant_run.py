"""Produce a run with config overrides, for diagnosis/calibration sweeps.

Patches module attributes (ranker.gating / ranker.scoring read their
thresholds as module globals at call time) before driving the same
offline_run loop, so the committed defaults in ranker/config.py stay
untouched while we measure alternatives with ranker/eval.py.

Examples:
  # disable novelty suppression (floor=1.0 forces novelty_factor to 1.0)
  python -m ranker.variant_run --novelty-floor 1.0 --out varA.jsonl
  # lower gates
  python -m ranker.variant_run --bm25-gate 12 --dense-gate 0.5 --out varB.jsonl
  # report everything (retrieval-ceiling diagnosis: is the relevant doc
  # even in our top-100 when gating is out of the picture?)
  python -m ranker.variant_run --always-report --out varD.jsonl
"""

import argparse
import json

import ranker.gating as gating
import ranker.scoring as scoring
from ranker.offline_run import offline_run
from ranker.run import load_topics


def main():
    ap = argparse.ArgumentParser(description="Run with config overrides for sweeps")
    ap.add_argument("--topics", default="data/dev-topics.jsonl")
    ap.add_argument("--db", default="docs.db")
    ap.add_argument("--stop-after-n-days", type=int, default=None)
    ap.add_argument("--novelty-floor", type=float, default=None,
                    help="override NOVELTY_FLOOR; 1.0 disables novelty suppression")
    ap.add_argument("--bm25-gate", type=float, default=None)
    ap.add_argument("--dense-gate", type=float, default=None)
    ap.add_argument("--always-report", action="store_true",
                    help="gate always passes (retrieval-ceiling diagnosis)")
    ap.add_argument("--runtag", default="variant")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    overrides = {}
    if args.novelty_floor is not None:
        scoring.NOVELTY_FLOOR = args.novelty_floor
        overrides["NOVELTY_FLOOR"] = args.novelty_floor
    if args.bm25_gate is not None:
        gating.BM25_SCORE_GATE = args.bm25_gate
        overrides["BM25_SCORE_GATE"] = args.bm25_gate
    if args.dense_gate is not None:
        gating.DENSE_COS_GATE = args.dense_gate
        overrides["DENSE_COS_GATE"] = args.dense_gate
    if args.always_report:
        gating.RELEVANCE_GATE_THRESHOLD = -1e9
        overrides["RELEVANCE_GATE_THRESHOLD"] = -1e9
    print(f"overrides: {overrides}")

    topics = load_topics(args.topics)
    records = offline_run(
        topics, db_path=args.db, stop_after_n_days=args.stop_after_n_days
    )

    metadata = {
        "runtag": args.runtag,
        "description": f"variant run, overrides={overrides}",
        "run_type": "automatic",
        "models": [],
        "extern": "No external data used.",
        "extra": None,
    }
    with open(args.out, "w") as f:
        print(json.dumps(metadata), file=f)
        for rec in records:
            print(json.dumps(rec), file=f)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
