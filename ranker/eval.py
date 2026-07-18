"""Proxy evaluation of a produced run file against dev-topics-all-docs.jsonl.

Ground truth here is the `rel_docs` uncovered during topic development --
binary (not the real 0/1/5/10 graded scale) and incomplete (not exhaustive
judgments). So:
  - recall of known-relevant docs is meaningful (a fair, if lower-bound,
    relative measure) -- the headline signal;
  - AP/nDCG absolute values are deflated by unjudged docs counted as
    non-relevant -- use for RELATIVE comparison between runs only;
  - "correctly staying silent on irrelevant days" is largely unmeasurable
    (absence from the known set != irrelevant) -- proxied only by report
    volume, as a guard that a recall gain isn't just "report everything."

The ranker never reads rel_docs (see query.py/scoring.py), so scoring
against them is leakage-free.
"""

import argparse
import json
import math
import sqlite3
from collections import defaultdict

DEFAULT_TOPICS = "data/dev-topics-all-docs.jsonl"
DEFAULT_DB = "docs.db"
DEFAULT_K = 100
SECONDARY_K = 20

CAVEATS = (
    "Ground truth is binary + incomplete (dev-development rel_docs, not\n"
    "  exhaustive graded judgments). Recall is a fair relative/lower-bound\n"
    "  measure; AP/nDCG absolute values are deflated -- compare runs, don't\n"
    "  read them as absolute quality; over-reporting is only proxied by volume."
)


def build_gold(topics_path: str, db_path: str):
    """Parse rel_docs per (tid, qid) and resolve each to the day/seq_day it
    appears on via docs.db. Returns:
      gold: {(tid, qid): [(doc_id, day, seq_day), ...]}
      gold_by_cell: {(tid, qid, day): set(doc_ids)}
      topic_qids: {tid: [qid, ...]}
      missing: [(tid, qid, doc_id), ...]  rel_docs not found in docs.db
    """
    with open(topics_path) as f:
        topics = [json.loads(line) for line in f]

    # Collect every rel_doc id up front for a single DB round-trip.
    all_doc_ids: set[str] = set()
    for topic in topics:
        for q in topic["questions"]:
            all_doc_ids.update(q.get("rel_docs", []))

    con = sqlite3.connect(db_path)
    day_of: dict[str, str] = {}
    seq_of: dict[str, int] = {}
    ids = list(all_doc_ids)
    for start in range(0, len(ids), 500):
        chunk = ids[start : start + 500]
        placeholders = ",".join("?" * len(chunk))
        rows = con.execute(
            f"SELECT d.id, d.day, days.seq_day FROM documents d "
            f"JOIN days ON d.day = days.day WHERE d.id IN ({placeholders})",
            chunk,
        ).fetchall()
        for doc_id, day, seq_day in rows:
            day_of[doc_id] = day
            seq_of[doc_id] = seq_day
    con.close()

    gold: dict[tuple, list] = {}
    gold_by_cell: dict[tuple, set] = defaultdict(set)
    topic_qids: dict[str, list] = {}
    missing: list = []

    for topic in topics:
        tid = topic["tid"]
        topic_qids[tid] = [q["qid"] for q in topic["questions"]]
        for q in topic["questions"]:
            qid = q["qid"]
            entries = []
            for doc_id in q.get("rel_docs", []):
                if doc_id not in day_of:
                    missing.append((tid, qid, doc_id))
                    continue
                day = day_of[doc_id]
                entries.append((doc_id, day, seq_of[doc_id]))
                gold_by_cell[(tid, qid, day)].add(doc_id)
            gold[(tid, qid)] = entries

    return gold, dict(gold_by_cell), topic_qids, missing


def parse_run(path: str):
    """Parse a run JSONL. Returns:
      run: {(tid, qid, day): [doc_id, ...]}  ranked order
      reported_qid_day: set((tid, qid, day))
      reported_topic_day: set((tid, day))
      total_docs: int
    Handles both the bare-list day value that finalize_run writes and a
    DayResults-wrapped ({"results": [...]}) value, for robustness.
    """
    run: dict[tuple, list] = {}
    reported_qid_day: set = set()
    reported_topic_day: set = set()
    total_docs = 0

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or "topic" not in rec:
                continue  # metadata line, error record, etc.
            tid = rec["topic"]
            for day, day_val in (rec.get("results") or {}).items():
                qresults = day_val["results"] if isinstance(day_val, dict) else day_val
                reported_topic_day.add((tid, day))
                for qr in qresults:
                    qid = qr["qid"]
                    doc_ids = [h["doc_id"] for h in qr.get("doc_ranking", [])]
                    run[(tid, qid, day)] = doc_ids
                    reported_qid_day.add((tid, qid, day))
                    total_docs += len(doc_ids)

    return run, reported_qid_day, reported_topic_day, total_docs


def _ap_at_k(ranked: list, relset: set, k: int) -> float:
    if not relset:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relset:
            hits += 1
            precision_sum += hits / i
    return precision_sum / len(relset)


def _ndcg_at_k(ranked: list, relset: set, k: int) -> float:
    if not relset:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, doc_id in enumerate(ranked[:k], start=1)
        if doc_id in relset
    )
    ideal_n = min(len(relset), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


def evaluate(run, gold, gold_by_cell, topic_qids, k=DEFAULT_K, max_days=None):
    """Compute proxy metrics. If max_days is set, only rel_docs whose
    seq_day < max_days are counted (for fair evaluation of a run that was
    stopped after N days)."""
    reported_qid_day = {(t, q, d) for (t, q, d) in run}

    # --- per (tid, qid) doc recall + miss classification ---
    per_qid = {}  # (tid, qid) -> dict(hits, total, gating_miss, ranking_miss, recall)
    for (tid, qid), entries in gold.items():
        hits = gating_miss = ranking_miss = 0
        total = 0
        for doc_id, day, seq_day in entries:
            if max_days is not None and seq_day >= max_days:
                continue
            total += 1
            ranked = run.get((tid, qid, day))
            if ranked is None:
                gating_miss += 1
            elif doc_id in ranked[:k]:
                hits += 1
            else:
                ranking_miss += 1
        per_qid[(tid, qid)] = {
            "hits": hits,
            "total": total,
            "gating_miss": gating_miss,
            "ranking_miss": ranking_miss,
            "recall": hits / total if total else float("nan"),
        }

    # --- per (tid, qid, day) cell AP/nDCG (gold cells only) ---
    ap_by_topic = defaultdict(list)
    ndcg_by_topic = defaultdict(list)
    cell_reported = 0
    cell_total = 0
    for (tid, qid, day), relset in gold_by_cell.items():
        if max_days is not None:
            # seq_day of the cell == seq_day of any doc in it; look one up.
            any_doc = next(iter(relset))
            seq = next(s for (d, dy, s) in gold[(tid, qid)] if d == any_doc)
            if seq >= max_days:
                continue
        cell_total += 1
        ranked = run.get((tid, qid, day), [])
        if (tid, qid, day) in reported_qid_day:
            cell_reported += 1
        ap_by_topic[tid].append(_ap_at_k(ranked, relset, k))
        ndcg_by_topic[tid].append(_ndcg_at_k(ranked, relset, k))

    # --- aggregate ---
    topics = sorted(topic_qids)
    per_topic = {}
    for tid in topics:
        qids = [(tid, q) for q in topic_qids[tid] if (tid, q) in per_qid]
        t_hits = sum(per_qid[key]["hits"] for key in qids)
        t_total = sum(per_qid[key]["total"] for key in qids)
        t_gate = sum(per_qid[key]["gating_miss"] for key in qids)
        t_rank = sum(per_qid[key]["ranking_miss"] for key in qids)
        recalls = [per_qid[key]["recall"] for key in qids if per_qid[key]["total"]]
        aps = ap_by_topic.get(tid, [])
        ndcgs = ndcg_by_topic.get(tid, [])
        per_topic[tid] = {
            "hits": t_hits,
            "total": t_total,
            "recall_micro": t_hits / t_total if t_total else float("nan"),
            "recall_macro": sum(recalls) / len(recalls) if recalls else float("nan"),
            "gating_miss": t_gate,
            "ranking_miss": t_rank,
            "ap": sum(aps) / len(aps) if aps else float("nan"),
            "ndcg": sum(ndcgs) / len(ndcgs) if ndcgs else float("nan"),
        }

    total_hits = sum(per_topic[t]["hits"] for t in topics)
    total_gold = sum(per_topic[t]["total"] for t in topics)
    total_gate = sum(per_topic[t]["gating_miss"] for t in topics)
    total_rank = sum(per_topic[t]["ranking_miss"] for t in topics)
    topic_recalls = [per_topic[t]["recall_micro"] for t in topics if per_topic[t]["total"]]
    all_aps = [ap for tid in topics for ap in ap_by_topic.get(tid, [])]
    all_ndcgs = [n for tid in topics for n in ndcg_by_topic.get(tid, [])]

    return {
        "k": k,
        "max_days": max_days,
        "overall": {
            "recall_micro": total_hits / total_gold if total_gold else float("nan"),
            "recall_macro_topic": sum(topic_recalls) / len(topic_recalls)
            if topic_recalls
            else float("nan"),
            "hits": total_hits,
            "total_gold_docs": total_gold,
            "gating_miss": total_gate,
            "ranking_miss": total_rank,
            "ap": sum(all_aps) / len(all_aps) if all_aps else float("nan"),
            "ndcg": sum(all_ndcgs) / len(all_ndcgs) if all_ndcgs else float("nan"),
            "question_recall": cell_reported / cell_total if cell_total else float("nan"),
            "gold_cells": cell_total,
            "gold_cells_reported": cell_reported,
        },
        "per_topic": per_topic,
        "per_qid": per_qid,
    }


def add_volume(metrics, reported_qid_day, reported_topic_day, total_docs):
    metrics["volume"] = {
        "reported_topic_days": len(reported_topic_day),
        "reported_qid_days": len(reported_qid_day),
        "total_docs_returned": total_docs,
    }
    return metrics


def _fmt(x, pct=False):
    if isinstance(x, float) and math.isnan(x):
        return "  -  "
    if pct:
        return f"{x * 100:5.1f}%"
    return f"{x:.4f}"


def format_report(metrics, run_path):
    o = metrics["overall"]
    lines = []
    lines.append(f"=== eval: {run_path}  (recall@{metrics['k']}"
                 + (f", first {metrics['max_days']} days" if metrics["max_days"] else "")
                 + ") ===")
    lines.append("")
    lines.append(f"DOC RECALL (headline): {o['hits']}/{o['total_gold_docs']} "
                 f"= {_fmt(o['recall_micro'], pct=True)} micro, "
                 f"{_fmt(o['recall_macro_topic'], pct=True)} macro-over-topics")
    lines.append(f"MISSES: {o['gating_miss']} gating (day/qid never reported), "
                 f"{o['ranking_miss']} ranking (reported but doc not in top-{metrics['k']})")
    lines.append(f"QUESTION RECALL: {o['gold_cells_reported']}/{o['gold_cells']} "
                 f"gold (tid,qid,day) cells reported "
                 f"= {_fmt(o['question_recall'], pct=True)}")
    lines.append(f"AP@{metrics['k']}={_fmt(o['ap'])}  nDCG@{metrics['k']}={_fmt(o['ndcg'])}  "
                 "(relative-comparison only)")
    if "volume" in metrics:
        v = metrics["volume"]
        lines.append(f"VOLUME: {v['reported_topic_days']} topic-days, "
                     f"{v['reported_qid_days']} qid-days reported, "
                     f"{v['total_docs_returned']} docs returned "
                     f"(vs {o['gold_cells']} gold cells)")
    lines.append("")
    lines.append(f"{'topic':<14}{'recall':>9}{'gate':>6}{'rank':>6}{'AP':>8}{'nDCG':>8}")
    for tid, pt in metrics["per_topic"].items():
        lines.append(f"{tid:<14}{pt['hits']:>4}/{pt['total']:<4}"
                     f"{pt['gating_miss']:>6}{pt['ranking_miss']:>6}"
                     f"{_fmt(pt['ap']):>8}{_fmt(pt['ndcg']):>8}")
    lines.append("")
    lines.append("CAVEATS: " + CAVEATS)
    return "\n".join(lines)


def compare_report(ma, mb, path_a, path_b):
    oa, ob = ma["overall"], mb["overall"]

    def delta(a, b):
        if math.isnan(a) or math.isnan(b):
            return "  -  "
        d = b - a
        return f"{d * 100:+5.1f}%" if abs(d) < 1 else f"{d:+.4f}"

    lines = []
    lines.append(f"=== compare (recall@{ma['k']}) ===")
    lines.append(f"  A = {path_a}")
    lines.append(f"  B = {path_b}")
    lines.append("")
    lines.append(f"{'metric':<24}{'A':>12}{'B':>12}{'B-A':>10}")
    rows = [
        ("doc recall (micro)", oa["recall_micro"], ob["recall_micro"], True),
        ("doc recall (macro)", oa["recall_macro_topic"], ob["recall_macro_topic"], True),
        ("question recall", oa["question_recall"], ob["question_recall"], True),
        ("AP", oa["ap"], ob["ap"], False),
        ("nDCG", oa["ndcg"], ob["ndcg"], False),
    ]
    for name, a, b, pct in rows:
        lines.append(f"{name:<24}{_fmt(a, pct):>12}{_fmt(b, pct):>12}{delta(a, b):>10}")
    lines.append(f"{'gating misses':<24}{oa['gating_miss']:>12}{ob['gating_miss']:>12}"
                 f"{ob['gating_miss'] - oa['gating_miss']:>+10}")
    lines.append(f"{'ranking misses':<24}{oa['ranking_miss']:>12}{ob['ranking_miss']:>12}"
                 f"{ob['ranking_miss'] - oa['ranking_miss']:>+10}")
    if "volume" in ma and "volume" in mb:
        va, vb = ma["volume"], mb["volume"]
        lines.append(f"{'qid-days reported':<24}{va['reported_qid_days']:>12}"
                     f"{vb['reported_qid_days']:>12}"
                     f"{vb['reported_qid_days'] - va['reported_qid_days']:>+10}")
        lines.append(f"{'docs returned':<24}{va['total_docs_returned']:>12}"
                     f"{vb['total_docs_returned']:>12}"
                     f"{vb['total_docs_returned'] - va['total_docs_returned']:>+10}")
    lines.append("")
    lines.append("CAVEATS: " + CAVEATS)
    return "\n".join(lines)


def _run_metrics(run_path, topics, db, k, max_days):
    gold, gold_by_cell, topic_qids, missing = build_gold(topics, db)
    run, rqd, rtd, total_docs = parse_run(run_path)
    metrics = evaluate(run, gold, gold_by_cell, topic_qids, k=k, max_days=max_days)
    add_volume(metrics, rqd, rtd, total_docs)
    return metrics, missing


def main():
    ap = argparse.ArgumentParser(description="Evaluate a run file against known rel_docs")
    ap.add_argument("run", help="run JSONL to evaluate")
    ap.add_argument("--compare", metavar="RUN_B", help="second run for side-by-side deltas")
    ap.add_argument("--topics", default=DEFAULT_TOPICS)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--max-days", type=int, default=None,
                    help="only score rel_docs within the first N collection days")
    ap.add_argument("--json", help="also dump metrics JSON to this path")
    args = ap.parse_args()

    metrics, missing = _run_metrics(args.run, args.topics, args.db, args.k, args.max_days)
    if missing:
        print(f"[warn] {len(missing)} rel_docs not found in {args.db}, excluded from gold")

    if args.compare:
        metrics_b, _ = _run_metrics(args.compare, args.topics, args.db, args.k, args.max_days)
        print(compare_report(metrics, metrics_b, args.run, args.compare))
    else:
        print(format_report(metrics, args.run))

    if args.json:
        with open(args.json, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
