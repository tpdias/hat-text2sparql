"""Run every QALD-9 gold query on the live DBpedia endpoint and compare with the stored gold answers.

Usage:  python -m src.endpoint_check            (writes results/endpoint_check.csv)

Status per question
  identical              live answer set == gold answer set
  partially_overlapping  non-empty intersection, sets differ
  disjoint               live result non-empty, but shares nothing with gold  (extra label; the brief had 4)
  empty                  query ran fine but returned no rows / ASK false-vs-true handled as identical|disjoint
  error                  query failed (timeout, HTTP error) after retries
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from tqdm import tqdm

from .data import ROOT, SPLITS, gold_answer_set, load_split
from .endpoint import EndpointError, SparqlClient, normalise_result
from .sparql_utils import categorise, n_triples

OUT = ROOT / "results" / "endpoint_check.csv"
FIELDS = ["id", "split", "question", "category", "answertype", "status", "gold_count",
          "live_count", "precision", "recall", "f1", "error"]


def compare(gold, live) -> tuple[str, float, float, float]:
    """Return (status, precision, recall, f1) of live vs gold."""
    if isinstance(gold, bool) or isinstance(live, bool):
        ok = gold == live
        return ("identical" if ok else "disjoint"), float(ok), float(ok), float(ok)
    if not live:
        return "empty", 0.0, 0.0, 0.0
    inter = len(gold & live)
    p, r = inter / len(live), inter / len(gold)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    if gold == live:
        return "identical", p, r, f1
    return ("partially_overlapping" if inter else "disjoint"), p, r, f1


def run(client: SparqlClient | None = None) -> list[dict]:
    client = client or SparqlClient(timeout=60, max_retries=3)
    rows: list[dict] = []
    records = [r for s in SPLITS for r in load_split(s)]
    for rec in tqdm(records, desc="gold queries"):
        gold = gold_answer_set(rec["answers"])
        row = {"id": rec["id"], "split": rec["split"], "question": rec["question"],
               "category": categorise(rec["query"]), "answertype": rec["answertype"],
               "gold_count": 1 if isinstance(gold, bool) else len(gold), "error": ""}
        try:
            live = normalise_result(client.query(rec["query"]))
            status, p, r, f1 = compare(gold, live)
            row.update(status=status, live_count=1 if isinstance(live, bool) else len(live),
                       precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4))
        except EndpointError as e:
            row.update(status="error", live_count=0, precision=0, recall=0, f1=0, error=str(e)[:200])
        rows.append(row)
    return rows


def main() -> None:
    client = SparqlClient(timeout=60, max_retries=3)
    rows = run(client)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows; {client.live_requests} live requests, {client.cache_hits} cache hits)")


if __name__ == "__main__":
    main()
