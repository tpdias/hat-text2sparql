"""Evaluate dev-split predictions (subset of usable train) without modifying shared src/evaluate.py.

Usage:
    python -m src.baseline.eval_dev results/predictions/baseline_zeroshot_dev.jsonl --name baseline_zeroshot_dev
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from ..build_reference import load_reference
from ..endpoint import SparqlClient
from ..evaluate import load_predictions, run_query, summarise, write
from ..scoring import from_json, score


def main() -> None:
    ap = argparse.ArgumentParser(description="Score dev predictions against matching usable train references.")
    ap.add_argument("predictions", type=Path, help="JSONL file with {id, query} per line")
    ap.add_argument("--name", help="run name (output folder under results/eval/)")
    args = ap.parse_args()

    preds = load_predictions(args.predictions)
    name = args.name or args.predictions.stem
    reference = [r for r in load_reference("train") if r["status"] == "usable" and r["id"] in preds]
    if not reference:
        raise SystemExit("No matching usable train reference records found for prediction IDs.")

    client = SparqlClient(timeout=60, max_retries=2)
    rows = []
    for ref in tqdm(reference, desc=f"evaluating dev ({len(reference)})"):
        pred = preds[ref["id"]]
        answers, error = run_query(client, pred.get("query"))
        p, r, f1 = score(from_json(ref["ref_answers"]), answers)
        if answers is not None and not isinstance(answers, bool) and not answers:
            error = "empty"
        rows.append({
            "id": ref["id"], "question": ref["question"], "category": ref["category"],
            "answertype": ref["answertype"], "stable_since_2016": ref["stable_since_2016"],
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "pred_count": 0 if answers is None else (1 if isinstance(answers, bool) else len(answers)),
            "ref_count": ref["ref_count"], "error": error,
            "pred_query": pred.get("query") or "", "ref_query": ref["ref_query"],
        })

    summary = summarise(rows, "dev", len(preds))
    out = write(rows, summary, name)
    a = summary["all_usable"]
    print(
        f"{name} [dev] n={a['n']}  P={a['precision']}  R={a['recall']}  "
        f"QALD-F1={a['qald_f1']}  mean-F1={a['mean_f1']}  exact={a['exact']}  "
        f"err={a['error_rate']}  empty={a['empty_rate']} -> {out}"
    )


if __name__ == "__main__":
    main()
