"""Score predicted SPARQL queries against the frozen reference answers.

Usage:
    python -m src.evaluate PREDICTIONS.jsonl --name baseline_zeroshot [--split test]
    python -m src.evaluate --gold-check [--split test]     # sanity check: must give F1 = 1.0

PREDICTIONS.jsonl: one JSON object per line, {"id": 99, "query": "SELECT ..."}.
`query` may be null/empty when the system produced nothing (scores 0).
Extra fields are kept in the per-question output (e.g. "raw_output", "latency").

Every predicted query is run on the live endpoint (disk-cached in results/cache/) and
compared with data/reference/{split}.jsonl (built by `python -m src.build_reference`).
Only questions with status `usable` are scored; see docs/evaluation.md.

Writes results/eval/<name>/{split}_per_question.csv and {split}_summary.{json,md}.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tqdm import tqdm

from .build_reference import load_reference
from .data import ROOT
from .endpoint import EndpointError, SparqlClient, normalise_result
from .scoring import aggregate, from_json, score

EVAL_DIR = ROOT / "results" / "eval"


def load_predictions(path: Path) -> dict[int, dict]:
    preds = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            preds[int(p["id"])] = p
    return preds


def run_query(client: SparqlClient, query: str | None):
    """Return (answers or None, error message)."""
    if not query or not query.strip():
        return None, "no_query"
    try:
        return normalise_result(client.query(query)), ""
    except EndpointError as e:
        return None, str(e)[:200]


def evaluate(preds: dict[int, dict], split: str = "test",
             client: SparqlClient | None = None) -> tuple[list[dict], dict]:
    client = client or SparqlClient(timeout=60, max_retries=2)
    reference = [r for r in load_reference(split) if r["status"] == "usable"]
    if not reference:
        raise SystemExit(f"no reference for split {split!r}: run `python -m src.build_reference` first")
    rows = []
    for ref in tqdm(reference, desc=f"evaluating {split}"):
        pred = preds.get(ref["id"], {})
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
    return rows, summarise(rows, split, len(preds))


def summarise(rows: list[dict], split: str, n_predictions: int) -> dict:
    def agg(sub):
        out = aggregate((r["precision"], r["recall"], r["f1"]) for r in sub)
        out["error_rate"] = round(sum(r["error"] not in ("", "empty") for r in sub) / len(sub), 4) if sub else 0.0
        out["empty_rate"] = round(sum(r["error"] == "empty" for r in sub) / len(sub), 4) if sub else 0.0
        return out

    by = lambda key: {v: agg([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    return {
        "split": split,
        "n_predictions": n_predictions,
        "all_usable": agg(rows),
        "stable_since_2016": agg([r for r in rows if r["stable_since_2016"]]),
        "by_category": by("category"),
        "by_answertype": by("answertype"),
    }


def to_markdown(summary: dict, name: str) -> str:
    cols = ["n", "precision", "recall", "qald_f1", "mean_f1", "exact", "error_rate", "empty_rate"]

    def table(title: str, groups: dict[str, dict]) -> list[str]:
        lines = [f"### {title}", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        lines += [f"| {g} | " + " | ".join(str(m[c]) for c in cols) + " |" for g, m in groups.items()]
        return lines + [""]

    lines = [f"# Evaluation: {name} ({summary['split']})", ""]
    lines += table("Overall", {"all usable": summary["all_usable"],
                               "stable since 2016": summary["stable_since_2016"]})
    lines += table("By category", summary["by_category"])
    lines += table("By answer type", summary["by_answertype"])
    return "\n".join(lines)


def write(rows: list[dict], summary: dict, name: str) -> Path:
    out = EVAL_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    split = summary["split"]
    with (out / f"{split}_per_question.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"{split}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / f"{split}_summary.md").write_text(to_markdown(summary, name) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score predicted SPARQL queries against the frozen reference.")
    ap.add_argument("predictions", nargs="?", help="JSONL file with {id, query} per line")
    ap.add_argument("--name", help="run name (output folder under results/eval/)")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--gold-check", action="store_true",
                    help="use the reference queries as predictions (sanity check: F1 must be 1.0)")
    args = ap.parse_args()
    if args.gold_check:
        preds = {r["id"]: {"id": r["id"], "query": r["ref_query"]} for r in load_reference(args.split)}
        name = args.name or "gold_check"
    elif args.predictions:
        preds, name = load_predictions(Path(args.predictions)), args.name or Path(args.predictions).stem
    else:
        ap.error("give a predictions file or --gold-check")
    rows, summary = evaluate(preds, args.split)
    out = write(rows, summary, name)
    a = summary["all_usable"]
    print(f"{name} [{args.split}] n={a['n']}  P={a['precision']}  R={a['recall']}  "
          f"QALD-F1={a['qald_f1']}  mean-F1={a['mean_f1']}  exact={a['exact']}  -> {out}")


if __name__ == "__main__":
    main()
