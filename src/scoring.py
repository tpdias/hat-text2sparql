"""Answer-level scoring shared by everyone (no network access here).

Answers are compared in their normalised form (see `src.data.gold_answer_set`):
ASK -> bool, SELECT -> set of value tuples (one tuple per result row).

Conventions (documented in docs/evaluation.md):
* ASK: score 1 if the predicted boolean equals the reference, else 0.
* SELECT: precision / recall / F1 over the answer sets.
  If the reference has a single column (true for every QALD-9 gold query) and the
  prediction has several (e.g. `SELECT ?uri ?label`), the predicted column with the
  best F1 is used, so extra columns are not penalised.
* An empty result, a query error, a missing prediction or a type mismatch
  (boolean vs set) scores 0.
"""
from __future__ import annotations

from typing import Iterable


def prf(ref: set, pred: set) -> tuple[float, float, float]:
    """Precision, recall, F1 of `pred` against `ref` (both sets)."""
    if not ref or not pred:
        return 0.0, 0.0, 0.0
    inter = len(ref & pred)
    p, r = inter / len(pred), inter / len(ref)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _columns(rows: set[tuple[str, ...]]) -> list[set[tuple[str]]]:
    width = max((len(t) for t in rows), default=0)
    return [{(t[i],) for t in rows if len(t) > i} for i in range(width)]


def score(ref, pred) -> tuple[float, float, float]:
    """Return (precision, recall, f1) of one prediction against its reference.

    `pred` may be None (missing prediction or query error).
    """
    if pred is None:
        return 0.0, 0.0, 0.0
    if isinstance(ref, bool) or isinstance(pred, bool):
        ok = isinstance(ref, bool) and isinstance(pred, bool) and ref == pred
        return float(ok), float(ok), float(ok)
    ref_width = max((len(t) for t in ref), default=1)
    pred_width = max((len(t) for t in pred), default=1)
    if ref_width == 1 and pred_width > 1:
        return max((prf(ref, col) for col in _columns(pred)), key=lambda x: x[2])
    return prf(ref, pred)


def aggregate(scores: Iterable[tuple[float, float, float]]) -> dict[str, float]:
    """Macro averages over questions.

    `qald_f1` is the QALD/GERBIL "macro F1": the harmonic mean of macro P and macro R.
    `mean_f1` is the plain mean of per-question F1 (stricter, often lower).
    """
    scores = list(scores)
    n = len(scores)
    if not n:
        return {"n": 0, "precision": 0.0, "recall": 0.0, "qald_f1": 0.0, "mean_f1": 0.0, "exact": 0.0}
    p = sum(s[0] for s in scores) / n
    r = sum(s[1] for s in scores) / n
    return {
        "n": n,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "qald_f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
        "mean_f1": round(sum(s[2] for s in scores) / n, 4),
        "exact": round(sum(s[2] == 1.0 for s in scores) / n, 4),
    }


# -- (de)serialisation of answers in the reference files ----------------------
def to_json(ans) -> bool | list[list[str]]:
    return ans if isinstance(ans, bool) else sorted(list(t) for t in ans)


def from_json(obj) -> bool | set[tuple[str, ...]]:
    return obj if isinstance(obj, bool) else {tuple(row) for row in obj}
