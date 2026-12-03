"""Loading of the original QALD-9 JSON files into flat records."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_ORIG = ROOT / "data" / "raw" / "qald9_original"
SPLITS = ("train", "test")


def load_split(split: str, raw_dir: Path = RAW_ORIG) -> list[dict[str, Any]]:
    """Return one flat record per QALD-9 question.

    Fields: id, split, question (English), languages, answertype, aggregation,
    onlydbo, hybrid, keywords, query (gold SPARQL), answers (raw SPARQL JSON result).
    """
    path = raw_dir / f"qald-9-{split}-multilingual.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for q in data["questions"]:
        en = next((x for x in q["question"] if x["language"] == "en"), None)
        records.append({
            "id": int(q["id"]),
            "split": split,
            "question": en["string"].strip() if en else "",
            "keywords": en.get("keywords", "") if en else "",
            "languages": sorted(x["language"] for x in q["question"]),
            "answertype": q["answertype"],
            "aggregation": bool(q["aggregation"]),
            "onlydbo": bool(q["onlydbo"]),
            "hybrid": bool(q["hybrid"]),
            "query": q["query"]["sparql"],
            "answers": q["answers"][0] if q["answers"] else {},
        })
    return records


def gold_answer_set(answers: dict[str, Any]) -> set[tuple[str, ...]] | bool | None:
    """Normalise a SPARQL-JSON result to a comparable form.

    ASK -> bool; SELECT -> set of value tuples (one per row); missing -> None.
    """
    if not answers:
        return None
    if "boolean" in answers:
        return bool(answers["boolean"])
    vars_ = answers["head"]["vars"]
    rows = answers["results"]["bindings"]
    return {tuple(_norm(r[v]["value"]) for v in vars_ if v in r) for r in rows}


def _norm(value: str) -> str:
    """Light value normalisation: trim, and canonicalise numerics (1.0 == 1)."""
    value = value.strip()
    try:
        f = float(value)
        return str(int(f)) if f == int(f) else repr(f)
    except (ValueError, OverflowError):
        return value
