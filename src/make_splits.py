"""Build `data/processed/` splits from the QALD-9 originals and `results/endpoint_check.csv`.

Usage:  python -m src.make_splits
"""
from __future__ import annotations

import json

import pandas as pd

from .data import ROOT, SPLITS, load_split
from .sparql_utils import categorise, n_triples

CHECK = ROOT / "results" / "endpoint_check.csv"
OUT = ROOT / "data" / "processed"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    check = pd.read_csv(CHECK).set_index(["split", "id"])
    counts: dict = {}
    for split in SPLITS:
        recs = []
        for r in load_split(split):
            c = check.loc[(split, r["id"])]
            recs.append({**r, "category": categorise(r["query"]), "n_triples": n_triples(r["query"]),
                         "endpoint_status": c["status"], "endpoint_f1": float(c["f1"])})
        valid = [r for r in recs if r["endpoint_status"] == "identical"]
        for name, data in ((f"{split}_all", recs), (f"{split}_valid", valid)):
            with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in data)
        by_cat = lambda d: pd.Series([x["category"] for x in d]).value_counts().to_dict()
        counts[split] = {"all": len(recs), "valid": len(valid), "by_category_all": by_cat(recs),
                         "by_category_valid": by_cat(valid),
                         "by_status": pd.Series([x["endpoint_status"] for x in recs]).value_counts().to_dict()}
    (OUT / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps({k: (v["all"], v["valid"]) for k, v in counts.items()}))


if __name__ == "__main__":
    main()
