"""Build the frozen reference answers (our evaluation ground truth).

Usage:
    python -m src.build_reference            # build / update data/reference/{train,test}.jsonl
    python -m src.build_reference --refresh  # re-query every question (new snapshot)

Why: the QALD-9 gold answers come from DBpedia 2016-10 and only ~26 % still match
the live endpoint (docs/endpoint_check.md). So the reference answer of a question
is what its (gold or manually fixed) query returns on the live endpoint, stored
once with its retrieval date so that everyone scores against the same snapshot.

The build is incremental: an existing record is kept as is unless its reference
query changed (a fix was added in data/reference/fixes.jsonl) or --refresh is given.

Status of each question:
  usable        reference query returns a non-empty answer that we trust
  broken        empty result, query error, or COUNT returning 0 (the data is gone)
  needs_review  ASK whose answer flipped since 2016 (may be a real change, or missing data)
Only `usable` questions are scored. Broken / needs_review test questions are fixed
by hand (docs/broken_test_questions.md) by adding a corrected query to fixes.jsonl.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from .data import ROOT, SPLITS, gold_answer_set, load_split
from .endpoint import DBPEDIA, EndpointError, SparqlClient, normalise_result
from .scoring import from_json, to_json
from .sparql_utils import categorise

REF_DIR = ROOT / "data" / "reference"
FIXES = REF_DIR / "fixes.jsonl"
BROKEN_DOC = ROOT / "docs" / "broken_test_questions.md"


def load_fixes(path: Path = FIXES) -> dict[tuple[str, int], dict]:
    """fixes.jsonl: one {"split", "id", "query", "note", "author"} per line."""
    if not path.exists():
        return {}
    fixes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            f = json.loads(line)
            fixes[(f["split"], int(f["id"]))] = f
    return fixes


def load_reference(split: str, ref_dir: Path = REF_DIR) -> list[dict]:
    path = ref_dir / f"{split}.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def classify(answers, gold_2016, query: str) -> tuple[str, str]:
    """Return (status, reason) for a reference answer."""
    if answers is None:
        return "broken", "error"
    if isinstance(answers, bool):
        if isinstance(gold_2016, bool) and answers != gold_2016:
            return "needs_review", "ask_flipped"
        return "usable", ""
    if not answers:
        return "broken", "empty"
    if categorise(query) == "count" and answers == {("0",)}:
        return "broken", "count_zero"
    return "usable", ""


# A triple pattern directly followed by a group, e.g. `?uri a dbo:Film { ... } UNION { ... }`.
# Valid SPARQL 1.1 (the '.' is optional there), but since Dec 2026 the DBpedia Virtuoso
# rejects it with "SP030 syntax error"; inserting the '.' gives the same query.
_MISSING_DOT = re.compile(r'(>|"(?:@[\w-]+|\^\^\S+)?|\b\w*:\w+|\?\w+)(\s*)\{')


def repair_syntax(query: str) -> str:
    """Insert the optional '.' between a triple pattern and a following '{'.

    Only the WHERE body is touched (so `SELECT ?x WHERE {` stays as is).
    """
    m = re.search(r"(?i)\bWHERE\s*\{", query)
    if not m:
        return query
    head, body = query[:m.end()], query[m.end():]
    return head + _MISSING_DOT.sub(r"\1 .\2{", body)


def build_record(rec: dict, fix: dict | None, client: SparqlClient, today: str) -> dict:
    query = fix["query"] if fix else rec["query"]
    gold_2016 = gold_answer_set(rec["answers"])
    error, source = "", "fixed" if fix else "original"
    if fix and fix.get("query") is None:  # checked by hand: the fact is no longer in DBpedia
        answers, (status, reason) = None, ("broken", "fact_missing")
    else:
        try:
            answers = normalise_result(client.query(query))
        except EndpointError as e:
            answers, error = None, str(e)[:200]
            repaired = repair_syntax(query)
            if "SP030" in error and repaired != query:
                try:
                    answers = normalise_result(client.query(repaired))
                    query, error, source = repaired, "", source + "+syntax"
                except EndpointError:
                    pass
        status, reason = classify(answers, gold_2016, query)
    return {
        "id": rec["id"], "split": rec["split"], "question": rec["question"],
        "category": categorise(rec["query"]), "answertype": rec["answertype"],
        "gold_query": rec["query"],
        "ref_query": query,
        "ref_source": source,  # original | fixed, "+syntax" if repair_syntax was applied
        "fix_note": fix.get("note", "") if fix else "",
        "ref_answers": None if answers is None else to_json(answers),
        "ref_count": 0 if answers is None else (1 if isinstance(answers, bool) else len(answers)),
        "status": status, "reason": reason, "error": error,
        # the 2016 gold query still returns exactly the 2016 gold answers
        "stable_since_2016": answers is not None and not fix and answers == gold_2016,
        "retrieved_at": today, "endpoint": DBPEDIA,
    }


def build(refresh: bool = False, client: SparqlClient | None = None) -> dict[str, list[dict]]:
    client = client or SparqlClient(timeout=60, max_retries=3)
    fixes = load_fixes()
    today = dt.date.today().isoformat()
    out = {}
    for split in SPLITS:
        old = {r["id"]: r for r in load_reference(split)}
        records = []
        for rec in tqdm(load_split(split), desc=f"reference {split}"):
            fix = fixes.get((split, rec["id"]))
            want = fix["query"] if fix else rec["query"]
            prev = old.get(rec["id"])
            # frozen: keep the snapshot answer, except errors (they may have been transient)
            same = prev and prev["ref_query"] in (want, want and repair_syntax(want))
            if same and not refresh and prev["reason"] != "error":
                records.append(prev)
            else:
                records.append(build_record(rec, fix, client, today))
        out[split] = records
    return out


def write(out: dict[str, list[dict]]) -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"endpoint": DBPEDIA, "splits": {}}
    for split, records in out.items():
        with (REF_DIR / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta["splits"][split] = {
            "total": len(records),
            "status": dict(Counter(r["status"] for r in records)),
            "reason": dict(Counter(r["reason"] for r in records if r["reason"])),
            "fixed": sum(r["ref_source"].startswith("fixed") for r in records),
            "syntax_repaired": sum(r["ref_source"].endswith("+syntax") for r in records),
            "stable_since_2016": sum(r["stable_since_2016"] for r in records),
            "usable_by_category": dict(Counter(r["category"] for r in records if r["status"] == "usable")),
            "retrieved_at": sorted({r["retrieved_at"] for r in records}),
        }
    (REF_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    write_broken_doc(out["test"])


def _fix_state(r: dict) -> str:
    if r["ref_source"].startswith("fixed"):
        return "fact_missing" if r["reason"] == "fact_missing" else "fixed"
    return f"TODO ({r['reason']})"


def write_broken_doc(test: list[dict], n_chunks: int = 3) -> None:
    # Questions that were broken before any manual fix, in file order: the list and its
    # chunk split stay the same as fixes are added, so each person keeps their chunk.
    todo = [r for r in test if r["status"] != "usable" or r["ref_source"].startswith("fixed")]
    chunks = [todo[i * len(todo) // n_chunks:(i + 1) * len(todo) // n_chunks] for i in range(n_chunks)]
    left = sum(_fix_state(r).startswith("TODO") for r in todo)
    lines = [
        "# Test questions to fix by hand",
        "",
        "Generated by `python -m src.build_reference` (do not edit by hand).",
        f"{len(todo)} of {len(test)} test questions were not usable on the live endpoint; "
        f"{len(todo) - left} are done, {left} left. "
        "For each one: find where the fact lives today (e.g. "
        "`SELECT ?p WHERE { dbr:WikiLeaks ?p dbr:Julian_Assange }`), write a corrected query, "
        "and add it to `data/reference/fixes.jsonl` (see `docs/evaluation.md`). "
        "If the fact no longer exists in DBpedia at all, add the line with `\"query\": null` "
        "and a note, so we know it was checked.",
        "",
    ]
    for k, chunk in enumerate(chunks, 1):
        lines += [f"## Chunk {k} ({len(chunk)} questions)", "",
                  "| id | category | state | question | gold query |", "|---|---|---|---|---|"]
        for r in chunk:
            q = " ".join(r["gold_query"].split()).replace("|", "\\|")
            lines.append(f"| {r['id']} | {r['category']} | {_fix_state(r)} | {r['question']} | `{q}` |")
        lines.append("")
    BROKEN_DOC.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh", action="store_true", help="re-query every question (new snapshot)")
    args = ap.parse_args()
    client = SparqlClient(timeout=60, max_retries=3)
    out = build(refresh=args.refresh, client=client)
    write(out)
    for split, records in out.items():
        c = Counter(r["status"] for r in records)
        print(f"{split}: {dict(c)}")
    print(f"live requests {client.live_requests}, cache hits {client.cache_hits}; wrote {REF_DIR}")


if __name__ == "__main__":
    main()
