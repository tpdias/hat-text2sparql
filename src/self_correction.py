"""Self-correction: run the predicted query on DBpedia and let the model fix it if something is visibly wrong.

    python -m src.self_correction results/predictions/BASE_dev.jsonl --split dev

Starts from the predictions of a finished run (`src.baseline.run`) and rebuilds the same prompts. The model is asked
to try again, up to `--retries` times, only when the query is rejected, returns nothing, counts 0, or has the wrong
form for the question. If no retry removes the problem, the first query is kept.

The reference answers and the gold category / answer type are never read: every check uses only the question text and
DBpedia's response.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from .baseline.backend import BACKENDS, default_backend, load_llm
from .baseline.prompts import build_messages, extract_sparql, predict_category
from .build_reference import load_reference
from .endpoint import EndpointError, SparqlClient, normalise_result
from .evaluate import load_predictions

Message = dict[str, str]


def execute(client: SparqlClient, query: str) -> tuple[Any, str, bool]:
    """Run a query. Returns (answers or None, error message, True if the server failed rather than the query)."""
    if not query.strip():
        return None, "no query", False
    try:
        return normalise_result(client.query(query)), "", False
    except EndpointError as e:
        # Virtuoso also reports some bad queries (e.g. too expensive) as a server error with code 42000
        return None, str(e), not (e.permanent or "Virtuoso 42000" in str(e))


def find_problem(question: str, answers: Any, error: str, server_failed: bool) -> tuple[str, str] | None:
    """Return (kind, message for the model), or None if the result looks plausible."""
    if server_failed:
        return None  # says nothing about the query
    if error == "no query":
        return "no_query", "Your reply contained no SPARQL query."
    if error:
        detail = error.split("SPARQL query:")[0]  # the rest repeats the query
        return "rejected", "DBpedia rejected the query: " + " ".join(detail.split())[:200]
    yes_no = predict_category(question) == "ask"
    if isinstance(answers, bool):
        return None if yes_no else ("wrong_form", "The query is an ASK, but the question does not expect yes or no.")
    if yes_no:
        return "wrong_form", "The question expects yes or no, so the query must be an ASK."
    if not answers:
        return "empty", ("The query returned no results. An identifier may not exist, a property may point the other "
                         "way, or a condition may be too strict.")
    if re.match(r"\s*how many\b", question, re.IGNORECASE):
        values = [v for row in answers for v in row]
        if values == ["0"]:
            return "count_zero", "The count is 0, so the pattern matches nothing."
        if any(v.startswith("http") for v in values):
            return "wrong_form", "The question asks for a number, but the query returns a list. Use COUNT."
    return None


def self_correct(question: str, messages: list[Message], first: dict, generate: Callable[[list[Message]], str],
                 client: SparqlClient, retries: int = 3) -> dict:
    """Correct one prediction (`first` has `query` and `raw_output`). Returns the output row without its id."""
    query, raw = first.get("query") or "", first.get("raw_output") or ""
    history, attempts, kept = list(messages), [], None
    for attempt in range(retries + 1):
        answers, error, server_failed = execute(client, query)
        problem = find_problem(question, answers, error, server_failed)
        attempts.append({"query": query, "problem": problem[0] if problem else "", "server_failed": server_failed})
        if problem is None:
            # a failed lookup cannot confirm a retry, so it must not replace the first query
            kept = 0 if server_failed else attempt
            break
        if attempt == retries:
            break
        history += [{"role": "assistant", "content": raw or "(empty)"},
                    {"role": "user", "content": problem[1] + " Write a different, corrected query for the same "
                                                             "question. Output only the SPARQL query."}]
        raw = generate(history)
        query = extract_sparql(raw)
    return {
        "query": attempts[kept or 0]["query"],
        "first_query": attempts[0]["query"],
        "trigger": attempts[0]["problem"],
        "model_calls": len(attempts),  # including the first one, made by the base run
        "fixed": bool(kept),
        "attempts": attempts,
    }


def finished(rows: dict[int, dict]) -> dict[int, dict]:
    """Rows that need no second run: a question that met a server failure or timeout has to be done again."""
    return {i: r for i, r in rows.items() if not any(a["server_failed"] for a in r["attempts"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", type=Path, help="predictions of the run to correct (JSONL from src.baseline.run)")
    ap.add_argument("--split", choices=["dev", "train", "test"], required=True)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--backend", choices=BACKENDS, default=default_backend())
    ap.add_argument("--model", help="see src.baseline.run")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("--out", type=Path, help="default: BASE with '_correct' before the split")
    ap.add_argument("--overwrite", action="store_true", help="start again instead of resuming")
    args = ap.parse_args()

    base = load_predictions(args.base)
    if not base:
        raise SystemExit(f"no predictions in {args.base}")
    if args.out is None:
        stem = args.base.stem.removesuffix(f"_{args.split}")
        args.out = args.base.with_name(f"{stem}_correct_{args.split}.jsonl")
    if args.out.resolve() == args.base.resolve():
        raise SystemExit("--out must not be the base file")
    base_backend = next(iter(base.values())).get("backend", "cuda")  # older files have no backend field
    if base_backend != args.backend:
        print(f"WARNING: the base run used {base_backend}, the retries use {args.backend}: "
              "do not report this mix as one system.")
    constrained = next(iter(base.values())).get("constrained", False)

    train = {r["id"]: r for r in load_reference("train")}
    questions = {r["id"]: r["question"] for r in load_reference("test" if args.split == "test" else "train")}
    unknown = [i for i in base if i not in questions]
    if unknown:
        raise SystemExit(f"{args.base} has questions that are not in the {args.split} split: {unknown[:5]}")
    if args.overwrite:
        args.out.unlink(missing_ok=True)
    done = finished(load_predictions(args.out)) if args.out.exists() else {}
    if args.out.exists():
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    todo = [i for i in (list(base)[: args.limit] if args.limit else base) if i not in done]
    print(f"Self-correction: backend={args.backend} constrained={constrained} retries={args.retries} "
          f"todo={len(todo)}/{len(base)} -> {args.out}")

    client = SparqlClient(timeout=60, max_retries=2)
    llm = None

    def generate(messages: list[Message]) -> str:
        nonlocal llm
        llm = llm or load_llm(args.backend, constrained, model_name=args.model)  # only loaded if a retry is needed
        return llm.generate(messages)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        for i in tqdm(todo, desc="self-correction"):
            examples = [train[d] for d in base[i].get("demo_ids", [])]
            row = self_correct(questions[i], build_messages(questions[i], examples), base[i], generate, client,
                               args.retries)
            f.write(json.dumps({"id": i, **row, "constrained": constrained, "backend": args.backend},
                               ensure_ascii=False) + "\n")
            f.flush()

    results = load_predictions(args.out)
    rows, failed = list(results.values()), len(results) - len(finished(results))
    print(f"triggers: {dict(Counter(r['trigger'] or 'none' for r in rows))}")
    if failed:
        print(f"WARNING: DBpedia failed or timed out on {failed} questions. Run the same command again: only these are redone.")
    print(f"retried {sum(r['model_calls'] > 1 for r in rows)}/{len(rows)}, problem removed in "
          f"{sum(r['fixed'] for r in rows)}, model calls {sum(r['model_calls'] for r in rows)}")


if __name__ == "__main__":
    main()
