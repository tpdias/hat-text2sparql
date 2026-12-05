# Evaluation protocol

Everyone scores their system with the same reference answers and the same script,
so numbers are comparable across approaches.

## Why not the QALD-9 gold answers?
They come from DBpedia 2016-10. On today's endpoint only ~26 % of the gold queries still return
the gold answers (`docs/endpoint_check.md`), so even a perfect system would get F1 ~0.37 on test.
QALD-9-plus (2022) does not fix this: same DBpedia queries, answers re-run around 2021, and only
49/150 test answers still match today (checked on 2026-12-04).

## Reference answers (`data/reference/`)
`python -m src.build_reference` runs every gold query on the live endpoint and **freezes** the
result in `data/reference/{train,test}.jsonl`, with its `retrieved_at` date. Committed files are
the snapshot: don't re-run with `--refresh` unless the team agrees, since that changes the reference.

Per question: `status` is
* `usable`: non-empty answer that we trust. **Only these are scored.**
* `broken`: `empty` result, query `error`, `count_zero` (COUNT returning 0: the data is gone),
  or `fact_missing` (checked by hand: the fact is no longer in DBpedia).
* `needs_review`: ASK whose answer flipped since 2016 (real change, or missing data?).

**Endpoint got stricter (observed 2026-12-05).** The live Virtuoso now rejects a triple pattern
directly followed by a group (`?uri a dbo:Software { ... } UNION { ... }`) with `SP030 syntax error`,
although the `.` is optional in SPARQL 1.1 and the same queries ran on 2026-12-03. The build inserts the
missing `.` automatically (`repair_syntax`, `ref_source` ends with `+syntax`; 15 train, 7 test).
Consequences: use `ref_query`, not `gold_query`, as few-shot / RAG examples, otherwise the LLM learns a
form the endpoint refuses; and a predicted query with this form fails at evaluation time, as it would for a real user.

`stable_since_2016` marks questions whose gold query still returns exactly the 2016 gold answers;
we report a second score on this subset for comparability with the original benchmark.

Train: broken questions are simply **excluded** from the example pool (few-shot / RAG).
Test: broken and needs_review questions are **fixed by hand** (list: `docs/broken_test_questions.md`).

## Fixing a test question
1. Find where the fact lives today, e.g. `SELECT ?p WHERE { dbr:WikiLeaks ?p dbr:Julian_Assange }`
   on <https://dbpedia.org/sparql>.
2. Write a corrected query that answers the **question** (not the old query), and check its answers make sense.
3. Add one line to `data/reference/fixes.jsonl`:
   ```json
   {"split": "test", "id": 128, "query": "PREFIX dbp: <http://dbpedia.org/property/> SELECT DISTINCT ?uri WHERE { <http://dbpedia.org/resource/WikiLeaks> dbp:founder ?uri }", "note": "dbo:author removed; founder now under dbp:founder", "author": "ahmed"}
   ```
   If the fact no longer exists at all, use `"query": null` and explain in `note`.
4. Run `python -m src.build_reference`: only the fixed questions are re-queried; the others stay frozen.

## Scoring a system
Write predictions as JSONL, one line per question: `{"id": 99, "query": "SELECT ..."}`
(`query` null or empty if the system produced nothing). Then:
```bash
python -m src.evaluate results/predictions/my_run.jsonl --name my_run --split test
```
Outputs in `results/eval/my_run/`: `test_per_question.csv`, `test_summary.json`, `test_summary.md`.
Sanity check of the whole pipeline: `python -m src.evaluate --gold-check` must give F1 = 1.0.

### Metrics (`src/scoring.py`)
Per question, answers are compared as sets:
* SELECT: precision, recall, F1. If the prediction has extra columns (e.g. `?uri ?label`),
  the best-matching column is used.
* ASK: 1 if the boolean matches, else 0.
* Empty result, query error, missing prediction, boolean-vs-set mismatch: 0.

Reported over questions: macro `precision`, `recall`, `qald_f1` (harmonic mean of macro P and R,
as in QALD/GERBIL), `mean_f1` (mean of per-question F1), `exact` (share with F1 = 1),
`error_rate` (query failed), `empty_rate` (query ran but returned nothing). Broken down by
category and answer type, plus the `stable_since_2016` subset.

Caveat: predicted queries are run live at evaluation time, while reference answers are frozen.
DBpedia changes slowly, so a gap of days or weeks is fine. Re-check `--gold-check` if months pass.
