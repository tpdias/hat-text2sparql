# Data

Everything under `data/raw/` is **untouched** downloaded data. Derived files live in `data/processed/`.

## `raw/qald9_original/` — official QALD-9 (source of truth)
Source: <https://github.com/ag-sc/QALD> (`9/data/`), shallow sparse clone.

| file | questions | format |
|---|---|---|
| `qald-9-train-multilingual.json` | 408 | JSON |
| `qald-9-test-multilingual.json` | 150 | JSON |

Per question (`questions[i]`):

| field | meaning |
|---|---|
| `id` | question id (string; unique across train+test) |
| `question` | list of `{language, string, keywords}`; 11 languages (de, en, es, fa, fr, hi_IN, it, nl, pt, ro, ru; some have `pt_BR`). All 558 questions have `en` |
| `query.sparql` | gold SPARQL (with its own `PREFIX` lines) |
| `answers` | list with one SPARQL-JSON result **from DBpedia 2016-10**: `{head, results.bindings}` for SELECT, plus `boolean` for ASK. **Full** answer sets |
| `answertype` | `resource`, `number`, `string`, `date`, `boolean`, (`uri`, 1x in train) |
| `aggregation` | bool: needs aggregation (COUNT/GROUP BY/...) per annotators |
| `onlydbo` | bool: only `dbo:` vocabulary is used |
| `hybrid` | bool: needs free text too (always `false` in these files) |

Answer-type counts — train: resource 292, number 52, boolean 37, date 15, string 11, uri 1; test: resource 102, number 18, string 14, date 12, boolean 4.

## `raw/qald9_preprocessed/` — course version
Source: <https://github.com/yazdipour/text-to-sparql-development/tree/main/data/qald-9-preprocess/2021-04-19>

| file | rows | content |
|---|---|---|
| `train.csv` | 408 | `id, question, answers, orig_query, sparql` |
| `test.csv` | 150 | same columns |
| `train-en.txt` / `test-en.txt` | 408 / 150 | English questions, one per line (**`test-en.txt` uses CR line endings**, so `wc -l` says 0) |
| `train-sparql.txt` / `test-sparql.txt` | 408 / 150 | lower-cased, prefix-compacted gold SPARQL, aligned with `*-en.txt` (seq2seq format) |
| `prefix.csv` | 14 | prefix → namespace map (`res:`, `onto:`, `dbp:`, ...) |

Fields: `orig_query` = QALD gold SPARQL, `sparql` = same with prefixes stripped/compacted.
**Caveat — `answers` is lossy:** it holds a single answer URI (first one) per question, whereas the original JSON has the full answer set
(158/408 train and 62/150 test questions have >1 gold answer; up to 4269). It has no answer type, no languages, and ASK answers are not clearly marked.
We therefore use the **original JSON** for gold answers and evaluation, and the preprocessed files only for the seq2seq-style text/query pairs.
Same 408/150 questions and ids in both versions (verified for train).

## `processed/`
Created by `src/make_splits.py` after the endpoint check (see `docs/data_analysis.md` and `results/endpoint_check.csv`):

| file | content |
|---|---|
| `{train,test}_all.jsonl` | all questions, flat records + derived `category`, `n_triples` |
| `{train,test}_valid.jsonl` | questions whose gold query returns *identical* answers on today's live DBpedia |
| `counts.json` | survivors per split and per category |
