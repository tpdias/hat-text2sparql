# Endpoint check: QALD-9 gold queries on live DBpedia

Run on 2026-12-03 against https://dbpedia.org/sparql (`python -m src.endpoint_check`; all responses cached in `results/cache/`, git-ignored).
Gold answers are from DBpedia 2016-10. Per-question results: `results/endpoint_check.csv`.

Status: `identical` (same answer set), `partially_overlapping`, `disjoint` (live non-empty, nothing in common; **extra label** added to the 4 requested), `empty`, `error`.
ASK is `identical` iff the booleans agree. Numerics are normalised (1.0 == 1).

## Status per split
| split   |   identical |   partially_overlapping |   disjoint |   empty |   error |   total |
|:--------|------------:|------------------------:|-----------:|--------:|--------:|--------:|
| test    |          36 |                      38 |         29 |      46 |       1 |     150 |
| train   |         111 |                     111 |         88 |      89 |       9 |     408 |
| TOTAL   |         147 |                     149 |        117 |     135 |      10 |     558 |

Mean answer-level P/R/F1 of the gold query on the live endpoint vs. the stored gold (this is the ceiling a perfect system would get if scored against the old gold):

| split   |   precision |   recall |    f1 |
|:--------|------------:|---------:|------:|
| test    |       0.38  |    0.402 | 0.37  |
| train   |       0.435 |    0.455 | 0.431 |

## Still-valid (identical) questions, per split and category
|                        | train valid / total   | test valid / total   |
|:-----------------------|:----------------------|:---------------------|
| simple_fact            | 64 / 216              | 22 / 74              |
| multi_hop              | 12 / 55               | 4 / 27               |
| count                  | 2 / 17                | 2 / 8                |
| superlative_comparison | 5 / 57                | 4 / 17               |
| ask                    | 28 / 37               | 2 / 4                |
| aggregation            | 0 / 3                 | 0 / 2                |
| other                  | 0 / 23                | 2 / 18               |
| TOTAL                  | 111 / 408             | 36 / 150             |

Files: `data/processed/{train,test}_valid.jsonl` (train 111, test 36) and `*_all.jsonl` with the status per question.

## Status by answer type
| answertype   |   identical |   partially_overlapping |   disjoint |   empty |   error |
|:-------------|------------:|------------------------:|-----------:|--------:|--------:|
| boolean      |          30 |                       0 |         11 |       0 |       0 |
| date         |          13 |                       2 |          1 |      11 |       0 |
| number       |          18 |                       0 |         42 |       9 |       1 |
| resource     |          77 |                     145 |         56 |     107 |       9 |
| string       |           8 |                       2 |          7 |       8 |       0 |
| uri          |           1 |                       0 |          0 |       0 |       0 |

## Observations
* Only **147 / 558 (26 %)** gold queries still return exactly the gold answers; **36 / 150 on test**.
* The surviving set is biased: it is dominated by simple facts and ASK (28/37 train ASK survive). COUNT, aggregation and UNION (`other`) questions almost never survive (train: 2/23 count, 0/3 aggregation, 0/23 other).
* `empty` (135): mostly `resource` answers; typical cause is `dbo:`/`dbp:` data that was restructured or removed since 2016 (e.g. `dbr:Skype dbo:developer ?x` returns nothing today).
* `partially_overlapping` (149): live sets are mostly *larger* than gold (92 vs 45 smaller, 12 same size); the DBpedia graph grew. Mean precision 0.59 / recall 0.66 within this group; 32 have F1 >= 0.8, so they are nearly right.
* `disjoint` (117): 56 `resource`, 42 `number` (COUNT/numeric values changed; 42 of 70 number questions), 11 ASK flips, 8 date/string.
* `error` (10): Virtuoso HTTP 400 syntax errors in the gold queries themselves (not transient).
