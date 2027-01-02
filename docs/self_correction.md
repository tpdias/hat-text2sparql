# Self-correction

Author: Thiago Silveira Dias

The predicted query is run on DBpedia. If something is visibly wrong, the model sees the problem and writes a new query, up to 3 times. Code: `src/self_correction.py`.

## Method
It starts from the saved predictions of a finished run, so the first query is always the baseline's own. A retry is asked for only in these cases:

| Trigger | Meaning |
|---|---|
| `no_query` | the reply contains no SPARQL |
| `rejected` | DBpedia returns an error for the query |
| `empty` | the query returns nothing |
| `count_zero` | a "how many" question gets 0 |
| `wrong_form` | yes/no question without `ASK`, `ASK` for another question, or a "how many" question answered with a list |

The model gets the conversation so far, its previous query and one sentence describing the problem. The first query that passes all checks is kept. If none does, the baseline query is kept.

The checks use only the question text and DBpedia's response, never the reference answers or the gold category and answer type. A timeout or server failure is not treated as a wrong query: the question is run again on the next call.

## Results
`Qwen3-4B-Instruct-2507`, 4-bit MLX on a Mac, few-shot by category with k = 5. The loop was developed on dev, then run on test with the same settings. No scored question was hit by a server failure.

| Split | Run | QALD-F1 | mean-F1 | Exact | Error rate | Empty rate |
|---|---|---:|---:|---:|---:|---:|
| dev (61) | few-shot | 0.3830 | 0.3770 | 0.3607 | 0.0328 | 0.3934 |
| dev (61) | few-shot + self-correction | **0.4768** | **0.4542** | **0.4262** | 0.0164 | 0.2787 |
| dev (61) | few-shot + grammar | 0.3994 | 0.3934 | 0.3770 | 0.0164 | 0.3934 |
| dev (61) | few-shot + grammar + self-correction | **0.4768** | **0.4542** | **0.4262** | 0.0164 | 0.2623 |
| test (139) | few-shot | 0.1415 | 0.1347 | 0.1223 | 0.0791 | 0.5755 |
| test (139) | few-shot + self-correction | **0.1725** | **0.1628** | **0.1439** | 0.0647 | 0.4892 |
| test (139) | few-shot + grammar | 0.1415 | 0.1347 | 0.1223 | 0.0144 | 0.6259 |
| test (139) | few-shot + grammar + self-correction | **0.1725** | **0.1628** | **0.1439** | 0.0144 | 0.5396 |

Gain in mean-F1 from self-correction (paired bootstrap over questions, `src/compare.py`):

| Split | Without grammar | With grammar |
|---|---|---|
| dev | +0.077, 95% CI [+0.018, +0.148], 7 better, 0 worse | +0.061, 95% CI [+0.012, +0.126], 6 better, 0 worse |
| test | +0.028, 95% CI [+0.006, +0.058], 5 better, 0 worse | +0.028, 95% CI [+0.006, +0.058], 5 better, 0 worse |

What the loop did, without the grammar, on the scored questions:

| | dev (61) | test (139) |
|---|---:|---:|
| questions retried | 29 | 104 |
| a retry passed the checks | 9 | 16 |
| score improved | 7 | 5 |
| wrong baseline answers with no trigger | 7 | 13 |
| model calls, including the first | 133 | 437 |

## What we learn
* **It helps, but less on test than on dev.** Five test questions improve, so the gain is real for this set but small.
* **Most failures are not recoverable by retrying.** On test, 88 of the 104 retried questions never get a query that passes the checks. The model keeps guessing identifiers it does not know, which is the part entity and property linking should address.
* **Passing the checks is not being right.** On test, 11 of the 16 replaced queries still score 0.
* **The grammar adds nothing to the score here.** It removes most rejected queries, but on test they mostly become empty results. With self-correction, both variants score the same.
* **The 40 test questions repaired by hand are much harder.** The baseline has a mean-F1 of 0.179 on the 99 questions that were usable before the fixes and 0.025 on those 40; self-correction gives 0.219 and 0.025. Scores on 99 and on 139 questions must not be compared.

## Limits
* Every scored question has a non-empty reference answer, so "empty means wrong" always holds in this benchmark. It would not for real users.
* No question got worse, partly by design: in these runs every retried question had a baseline score of 0.
* A wrong but plausible answer is never detected.
* MLX and the CUDA baseline in `docs/baseline.md` quantize the model differently and give different queries, so the two sets of scores must not be mixed. On dev, the same few-shot setup scores 0.383 here and 0.282 there.
* The public endpoint is sometimes slow. After a run, `grep -c "gave up after" results/eval/RUN/*_per_question.csv` should print 0; otherwise run the scoring again.

## Change to the grammar
`src/baseline/grammar.py` rejected names with a period inside, such as `dbr:John_F._Kennedy`. They are now accepted: 291 of the 304 usable training queries pass, up from 288. The constrained scores in `docs/baseline.md` were made before this change. Still rejected: `FILTER regex(...)` without outer parentheses, accented letters in names, numbers like `8.0E7`, and `DISTINCT(?f)`.

## Reproduce
```bash
python -m src.baseline.run --mode fewshot_category --k 5 --split dev        # add --constrained for the grammar
python -m src.self_correction results/predictions/baseline_fewshot_category_k5_mlx_dev.jsonl --split dev
python -m src.baseline.eval_dev results/predictions/baseline_fewshot_category_k5_mlx_correct_dev.jsonl --name baseline_fewshot_category_k5_mlx_correct_dev
```
For test, use `--split test` and score with `python -m src.evaluate PREDICTIONS --name RUN --split test`. Compare two scored runs:
```bash
python -m src.compare baseline_fewshot_category_k5_mlx baseline_fewshot_category_k5_mlx_correct --split test
```
If self-correction reports timeouts, run the same command again: only those questions are redone.
