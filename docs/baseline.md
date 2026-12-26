# Baseline: Prompting & Constrained Decoding (`Qwen3-4B-Instruct-2507`)

Author: Gia Huy Nguyen (`huy/baseline`)

## 1. Setup & Design

All baseline runs use the shared lightweight model from Lab 1:
- **Model:** `Qwen/Qwen3-4B-Instruct-2507` loaded in 4-bit NF4 (`BitsAndBytesConfig(load_in_4bit=True)`), `do_sample=False` (greedy decoding, deterministic).
- **Hardware:** Local NVIDIA RTX 3070 Ti Laptop GPU (8 GB VRAM, ~3.5 GB used).
- **Data hygiene:**
  - Few-shot demonstrations are sampled strictly from `usable` questions in `data/reference/train.jsonl` (304 total) using **`ref_query`** (never `gold_query`) so the model never learns Virtuoso-rejected syntax.
  - Demonstrations are normalized (`src/baseline/prompts.py:normalize_demo_query`) to canonical prefixes (`dbr:`, `dbo:`, `dbp:`, `rdf:`, `rdfs:`, `dct:`, `dbc:`, `foaf:`, `xsd:`) without repetitive `PREFIX` headers; missing `PREFIX` lines are prepended automatically at post-processing (`ensure_prefixes`) alongside `repair_syntax`.
  - **Anti-leakage dev tuning:** The 304 usable train questions are split stratified by `category` into `train_pool` (243) and `dev` (61, `seed=42`). All prompt refinements and grammar debugging were performed strictly on `dev`.
  - **Leak-free category routing:** For `fewshot_category`, test-time question category is predicted purely from the English question text via a lightweight heuristic classifier (`predict_category`, 69.7% accuracy on usable train) rather than reading the gold `category` label.
- **Constrained decoding:** Implemented with `outlines 1.3.3` + `llguidance 1.11.0` using a Lark CFG (`src/baseline/grammar.py:SPARQL_GRAMMAR`) covering QALD-9 SPARQL 1.1 (`SELECT`/`ASK`, `COUNT`/aggregates, `GROUP BY`/`HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, `FILTER`, `UNION`, `OPTIONAL`).

## 2. Dev Tuning Results (`n = 61` stratified usable train questions)

| Run | QALD-F1 | mean-F1 | Exact | Stable-2016 F1 | Error rate | Empty rate | Superlative F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zeroshot` | 0.0984 | 0.0984 | 0.0984 | 0.2222 | 0.1475 | 0.5902 | 0.0000 |
| `fewshot_random` (`k=5`) | 0.2678 | 0.2625 | 0.2295 | 0.2778 | 0.1311 | 0.4098 | 0.0000 |
| `fewshot_category` (`k=5`) | 0.2815 | **0.2692** | **0.2295** | **0.3889** | 0.1475 | **0.3770** | 0.2486 |
| `fewshot_category` (`k=5`) + CFG v1 | 0.2269 | 0.2144 | 0.1967 | 0.3333 | 0.0820 | 0.4426 | 0.0000 |
| **`fewshot_category` (`k=5`) + CFG v2** | **0.2863** | 0.2632 | 0.2131 | 0.3333 | **0.0164** | 0.4262 | **0.3305** |

### Key Dev Finding: Grammar Quality Matters for Constrained Decoding
In CFG v1, `error_rate` dropped from `14.8%` to `8.2%`, but `QALD-F1` fell (`0.2815 -> 0.2269`) because three valid SPARQL 1.1 idioms were missing from the initial grammar:
1. `COUNT(DISTINCT ?x)` inside `HAVING` (Outlines blocked `DISTINCT` and forced the nearest `D`-token, `DAY(`).
2. `OFFSET` before `LIMIT` (e.g., `OFFSET 0 LIMIT 1`).
3. Datatype annotations (`^^xsd:date`) on single-quoted literals and lexer conflict between `PREFIXED_NAME` and `xsd:*` cast functions.

Fixing these in **CFG v2** lifted dev `QALD-F1` to **0.2863** (+0.0594 over v1) and reduced `error_rate` by **9x** (`14.75% -> 1.64%`, only 1 error out of 61).

## 3. Test Results (`n = 99` usable test questions on `main` snapshot)

All predictions were generated for all 150 test questions (`results/predictions/baseline_*_test.jsonl`) and scored with `python -m src.evaluate ... --split test`. Once the manual test-fix PRs (Chunks 1, 2, 3) are merged into `main`, re-running `src.evaluate` on these saved JSONL files will update the scores with zero extra GPU compute.

| Run | QALD-F1 | mean-F1 | Exact | Stable-2016 F1 (n=36) | Error rate | Empty rate |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_zeroshot` | 0.0883 | 0.0875 | 0.0808 | 0.1594 | 0.1919 | 0.6061 |
| `baseline_fewshot_rand5` | 0.1967 | 0.1879 | 0.1616 | 0.1872 | 0.0909 | **0.5152** |
| `baseline_fewshot_cat5` | 0.1970 | 0.1886 | 0.1616 | 0.2151 | 0.1212 | **0.5152** |
| **`baseline_fewshot_cat5_cfg`** | **0.2081** | **0.1995** | **0.1717** | **0.2429** | **0.0303** | 0.5758 |

### Test Breakdown by Category (QALD-F1 / Error rate)

| Category (n) | Zero-shot | Few-shot Rand | Few-shot Cat | Few-shot Cat + CFG v2 |
|---|---:|---:|---:|---:|
| `simple_fact` (50) | 0.1548 (8.0%) | **0.3183** (2.0%) | 0.2783 (4.0%) | 0.2783 (**0.0%**) |
| `multi_hop` (12) | 0.0000 (16.7%) | 0.0833 (8.3%) | 0.0833 (16.7%) | **0.1667** (8.3%) |
| `superlative_comparison` (14) | 0.0000 (71.4%) | 0.0000 (35.7%) | **0.0714** (14.3%) | **0.0714** (**0.0%**) |
| `other` (14) | 0.0714 (7.1%) | 0.1040 (0.0%) | 0.1811 (28.6%) | **0.1893** (14.3%) |
| `ask` (2) | 0.0000 (0.0%) | 0.0000 (0.0%) | **0.5000** (0.0%) | **0.5000** (0.0%) |
| `count` (5) | 0.0000 (0.0%) | 0.0000 (20.0%) | 0.0000 (20.0%) | 0.0000 (**0.0%**) |
| `aggregation` (2) | 0.0000 (100%) | **0.5000** (50%) | 0.0000 (50%) | 0.0000 (**0.0%**) |

## 4. Error Analysis & Motivation for RAG + Self-Correction

1. **Prompting + Few-shot (`0.088 -> 0.197` QALD-F1, +2.2x):** Eliminates SQL-style habits (`ORDER BY ?x DESC`, bare `?height > 2` without `FILTER`), stops over-generation of redundant triples, and cuts `empty_rate` (`60.6% -> 51.5%`).
2. **Constrained Decoding (`0.197 -> 0.208` QALD-F1, `error_rate: 19.2% -> 3.0%`):** Reduces syntax/runtime errors by over **6x** vs. zero-shot (0% errors on `simple_fact`, `superlative_comparison`, `count`, `ask`, `aggregation`), boosting `multi_hop` (`0.083 -> 0.167`) and `stable_since_2016` (`0.215 -> 0.243`).
3. **Remaining Bottleneck (`empty_rate = 57.6%`):** With syntax almost solved (`3.0%` error), the dominant failure mode is **entity/property grounding** (hallucinated `dbo:`/`dbp:` predicates or mismatched `dbr:` URIs). This directly motivates **RAG** (retrieving real DBpedia identifiers) and **Self-correction** (retrying empty/failed queries).

## 5. Reproduce

```bash
# 1. Generate test predictions (resume-safe; ~4.5-7 min each on RTX 3070 Ti 8GB)
python -m src.baseline.run --mode zeroshot --split test --out results/predictions/baseline_zeroshot_test.jsonl
python -m src.baseline.run --mode fewshot_random --k 5 --split test --out results/predictions/baseline_fewshot_rand5_test.jsonl
python -m src.baseline.run --mode fewshot_category --k 5 --split test --out results/predictions/baseline_fewshot_cat5_test.jsonl
python -m src.baseline.run --mode fewshot_category --k 5 --constrained --split test --out results/predictions/baseline_fewshot_cat5_cfg_test.jsonl

# 2. Score with the shared evaluation script
python -m src.evaluate results/predictions/baseline_zeroshot_test.jsonl --name baseline_zeroshot --split test
python -m src.evaluate results/predictions/baseline_fewshot_rand5_test.jsonl --name baseline_fewshot_rand5 --split test
python -m src.evaluate results/predictions/baseline_fewshot_cat5_test.jsonl --name baseline_fewshot_cat5 --split test
python -m src.evaluate results/predictions/baseline_fewshot_cat5_cfg_test.jsonl --name baseline_fewshot_cat5_cfg --split test
```
