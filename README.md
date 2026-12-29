# HAT — Text-to-SPARQL over DBpedia

Mini-project for *Language Models and Structured Data* (IP Paris, Prof. M. Alam).
Translate natural-language questions into SPARQL, run them on DBpedia, and score the returned answers against QALD-9 gold answers.
Long-term goal: an explainable, interactive demo + system paper (T-REX style).

## Layout
```
data/raw/        untouched downloads (QALD-9 original + course preprocessed)   -> data/README.md
data/processed/  flat splits, plus "still-valid" splits (gold query still returns gold answers on live DBpedia)
data/reference/  frozen reference answers from the live endpoint + manual fixes   -> docs/evaluation.md
src/             package: data loading, SPARQL analysis, endpoint client, endpoint check, split builder
notebooks/       exploratory analysis (01_data_analysis.ipynb)
results/         endpoint_check.csv, later: predictions + metrics (results/cache/ is git-ignored)
docs/            data_analysis.md, endpoint_check.md, later: error_analysis.md, pitch_notes.md
```

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Secrets (API keys) go in `.env` (git-ignored; never commit).

## Reproduce the data analysis and endpoint check
```bash
python -m src.endpoint_check        # ~10-15 min first run (polite 1 req/s, disk-cached in results/cache/); writes results/endpoint_check.csv
python -m src.make_splits           # writes data/processed/*.jsonl + counts.json
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb   # writes docs/data_analysis.md
```

## Evaluation (shared by all approaches)
```bash
python -m src.build_reference                                   # frozen reference answers (incremental; data/reference/)
python -m src.evaluate PRED.jsonl --name my_run --split test    # score predictions {id, query} per line
python -m src.evaluate --gold-check                             # sanity check: must give F1 = 1.0
python -m pytest -q                                             # offline tests
```
Protocol, metrics and how to fix a broken test question: `docs/evaluation.md`.

## Run the model on a Mac (Apple silicon)
`src.baseline.run` and `src.self_correction` detect the machine: MLX on a Mac, CUDA on an NVIDIA GPU or Colab (`--backend` overrides).
```bash
pip install -r requirements-mlx.txt
python -m mlx_lm convert --hf-path Qwen/Qwen3-4B-Instruct-2507 --mlx-path results/cache/models/qwen3-4b-4bit -q --q-bits 4   # once, ~8 GB download
python -m src.baseline.run --mode fewshot_category --k 5 --split dev
```
MLX files have `_mlx` in their name. The two backends quantize the model differently, so only compare runs from the same one.
Self-correction: `docs/self_correction.md`.

## Notes
* Gold answers come from the **original** QALD-9 JSON; the course's preprocessed CSV keeps only one answer per question.
* QALD-9 gold answers are from DBpedia 2016-10; the public endpoint is a much newer release. See `docs/endpoint_check.md` for the endpoint check results.
