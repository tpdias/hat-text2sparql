"""CLI runner for HAT Text-to-SPARQL baseline experiments.

Examples:
    python -m src.baseline.run --mode zeroshot --split dev --limit 10
    python -m src.baseline.run --mode fewshot_random --k 5 --split test --out results/predictions/baseline_fewshot_rand5.jsonl
    python -m src.baseline.run --mode fewshot_category --k 5 --constrained --split test --out results/predictions/baseline_fewshot_cat5_cfg.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from ..build_reference import load_reference
from ..data import ROOT
from .backend import BACKENDS, default_backend, load_llm
from .prompts import (
    build_messages,
    extract_sparql,
    predict_category,
    select_examples,
    split_train_dev,
)

PRED_DIR = ROOT / "results" / "predictions"


def load_done_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(int(json.loads(line)["id"]))
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Text-to-SPARQL baseline prompting experiments.")
    ap.add_argument(
        "--mode",
        default="zeroshot",
        choices=["zeroshot", "fewshot_random", "fewshot_category"],
        help="Prompting strategy",
    )
    ap.add_argument("--k", type=int, default=5, help="Number of few-shot demonstrations")
    ap.add_argument("--constrained", action="store_true", help="Enable Outlines CFG constrained decoding")
    ap.add_argument(
        "--split",
        default="dev",
        choices=["dev", "train", "test"],
        help="Target split: 'dev' = 60 stratified usable train questions; 'test' = all 150 test questions",
    )
    ap.add_argument("--dev-size", type=int, default=60, help="Size of dev split carved from usable train")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for split and few-shot sampling")
    ap.add_argument("--backend", choices=BACKENDS, default=default_backend(),
                    help="'mlx' on an Apple-silicon Mac, 'cuda' on an NVIDIA GPU / Colab (default: detected)")
    ap.add_argument("--model", help="HuggingFace model ID (cuda) or converted model folder (mlx)")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Max generated tokens per query")
    ap.add_argument("--limit", type=int, default=0, help="If > 0, only run first N questions (smoke test)")
    ap.add_argument("--out", type=Path, help="Output JSONL path (default: results/predictions/<auto>.jsonl)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output instead of resuming")
    args = ap.parse_args()

    usable_train = [r for r in load_reference("train") if r["status"] == "usable"]
    if args.split == "dev":
        pool, targets = split_train_dev(usable_train, dev_size=args.dev_size, seed=args.seed)
    elif args.split == "train":
        pool, targets = usable_train, usable_train
    else:
        pool, targets = usable_train, load_reference("test")

    if args.limit > 0:
        targets = targets[: args.limit]

    if args.out is None:
        tag = f"baseline_{args.mode}"
        if args.mode != "zeroshot":
            tag += f"_k{args.k}"
        if args.constrained:
            tag += "_cfg"
        if args.backend == "mlx":  # never mix the two backends in one file
            tag += "_mlx"
        tag += f"_{args.split}"
        args.out = PRED_DIR / f"{tag}.jsonl"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.out.exists():
        args.out.unlink()

    done_ids = load_done_ids(args.out)
    remaining = [r for r in targets if r["id"] not in done_ids]
    print(
        f"Run: backend={args.backend} mode={args.mode} k={args.k} constrained={args.constrained} split={args.split} "
        f"total={len(targets)} remaining={len(remaining)} -> {args.out}"
    )
    if not remaining:
        print("All target questions already completed.")
        return

    llm = load_llm(args.backend, args.constrained, args.max_new_tokens, args.model)

    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        for rec in tqdm(remaining, desc=f"{args.mode} ({args.split})"):
            examples = select_examples(
                pool,
                rec["question"],
                mode=args.mode,
                k=args.k,
                seed=args.seed + rec["id"],
                exclude_id=rec["id"] if args.split != "test" else None,
            )
            messages = build_messages(rec["question"], examples)
            t0 = time.perf_counter()
            raw = llm.generate(messages)
            latency = round(time.perf_counter() - t0, 3)
            query = extract_sparql(raw)
            row = {
                "id": rec["id"],
                "query": query,
                "raw_output": raw,
                "latency_s": latency,
                "mode": args.mode,
                "k": args.k if args.mode != "zeroshot" else 0,
                "constrained": args.constrained,
                "backend": args.backend,
                "predicted_category": predict_category(rec["question"]),
                "demo_ids": [e["id"] for e in examples],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
