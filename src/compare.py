"""Paired bootstrap for the difference in mean F1 between two scored runs.

    python -m src.compare RUN_A RUN_B --split test"""
from __future__ import annotations

import argparse
import csv
import random

from .evaluate import EVAL_DIR


def f1s(name: str, split: str) -> dict[str, float]:
    with (EVAL_DIR / name / f"{split}_per_question.csv").open(encoding="utf-8") as f:
        return {r["id"]: float(r["f1"]) for r in csv.DictReader(f)}


def bootstrap(a: list[float], b: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of b - a with its 95 % interval, resampling questions."""
    diff, rng = [y - x for x, y in zip(a, b, strict=True)], random.Random(seed)
    means = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(n))
    return sum(diff) / len(diff), means[int(0.025 * n)], means[int(0.975 * n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a"), ap.add_argument("b"), ap.add_argument("--split", default="test")
    args = ap.parse_args()
    a, b = f1s(args.a, args.split), f1s(args.b, args.split)
    d, lo, hi = bootstrap([a[k] for k in a], [b[k] for k in a])
    print(f"{args.b} - {args.a} [{args.split}, n={len(a)}]: {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
          f"better {sum(b[k] > a[k] for k in a)}, worse {sum(b[k] < a[k] for k in a)}")


if __name__ == "__main__":
    main()
