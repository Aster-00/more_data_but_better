"""Draw a fixed, class-balanced subset of a jsonl split (same rows, same fields, nothing changed).

    python -m src.data.balanced_subset --data data/processed/dialect/madar_train.jsonl \
        --field dialect --per-class 400 --seed 42 --out data/processed/dialect/madar_train_2000.jsonl

    python -m src.data.balanced_subset --data data/processed/sentiment/arsarcasm_v2_train.jsonl \
        --field dialect --cross sentiment --quotas msa=233 egypt=200 gulf=107 levant=121 magreb=6 \
        --seed 42 --out data/processed/sentiment/arsarcasm_v2_train2k.jsonl

With --cross and --quotas, each value of --field gets its quota for every value of --cross (so --cross is
balanced inside each value of --field, and overall). Rows are drawn per class with random.Random(seed).sample over the rows in file order, then written in
file order. --limit N reads only the first N rows (tiny-subset check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def balanced_subset(rows: list[dict], field: str, per_class: int, seed: int) -> list[dict]:
    """Indices drawn per class with one seeded RNG (classes in sorted order); rows kept in file order."""
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_class[r[field]].append(i)
    rng = random.Random(seed)
    keep: set[int] = set()
    for c in sorted(by_class):
        if len(by_class[c]) < per_class:
            sys.exit(f"class {c}: only {len(by_class[c])} rows, {per_class} asked")
        keep.update(rng.sample(by_class[c], per_class))
    return [r for i, r in enumerate(rows) if i in keep]


def quota_subset(rows: list[dict], field: str, cross: str, quotas: dict[str, dict[str, int]], seed: int) -> list[dict]:
    """`quotas[v][c]` ("*" = any other c) rows for every (field = v, cross = c) cell, one seeded RNG over the sorted cells; file order kept."""
    by_cell: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_cell[(r[field], r[cross])].append(i)
    rng = random.Random(seed)
    keep: set[int] = set()
    for value in sorted(quotas):
        for c in sorted({k[1] for k in by_cell}):
            n = quotas[value].get(c, quotas[value].get("*", 0))
            if len(by_cell[(value, c)]) < n:
                sys.exit(f"cell {value} x {c}: only {len(by_cell[(value, c)])} rows, {n} asked")
            keep.update(rng.sample(by_cell[(value, c)], n))
    return [r for i, r in enumerate(rows) if i in keep]


def main() -> None:
    """Read, draw, write; print counts and the SHA-256 of the output."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--field", required=True)
    p.add_argument("--per-class", type=int, default=None)
    p.add_argument("--cross", default=None, help="second field, balanced inside each value of --field")
    p.add_argument("--quotas", nargs="+", default=None, help="VALUE=N: N rows per --cross value; VALUE:CROSS=N: that cell only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    if bool(args.quotas) != bool(args.cross) or bool(args.quotas) == (args.per_class is not None):
        p.error("give either --per-class, or --cross with --quotas")
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    if args.quotas:
        quotas: dict[str, dict[str, int]] = defaultdict(dict)
        for q in args.quotas:
            cell, n = q.split("=")
            value, _, c = cell.partition(":")
            quotas[value][c or "*"] = int(n)
        sub = quota_subset(rows, args.field, args.cross, quotas, args.seed)
    else:
        sub = balanced_subset(rows, args.field, args.per_class, args.seed)
    if args.out.exists():
        sys.exit(f"{args.out} exists; not overwritten")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in sub:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for r in sub:
        counts[r[args.field]] += 1
    print(f"{len(sub)} of {len(rows)} rows -> {args.out}; per class {dict(sorted(counts.items()))}; "
          f"sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
