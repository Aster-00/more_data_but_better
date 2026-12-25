"""Draw a stratified fraction of a selected synthetic set (records copied unchanged).

    python -m src.data.subsample_synthetic --data data/synthetic/dialect/dg01_madar_aya.selected.jsonl \
        --fraction 0.25 --seed 42 --out data/synthetic/dialect/dg01_madar2k_aya.selected.jsonl

Plain sets are stratified by `dialect`. Pair sets (records with `pair_id`) keep whole pairs, stratified by
pair type and direction (`pair_id` = <set>:<pair_type>:<A-side region>:<n>), so the region mix and the pair
plan keep their proportions. Every stratum must divide exactly. A sidecar <out>.subsample.json records the
input and output SHA-256, seed and fraction. --limit N reads only the first N rows (tiny-subset check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subsample(rows: list[dict], fraction: float, seed: int) -> list[dict]:
    """Rows of a seeded per-stratum draw of units (rows, or whole pairs), kept in file order."""
    pairs = all("pair_id" in r for r in rows)
    units: dict[str, list[str]] = defaultdict(list)   # stratum -> unit ids in file order
    for r in rows:
        unit = r["pair_id"] if pairs else r["text_id"]
        stratum = ":".join(r["pair_id"].split(":")[1:3]) if pairs else r["dialect"]
        if unit not in units[stratum]:
            units[stratum].append(unit)
    rng = random.Random(seed)
    keep: set[str] = set()
    for stratum in sorted(units):
        k = len(units[stratum]) * fraction
        if abs(k - round(k)) > 1e-9:
            sys.exit(f"stratum {stratum}: {len(units[stratum])} units x {fraction} is not whole")
        keep.update(rng.sample(units[stratum], round(k)))
    return [r for r in rows if (r["pair_id"] if pairs else r["text_id"]) in keep]


def main() -> None:
    """Read, draw, write the subset and its sidecar; print counts."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    sub = subsample(rows, args.fraction, args.seed)
    if args.out.exists():
        sys.exit(f"{args.out} exists; not overwritten")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in sub:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts: dict[str, int] = defaultdict(int)
    for r in sub:
        counts[r["dialect"]] += 1
    side = {"input": args.data.as_posix(), "input_sha256": sha256(args.data), "fraction": args.fraction,
            "seed": args.seed, "rows_in": len(rows), "rows_out": len(sub), "per_dialect": dict(sorted(counts.items())),
            "output_sha256": sha256(args.out), "script": "src/data/subsample_synthetic.py"}
    Path(str(args.out) + ".subsample.json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    print(f"{args.out.name}: {len(sub)} of {len(rows)}; per dialect {side['per_dialect']}")


if __name__ == "__main__":
    main()
