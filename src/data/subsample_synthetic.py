"""Draw a stratified fraction of a selected synthetic set (records copied unchanged).

    python -m src.data.subsample_synthetic --data data/synthetic/dialect/dg01_madar_aya.selected.jsonl \
        --fraction 0.25 --seed 42 --out data/synthetic/dialect/dg01_madar2k_aya.selected.jsonl

Plain sets are stratified by `dialect`. Pair sets (records with `pair_id`) keep whole pairs, stratified by
pair type and direction (`pair_id` = <set>:<pair_type>:<A-side region>:<n>), so the region mix and the pair
plan keep their proportions. Every stratum must divide exactly.
--sentiment (ArSarcasm-v2 sets, SR0x-2k): plain sets are stratified by `dialect` x `sentiment`; pair sets by
pair type and, inside a pair type, by variety, both with the largest-remainder rule. A sidecar <out>.subsample.json records the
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


def largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Whole shares of `total` in proportion to `sizes` (ties: alphabetical)."""
    exact = {k: total * n / sum(sizes.values()) for k, n in sizes.items()}
    out = {k: int(v + 1e-9) for k, v in exact.items()}
    for k in sorted(sizes, key=lambda k: (out[k] - exact[k], k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def subsample_sentiment(rows: list[dict], fraction: float, seed: int) -> list[dict]:
    """Seeded draw for the sentiment sets: dialect x sentiment cells, or whole pairs by pair type and variety."""
    pairs = all("pair_id" in r for r in rows)
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))   # group -> variety -> unit ids
    seen: set[str] = set()
    for r in rows:
        unit = r["pair_id"] if pairs else r["text_id"]
        if unit in seen:
            continue
        seen.add(unit)
        group = r["pair_id"].split(":")[1] if pairs else f"{r['dialect']}:{r['sentiment']}"
        groups[group][r["dialect"]].append(unit)
    rng = random.Random(seed)
    keep: set[str] = set()
    sizes = {g: sum(len(u) for u in v.values()) for g, v in groups.items()}
    total = sum(sizes.values()) * fraction
    if abs(total - round(total)) > 1e-9:
        sys.exit(f"{sum(sizes.values())} units x {fraction} is not whole")
    per_group = largest_remainder(sizes, round(total))
    for group in sorted(groups):
        share = largest_remainder({v: len(u) for v, u in groups[group].items()}, per_group[group])
        for v in sorted(groups[group]):
            keep.update(rng.sample(groups[group][v], share[v]))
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
    p.add_argument("--sentiment", action="store_true", help="stratify a sentiment set (see above)")
    args = p.parse_args()
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    sub = (subsample_sentiment if args.sentiment else subsample)(rows, args.fraction, args.seed)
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
    if args.sentiment:
        cells: dict[str, int] = defaultdict(int)
        for r in sub:
            cells[f"{r['dialect']}:{r['sentiment']}"] += 1
        side["per_cell"] = dict(sorted(cells.items()))
    Path(str(args.out) + ".subsample.json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    print(f"{args.out.name}: {len(sub)} of {len(rows)}; per dialect {side['per_dialect']}")


if __name__ == "__main__":
    main()
