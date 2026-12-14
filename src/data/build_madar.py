"""Build class-balanced train, dev and test files from MADAR Corpus-26 (data version MA1).

MADAR Corpus-26 (Bouamor et al., LREC 2018) has 2,000 sentences, each translated into 25 city
dialects, with the official MADAR shared-task split by sentence (1,600 train, 200 dev, 200 test).
This script groups cities into classes (config "classes") and keeps `per_class` sentences per class,
shared equally between the cities of the class (Ammar, 2026-12-14):

  - Every sentence is used once per class, in the version of one city of that class. So no sentence
    is repeated inside a class, and the classes are parallel: the same 2,000 sentences in each.
  - Which city: inside each official split the sentences are put in hash order
    (sha256 of "<seed>:<class>:<sentence id>") and dealt to the class's cities in turn, so every
    split has the same number per city (to within one sentence).
  - The split is the official one, by sentence, so no sentence is in two splits in any dialect.
  - Text is kept exactly as in the corpus (no cleaning, no normalisation).

Outputs:
  data/processed/dialect/madar_{train,dev,test}.jsonl
  configs/dialect/madar_v1_split.tsv        (record id, split, class, city, sentence id; no text)
  results/data_stats/madar_stats_v1.json

Usage:
  python -m src.data.build_madar
  python -m src.data.build_madar --limit 300     # tiny mode: first 300 sentences per city, .limit300 suffix
  python -m src.data.build_madar --check         # rebuild in memory and compare with the files on disk
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from src.data.build_dataset import git_commit, sha256

OUT_DIR = Path("data/processed/dialect")
STATS_DIR = Path("results/data_stats")


def read_city(raw_dir: Path, city: str, keep: set[str], limit: int | None) -> dict[str, tuple[str, str]]:
    """Sentence id -> (official split, text) for the Corpus-26 rows of one city file, in sentence-id order."""
    with open(raw_dir / f"MADAR.corpus.{city}.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    rows = sorted((r for r in rows if r["split"] in keep), key=lambda r: int(r["sentID.BTEC"]))
    return {r["sentID.BTEC"]: (r["split"], r["sent"]) for r in rows[:limit]}


def build(cfg: dict, limit: int | None) -> tuple[dict[str, list[dict]], dict]:
    """All records by split, plus the raw-file hashes."""
    raw_dir, records, raw_hashes = Path(cfg["raw_dir"]), {"train": [], "dev": [], "test": []}, {}
    for cls, cities in cfg["classes"].items():
        data = {c: read_city(raw_dir, c, set(cfg["splits"]), limit) for c in cities}
        raw_hashes.update({c: sha256(raw_dir / f"MADAR.corpus.{c}.tsv") for c in cities})
        ids = set(data[cities[0]])
        assert all(set(d) == ids for d in data.values()), f"{cls}: cities do not share the same sentences"
        if limit is None:
            assert len(ids) == cfg["per_class"], f"{cls}: {len(ids)} sentences, expected {cfg['per_class']}"
        for official, split in cfg["splits"].items():
            part = sorted((s for s in ids if data[cities[0]][s][0] == official),
                          key=lambda s: hashlib.sha256(f"{cfg['seed']}:{cls}:{s}".encode()).hexdigest())
            for i, s in enumerate(part):
                city = cities[i % len(cities)]
                assert data[city][s][0] == official
                records[split].append({"text_id": f"madar_{city}_{s}", "text": data[city][s][1], "source": "real", "origin": "MADAR-26",
                                       "split": split, "dialect": cls, "city": city, "sentence_id": s, "cleaning": []})
    for rows in records.values():
        rows.sort(key=lambda r: hashlib.sha256(f"{cfg['seed']}:{r['text_id']}".encode()).hexdigest())
    return records, raw_hashes


def dump(rows: list[dict]) -> bytes:
    """JSON lines as UTF-8 bytes with \\n line ends."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def main() -> int:
    """Build, then write or check."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/dialect/madar_v1.json"))
    p.add_argument("--limit", type=int, default=None, help="tiny mode: first N sentences of every city file")
    p.add_argument("--check", action="store_true", help="write nothing; compare a fresh build with the files on disk")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    records, raw_hashes = build(cfg, args.limit)
    suffix = f".limit{args.limit}" if args.limit else ""
    stem = args.config.stem
    files = {OUT_DIR / f"madar_{s}{suffix}.jsonl": dump(rows) for s, rows in records.items()}
    manifest = "text_id\tsplit\tclass\tcity\tsentence_id\n" + "".join(
        f"{r['text_id']}\t{r['split']}\t{r['dialect']}\t{r['city']}\t{r['sentence_id']}\n"
        for s in ("train", "dev", "test") for r in sorted(records[s], key=lambda r: r["text_id"]))
    files[args.config.with_name(f"{stem}_split{suffix}.tsv")] = manifest.encode("utf-8")

    sents = {s: {r["sentence_id"] for r in rows} for s, rows in records.items()}
    assert not (sents["train"] & sents["dev"] or sents["train"] & sents["test"] or sents["dev"] & sents["test"])
    all_ids = [r["text_id"] for rows in records.values() for r in rows]
    assert len(all_ids) == len(set(all_ids))

    if args.check:
        bad = [str(path) for path, content in files.items() if not path.exists() or hashlib.sha256(content).hexdigest() != sha256(path)]
        print("check failed: " + ", ".join(bad) if bad else f"check passed: {len(files)} files identical")
        return 1 if bad else 0
    for path, content in files.items():
        if path.exists() and hashlib.sha256(content).hexdigest() != sha256(path):
            sys.exit(f"{path} exists with other content; not overwritten (a new split needs a new version name)")
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    stats = {"version": cfg["version"], "config": cfg, "limit": args.limit, "git_commit": git_commit(), "raw_sha256": raw_hashes,
             "files": {str(path).replace("\\", "/"): {"sha256": hashlib.sha256(c).hexdigest()} for path, c in files.items()},
             "splits": {s: {"n": len(rows), "per_class": dict(sorted(Counter(r["dialect"] for r in rows).items())),
                            "per_city": dict(sorted(Counter(f"{r['dialect']}/{r['city']}" for r in rows).items())),
                            "words_mean": round(sum(len(r["text"].split()) for r in rows) / max(len(rows), 1), 2)}
                        for s, rows in records.items()}}
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_DIR / f"madar_stats_v1{suffix}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    for s, v in stats["splits"].items():
        print(s, v["n"], v["per_class"])
    print("per city, train:", stats["splits"]["train"]["per_city"])
    for path, v in stats["files"].items():
        print(v["sha256"][:12], path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
