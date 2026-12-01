"""SR14: what the retrieved examples look like (no model, seconds on CPU).

Reads the neighbour files of src.sentiment.retrieval and the EESA splits and reports, per retriever,
split and k:
  same_label     mean share of a query's k examples that carry the query's gold label
                 (all queries, and per gold class)
  knn_accuracy   accuracy of a majority vote over the k example labels, with no LLM
                 (ties go to the class of the most similar tied example); the "copy the examples" reference
  no_gold        share of queries with no example of their gold class
  example_mix    class shares of all shown examples (train: see `train_mix`)
  train_used     share of the train pool that is shown to at least one query
  top_score      mean similarity score of the most similar example (cosine for e5 / openai, BM25 score for bm25)
and the overlap of the example sets between retrievers (mean Jaccard per query).

The gold labels of dev and test are used for these statistics only; nothing here chooses k or a retriever.

Output: results/quality/sentiment/sr14_eesa_retrieval_stats.json

Usage:
  python -m src.sentiment.retrieval_stats
  python -m src.sentiment.retrieval_stats --limit 30     # tiny-subset mode: first 30 queries per split
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

DATA = Path("data/processed/sentiment")
RETRIEVAL_DIR = DATA / "retrieval" / "eesa"
OUT = Path("results/quality/sentiment/sr14_eesa_retrieval_stats.json")
# Retriever tag -> neighbour file (numpy search; FAISS differs only on score ties, see retrieval_log.json).
NEIGHBOURS = {"openai": "neighbours_openai_numpy.json", "bm25": "neighbours_bm25_bm25.json",
              "e5": "neighbours_e5_numpy.json"}
CLASSES = ("NEG", "NEU", "POS")
KS = (4, 8, 16)
SPLITS = ("dev", "test")


def labels_of(split: str) -> dict[str, str]:
    """text_id -> gold sentiment of one EESA split."""
    with open(DATA / f"eesa_{split}.jsonl", encoding="utf-8") as f:
        return {r["text_id"]: r["sentiment"] for r in map(json.loads, f)}


def vote(example_labels: list[str]) -> str:
    """Majority class of the examples (most similar first); ties go to the most similar tied example."""
    counts = Counter(example_labels)
    top = max(counts.values())
    return next(lab for lab in example_labels if counts[lab] == top)


def stats(neighbours: dict[str, list], gold: dict[str, str], train: dict[str, str], k: int) -> dict:
    """The statistics of one retriever, split and k."""
    same = {c: [] for c in CLASSES}
    hits, no_gold, shown, used, top = 0, 0, Counter(), set(), []
    for qid, neigh in neighbours.items():
        labs = [train[tid] for tid, _ in neigh[:k]]
        g = gold[qid]
        same[g].append(labs.count(g) / k)
        hits += vote(labs) == g
        no_gold += g not in labs
        shown.update(labs)
        used.update(tid for tid, _ in neigh[:k])
        top.append(neigh[0][1])
    n = len(neighbours)
    every = [v for c in CLASSES for v in same[c]]
    return {"queries": n,
            "same_label": 100 * sum(every) / n,
            "same_label_per_class": {c: 100 * sum(same[c]) / len(same[c]) for c in CLASSES if same[c]},
            "knn_accuracy": 100 * hits / n,
            "no_gold": 100 * no_gold / n,
            "example_mix": {c: 100 * shown[c] / (n * k) for c in CLASSES},
            "train_used": 100 * len(used) / len(train),
            "top_score": sum(top) / n}


def main() -> None:
    """Compute the retrieval statistics and write the JSON."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="tiny-subset mode: first N queries per split")
    args = p.parse_args()

    train = labels_of("train")
    gold = {s: labels_of(s) for s in SPLITS}
    neigh = {}
    for tag, name in NEIGHBOURS.items():
        with open(RETRIEVAL_DIR / name, encoding="utf-8") as f:
            neigh[tag] = json.load(f)
        if args.limit is not None:
            neigh[tag] = {s: dict(list(neigh[tag][s].items())[:args.limit]) for s in SPLITS}

    out: dict = {"train_texts": len(train),
                 "train_mix": {c: 100 * sum(v == c for v in train.values()) / len(train) for c in CLASSES},
                 "limit": args.limit, "retrievers": {}, "overlap_jaccard": {}}
    for tag in NEIGHBOURS:
        out["retrievers"][tag] = {s: {str(k): stats(neigh[tag][s], gold[s], train, k) for k in KS} for s in SPLITS}
    # How much two retrievers show the same examples: mean Jaccard of the two k-sets per query.
    for a, b in combinations(NEIGHBOURS, 2):
        out["overlap_jaccard"][f"{a}_vs_{b}"] = {s: {} for s in SPLITS}
        for s in SPLITS:
            for k in KS:
                values = []
                for qid in neigh[a][s]:
                    x = {t for t, _ in neigh[a][s][qid][:k]}
                    y = {t for t, _ in neigh[b][s][qid][:k]}
                    values.append(len(x & y) / len(x | y))
                out["overlap_jaccard"][f"{a}_vs_{b}"][s][str(k)] = sum(values) / len(values)

    path = OUT if args.limit is None else OUT.with_name(f"{OUT.stem}_limit{args.limit}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for tag in NEIGHBOURS:
        for s in SPLITS:
            for k in KS:
                r = out["retrievers"][tag][s][str(k)]
                print(f"{tag:6} {s:4} k={k:2}  same label {r['same_label']:.1f}%  kNN vote {r['knn_accuracy']:.2f}  "
                      f"no gold example {r['no_gold']:.1f}%  train used {r['train_used']:.1f}%")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
