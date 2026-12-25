"""Quality measures of the synthetic dialect sets (MADAR MA1, D-043), with the real MA1 reference.

The dialect counterpart of src/sentiment/measure_quality.py: same measures, same sample size and
seeds, so the rows compare. All on the selected sets (the texts used for training) unless stated:
  imbalance      largest / smallest count over the requested regions (full set)
  msa_share      share of texts with Sentence-ALDi below 0.11 (the universal cut-off)
  dialectness    mean Sentence-ALDi (0 = MSA, 1 = strongly dialectal)
  mtld           lexical diversity (MTLD) on a seeded sample of `n` texts
  topic_spread   number of the 30 topics (k-means on E5 embeddings of MA1 train) that receive at
                 least 1% of a sample of `n` texts
  vendi          Vendi score of the E5 embeddings of the same sample
  repeats        share of the raw generated texts that are exact or near duplicates (from the
                 filter statistics, before filtering); real: duplicates within its sample
  fidelity       share of texts whose region, as predicted by the DR01 classifiers of one BERT
                 (seeds 42/43/44, mean of the class probabilities; trained on real MA1 train only),
                 equals the requested region; with the full wrong-dialect table (requested region ->
                 judged region). Real row: the same classifiers' accuracy on MA1 dev.
A proxy: the judges make errors (see the real row). TODO: LahjatBERT cl_cardinality as second judge.
MA1 test is not used.

Outputs: results/quality/dialect/<set>_quality.json and .md

Usage:
  python -m src.quality.measure_dialect_sets --set dg01_madar
  python -m src.quality.measure_dialect_sets --set dg01_madar --n 300        # tiny mode
  python -m src.quality.measure_dialect_sets --set dg01_madar2k --filter-set dg01_madar \
      --real data/processed/dialect/madar_train_2000.jsonl --n 720            # subsets of the 2,000-text runs (D-045)
--real changes only the reference row; the 30 topics are always fitted on MA1 train. --filter-set names the
set whose filter statistics give `repeats` (a subset has the repeats of the set it was drawn from).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.data.build_dataset import git_commit, sha256
from src.filtering.dedup import dedup_key, exact_duplicates, near_duplicates_within
from src.quality.lexical import mtld, tokenize

GENERATOR_NAMES = {"fanar": "Fanar-1-9B", "qwen3": "Qwen3-8B", "aya": "Aya-Expanse-8B"}
CLASSES = ["EGY", "GLF", "IRQ", "LEV", "MGH"]
TRAIN, DEV = Path("data/processed/dialect/madar_train.jsonl"), Path("data/processed/dialect/madar_dev.jsonl")
SYN, OUT = Path("data/synthetic/dialect"), Path("results/quality/dialect")
CACHE = Path("D:/Thesis/models")
ALDI_CUTOFF = 0.11


def read(path: Path) -> list[dict]:
    """JSONL records with text."""
    with open(path, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r.get("text")]


def vendi(emb: np.ndarray) -> float:
    """Vendi score of L2-normalized embeddings (as in src/quality/measure.py)."""
    eig = np.linalg.eigvalsh(emb.T @ emb / len(emb))
    eig = eig[eig > 1e-12]
    return float(np.exp(-(eig * np.log(eig)).sum()))


def judge_probs(texts: list[str], device: str, judges: list[Path]) -> np.ndarray:
    """Mean region probabilities of the judge classifiers."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.sentiment.common import predict_logits
    total = np.zeros((len(texts), len(CLASSES)))
    for path in judges:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
        assert [model.config.id2label[i] for i in range(len(CLASSES))] == CLASSES
        total += torch.softmax(torch.from_numpy(predict_logits(model, tok, texts, 128, device)), -1).numpy()
        del model
    return total / len(judges)


def main() -> None:
    """Measure every generator's set and the real reference; write JSON and a Markdown table."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="set tag, e.g. dg01_madar (files <tag>_<generator>.selected.jsonl)")
    p.add_argument("--generators", nargs="+", default=list(GENERATOR_NAMES))
    p.add_argument("--judge", default="marbert", help="BERT tag of the DR01 judge runs (dr01_madar_<tag>_seed{42,43,44})")
    p.add_argument("--n", type=int, default=3000, help="sample size for the size-dependent measures")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--real", type=Path, default=TRAIN, help="real reference row (default MA1 train)")
    p.add_argument("--filter-set", default=None, help="set tag of the filter statistics (default --set)")
    args = p.parse_args()
    started, tag = time.time(), args.set
    judges = [Path(f"results/dialect/runs/dr01_madar_{args.judge}_seed{s}/model") for s in (42, 43, 44)]
    train, dev = read(TRAIN), read(DEV)
    if args.n < 500:   # tiny mode
        train, dev = random.Random(args.seed).sample(train, 2000), dev[:300]
    real = train if args.real == TRAIN else read(args.real)
    sets = {"real": {"name": "MA1 real (reference)" if args.real == TRAIN else f"real reference ({args.real.name})", "all": real}}
    for g in args.generators:
        sets[g] = {"name": GENERATOR_NAMES[g], "all": read(SYN / f"{tag}_{g}.selected.jsonl")}
    for s in sets.values():
        s["sample"] = random.Random(args.seed).sample(s["all"], min(args.n, len(s["all"])))

    from src.quality.scorers import ALDiScorer, E5Embedder
    aldi = ALDiScorer(CACHE, args.device)
    for s in sets.values():
        sc = np.asarray(aldi.score([r["text"] for r in s["all"]]))
        s["msa_share"], s["dialectness"] = float((sc < ALDI_CUTOFF).mean()), float(sc.mean())
    del aldi

    from sklearn.cluster import KMeans
    e5 = E5Embedder(CACHE, args.device)
    km = KMeans(n_clusters=30, n_init=10, random_state=args.seed).fit(e5.embed([r["text"] for r in train]))
    for s in sets.values():
        emb = e5.embed([r["text"] for r in s["sample"]]).astype(np.float64)
        counts = Counter(km.predict(emb.astype(np.float32)))
        s["topic_spread"] = sum(1 for c in counts.values() if c >= 0.01 * len(emb))
        s["vendi"] = vendi(emb)
    del e5

    for key, s in sets.items():
        s["mtld"] = mtld([t for r in s["sample"] for t in tokenize(r["text"])])
        s["words_mean"] = float(np.mean([len(r["text"].split()) for r in s["all"]]))
        counts = Counter(r["dialect"] for r in s["all"])
        s["imbalance"] = max(counts.values()) / max(1, min(counts.get(c, 0) for c in CLASSES))
        if key == "real":
            keys = [dedup_key(r["text"]) for r in s["sample"]]
            s["repeats"] = len(set(exact_duplicates(keys)) | set(near_duplicates_within(keys, 0.8, 5))) / len(keys)
        else:
            with open(f"results/filtering/{args.filter_set or tag}_{key}.json", encoding="utf-8") as f:
                flt = json.load(f)
            rb = flt["rejected_by_first_failing_check"]
            s["repeats"] = (rb.get("exact_dup_within", 0) + rb.get("near_dup_within", 0)) / flt["n_in"]
        recs = dev if key == "real" else s["all"]
        pred = judge_probs([r["text"] for r in recs], args.device, judges).argmax(-1)
        gold = [CLASSES.index(r["dialect"]) for r in recs]
        s["fidelity"] = float(np.mean(pred == np.asarray(gold)))
        table = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        for g_, p_ in zip(gold, pred):
            table[g_, p_] += 1
        s["fidelity_per_class"] = {c: float(table[i, i] / max(1, table[i].sum())) for i, c in enumerate(CLASSES)}
        s["requested_rows_judged_cols"] = table.tolist()

    cols = ["imbalance", "msa_share", "dialectness", "mtld", "topic_spread", "vendi", "repeats", "fidelity", "words_mean"]
    out = {"set": tag, "corpus": "MADAR MA1", "n_sample": args.n, "seed": args.seed, "aldi_cutoff": ALDI_CUTOFF, "classes": CLASSES,
           "judges": [str(j) for j in judges],
           "sets": {k: {c: s[c] for c in cols + ["fidelity_per_class", "requested_rows_judged_cols"]} | {"name": s["name"], "n": len(s["all"])}
                    for k, s in sets.items()},
           "inputs": {g: sha256(SYN / f"{tag}_{g}.selected.jsonl") for g in args.generators} | {"train": sha256(TRAIN), "real": sha256(args.real), "dev": sha256(DEV)},
           "git_commit": git_commit(), "seconds": round(time.time() - started), "finished": time.strftime("%Y-%m-%d %H:%M")}
    suffix = f"_n{args.n}" if args.n < 1000 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{tag}_quality{suffix}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    md = [f"# Quality of {tag} (MADAR MA1)", "", "Generated by `python -m src.quality.measure_dialect_sets`. Do not edit by hand. "
          f"Fidelity judge: DR01 {args.judge}, seeds 42/43/44 (real row: accuracy on MA1 dev).", "",
          "| Set | Texts | Imbalance | MSA share | Dialectness | MTLD | Topic spread (of 30) | Vendi | Repeats | Fidelity | Words |", "|" + "---|" * 11]
    for s in out["sets"].values():
        md.append(f"| {s['name']} | {s['n']:,} | {s['imbalance']:.2f} | {100 * s['msa_share']:.1f}% | {s['dialectness']:.3f} | {s['mtld']:.1f} | "
                  f"{s['topic_spread']} | {s['vendi']:.1f} | {100 * s['repeats']:.1f}% | {100 * s['fidelity']:.1f}% | {s['words_mean']:.1f} |")
    for s in out["sets"].values():
        md += ["", f"## {s['name']}: requested region (rows) against judged region (columns)", "", "| | " + " | ".join(CLASSES) + " | Confirmed |", "|" + "---|" * 7]
        md += [f"| {c} | " + " | ".join(map(str, row)) + f" | {100 * s['fidelity_per_class'][c]:.1f}% |" for c, row in zip(CLASSES, s["requested_rows_judged_cols"])]
    with open(OUT / f"{tag}_quality{suffix}.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md[4:11]))


if __name__ == "__main__":
    sys.exit(main())
