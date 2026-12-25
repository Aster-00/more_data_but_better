"""Quality measures of the SG01 / SG02 synthetic sentiment sets, with a real S1 reference (decision SD-005).

Measures (definitions agreed with Ammar, 2026-10-17); all on the selected sets (the texts used
for training) unless stated:
  imbalance        largest / smallest count over the 12 variety x sentiment cells (full set)
  msa_share        share of dialect-cell texts (egypt/gulf/levant) with ALDi below a cutoff; the
                   cutoff is the ALDi value that best separates msa from dialect tweets in S1 train
                   (max balanced accuracy)
  dialectness      mean ALDi (Sentence-ALDi, 0 = MSA, 1 = strongly dialectal) of the dialect-cell texts
  mtld             lexical diversity (MTLD, whitespace tokens), on a seeded sample of `n` texts
  topic_spread     number of the 30 topics (k-means on E5 embeddings of S1 train) that receive at
                   least 1% of a sample of `n` texts
  vendi            Vendi score of the E5 embeddings of the same sample
  repeats          share of the raw generated texts that are exact or near duplicates (from the
                   filter statistics; before filtering)
  fidelity         share of texts whose sentiment, as predicted by the SR01 MARBERT classifiers
                   (seeds 42/43/44, mean of the class probabilities; trained on real data only),
                   equals the requested sentiment
Real reference row: a seeded sample of `n` S1 train tweets (msa/egypt/gulf/levant) for the
label-free measures; imbalance over all of S1 train; repeats = near/exact duplicates in that
sample; fidelity = the same classifiers' accuracy on S1 dev (on train it would be in-sample).
The official test set is not used. Size-dependent measures use equal-size samples.

Outputs: results/quality/sentiment/<set>_quality.json; then the combined table
docs/sentiment/datasets/{AsSarcasm-V2,EESA}/dataset_quality.csv and dataset_quality.md are rebuilt (src.sentiment.summarize_quality)
(<set> = sg01, the default, sg02, sg03, sg03r, sg04 or sg04pn: same measures, k-means seed and sample seed, so rows compare).

EESA sets (sg01_eesa, sg03_eesa, sg03r_eesa; D-032) use the EESA corpus instead of S1: EESA train as the real
reference and for the 30 topics, EESA dev for the real fidelity, the SR01-EESA MARBERT classifiers as the judge,
and the fixed MSA cut-off of the universal matrix (ALDi 0.11), because EESA has no MSA label to fit one on.
Imbalance is over the requested cells only (EESA has one variety).

Usage:
  python -m src.sentiment.measure_quality
  python -m src.sentiment.measure_quality --set sg02
  python -m src.sentiment.measure_quality --n 300        # tiny mode
  python -m src.sentiment.measure_quality --set sg01_ar2k --filter-set sg01 --n 720 \
      --real data/processed/sentiment/arsarcasm_v2_train2k.jsonl     # subsets of the 2,000-text runs (D-046)
--real changes only the reference row (topics are always fitted on the corpus's train set), uses the fixed MSA
cut-off 0.11 and turns tiny mode off. --filter-set names the set whose filter statistics give `repeats`.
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

GENERATOR_NAMES = {"jais2": "Jais-2-8B", "fanar": "Fanar-1-9B", "qwen3": "Qwen3-8B", "aya": "Aya-Expanse-8B"}
# Generators per synthetic set (SG02 without Jais-2, SD-006).
SET_GENERATORS = {"sg01": ["jais2", "fanar", "qwen3", "aya"], "sg02": ["fanar", "qwen3", "aya"],
                  "sg03": ["fanar", "qwen3", "aya"], "sg03r": ["fanar", "qwen3", "aya"],
                  "sg04": ["fanar", "qwen3", "aya"], "sg04pn": ["fanar", "qwen3", "aya"],
                  "sg01_eesa": ["fanar", "qwen3", "aya"], "sg03_eesa": ["fanar", "qwen3", "aya"],
                  "sg03r_eesa": ["fanar", "qwen3", "aya"],
                  "sg02_eesa": ["fanar", "qwen3", "aya"], "sg02r_eesa": ["fanar", "qwen3", "aya"],  # D-034
                  # Matrix-language pilot (D-037): dialect matrix, English matrix, no matrix instruction.
                  "sg03dm_eesa": ["fanar", "qwen3", "aya"], "sg03em_eesa": ["fanar", "qwen3", "aya"],
                  "sg03nm_eesa": ["fanar", "qwen3", "aya"],
                  "sg03dm3_eesa": ["fanar", "qwen3", "aya"],   # dialect matrix, prompt v3
                  # Dislike comments (D-038): targeted (8-epoch dev errors as examples) and random control.
                  "sg04_eesa": ["fanar", "qwen3", "aya"], "sg04r_eesa": ["fanar", "qwen3", "aya"],
                  # Steered sets on EESA (D-041): vectors (SVG) and neurons (SNG); SVG03 only where its layer differs.
                  "svg02_eesa": ["fanar", "qwen3", "aya"], "svg03_eesa": ["qwen3"],
                  "sng01_eesa": ["fanar", "qwen3", "aya"], "sng02_eesa": ["fanar", "qwen3", "aya"],
                  "sng06_eesa": ["qwen3"],
                  # 18% subsets for the 2,000-text ArSarcasm-v2 runs (D-046).
                  **{f"{s}_ar2k": ["fanar", "qwen3", "aya"] for s in ("sg01", "sg02", "sg03", "sg03r")}}
# Minimal-pair sets request only some variety x sentiment cells (e.g. no msa complaints); their
# imbalance is over the requested (non-empty) cells only.
PAIR_SETS = {"sg03", "sg03r", "sg04", "sg04pn", "sg03_eesa", "sg03r_eesa", "sg03_ar2k", "sg03r_ar2k"}
VARIETIES, SENTIMENTS = ["msa", "egypt", "gulf", "levant"], ["NEG", "NEU", "POS"]
DIALECTS = {"egypt", "gulf", "levant"}
TRAIN = Path("data/processed/sentiment/arsarcasm_v2_train.jsonl")
DEV = Path("data/processed/sentiment/arsarcasm_v2_dev.jsonl")
SYN = Path("data/synthetic/sentiment")
CLASSIFIERS = [Path(f"results/sentiment/runs/sr01_marbert_seed{s}/model") for s in (42, 43, 44)]
# Corpus of each set: real reference, judge and MSA cut-off (None = fitted on msa vs dialect labels).
CORPORA = {
    "ArSarcasm-v2": {"train": TRAIN, "dev": DEV, "classifiers": CLASSIFIERS, "real_name": "S1 real (reference)",
                     "varieties": VARIETIES, "aldi_cutoff": None},
    "EESA": {"train": Path("data/processed/sentiment/eesa_train.jsonl"), "dev": Path("data/processed/sentiment/eesa_dev.jsonl"),
             "classifiers": [Path(f"results/sentiment/runs/sr01_eesa_marbert_seed{s}/model") for s in (42, 43, 44)],
             "real_name": "EESA real (reference)", "varieties": ["egypt"], "aldi_cutoff": 0.11},
}


def corpus_of(tag: str) -> str:
    """Corpus a synthetic set was generated for (EESA sets end in _eesa, D-032)."""
    return "EESA" if tag.endswith("_eesa") else "ArSarcasm-v2"
CACHE = Path("F:/Thesis/models")


def read(path: Path) -> list[dict]:
    """JSONL records with text."""
    with open(path, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r.get("text")]


def cell(r: dict) -> tuple[str, str]:
    """(variety, sentiment) of a real or synthetic record."""
    c = r.get("controls")
    return (c["variety"], c["sentiment"]) if c else (r["dialect"], r["sentiment"])


def aldi_cutoff(scores: np.ndarray, is_msa: np.ndarray) -> float:
    """ALDi value that best separates real msa from dialect tweets (max balanced accuracy)."""
    best, best_t = -1.0, 0.5
    for t in np.unique(np.round(scores, 3)):
        bal = ((scores[is_msa] < t).mean() + (scores[~is_msa] >= t).mean()) / 2
        if bal > best:
            best, best_t = bal, float(t)
    return best_t


def vendi(emb: np.ndarray) -> float:
    """Vendi score of L2-normalized embeddings (as in src/quality/measure.py)."""
    eig = np.linalg.eigvalsh(emb.T @ emb / len(emb))
    eig = eig[eig > 1e-12]
    return float(np.exp(-(eig * np.log(eig)).sum()))


def sentiment_probs(texts: list[str], device: str, classifiers: list[Path] = CLASSIFIERS) -> np.ndarray:
    """Mean class probabilities (NEG/NEU/POS) of the three SR01 (or SR01-EESA) MARBERT seeds."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.sentiment.common import predict_logits
    total = np.zeros((len(texts), len(SENTIMENTS)))
    for path in classifiers:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
        total += torch.softmax(torch.from_numpy(predict_logits(model, tok, texts, 128, device)), -1).numpy()
        del model
    return total / len(classifiers)


def main() -> None:
    """Measure every generator's set of one synthetic run and the real reference; write JSON and tables."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=3000, help="sample size for the size-dependent measures")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", default="sg01", choices=sorted(SET_GENERATORS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--generators", nargs="+", default=None,
                   help="measure only these generators of the set (a set generated in stages, D-037)")
    p.add_argument("--real", type=Path, default=None, help="real reference row from this file")
    p.add_argument("--filter-set", default=None, help="set whose filter statistics give `repeats`")
    args = p.parse_args()
    started = time.time()
    tag = args.set
    GENERATORS = {g: GENERATOR_NAMES[g] for g in SET_GENERATORS[tag] if not args.generators or g in args.generators}
    corpus = CORPORA[corpus_of(tag)]

    # Real data: the corpus's train set (S1: restricted to the four varieties used for generation).
    train = [r for r in read(corpus["train"]) if r["dialect"] in corpus["varieties"]]
    dev = [r for r in read(corpus["dev"]) if r["dialect"] in corpus["varieties"]]
    # Tiny mode (--n < 1000): fewer real texts for the cutoff, the topics and the dev fidelity.
    if args.n < 1000 and not args.real:
        train, dev = random.Random(args.seed).sample(train, 2000), dev[:300]
    real = [r for r in read(args.real) if r["dialect"] in corpus["varieties"]] if args.real else train
    sets = {"real": {"name": corpus["real_name"], "all": real,
                     "sample": random.Random(args.seed).sample(real, min(args.n, len(real)))}}
    for g, name in GENERATORS.items():
        sel = read(SYN / f"{tag}_{g}.selected.jsonl")
        sets[g] = {"name": name, "all": sel, "sample": random.Random(args.seed).sample(sel, min(args.n, len(sel)))}

    # ALDi: cutoff from S1 train (msa vs dialect labels), then scores for every set's dialect cells.
    from src.quality.scorers import ALDiScorer, E5Embedder
    aldi = ALDiScorer(CACHE, args.device)
    if corpus["aldi_cutoff"] is None and not args.real:
        train_aldi = np.asarray(aldi.score([r["text"] for r in train]))
        cutoff = aldi_cutoff(train_aldi, np.asarray([r["dialect"] == "msa" for r in train]))
        print(f"ALDi cutoff {cutoff} (from S1 train)", flush=True)
    else:
        cutoff = corpus["aldi_cutoff"] or 0.11
        print(f"ALDi cutoff {cutoff} (fixed, universal matrix)", flush=True)
    for s in sets.values():
        dia = [r["text"] for r in s["all"] if cell(r)[0] in DIALECTS]
        sc = np.asarray(aldi.score(dia))
        s["msa_share"], s["dialectness"] = float((sc < cutoff).mean()), float(sc.mean())
    del aldi

    # E5: 30 topics from S1 train, then topic spread and Vendi on each sample.
    from sklearn.cluster import KMeans
    e5 = E5Embedder(CACHE, args.device)
    km = KMeans(n_clusters=30, n_init=10, random_state=args.seed).fit(e5.embed([r["text"] for r in train]))
    for s in sets.values():
        emb = e5.embed([r["text"] for r in s["sample"]]).astype(np.float64)
        counts = Counter(km.predict(emb.astype(np.float32)))
        s["topic_spread"] = sum(1 for c in counts.values() if c >= 0.01 * len(emb))
        s["vendi"] = vendi(emb)
    del e5

    # Lexical diversity on the samples; imbalance over the full sets.
    for s in sets.values():
        s["mtld"] = mtld([t for r in s["sample"] for t in tokenize(r["text"])])
        cells = Counter(cell(r) for r in s["all"])
        counts = [cells.get((v, c), 0) for v in VARIETIES for c in SENTIMENTS]
        if (tag in PAIR_SETS and s is not sets["real"]) or corpus_of(tag) == "EESA":
            counts = [c for c in counts if c]
        s["imbalance"] = max(counts) / max(1, min(counts))

    # Repeats: synthetic from the filter statistics (raw output); real from duplicates in its sample.
    for g in GENERATORS:
        f = json.load(open(f"results/filtering/{args.filter_set or tag}_{g}.json", encoding="utf-8"))
        rb = f["rejected_by_first_failing_check"]
        sets[g]["repeats"] = (rb["exact_dup_within"] + rb["near_dup_within"]) / f["n_in"]
    keys = [dedup_key(r["text"]) for r in sets["real"]["sample"]]
    sets["real"]["repeats"] = len(set(exact_duplicates(keys)) | set(near_duplicates_within(keys, 0.8, 5))) / len(keys)

    # Fidelity: SR01 MARBERT ensemble agrees with the requested label (real: accuracy on S1 dev).
    for key, s in sets.items():
        recs = dev if key == "real" else s["all"]
        pred = sentiment_probs([r["text"] for r in recs], args.device, corpus["classifiers"]).argmax(-1)
        s["fidelity"] = float(np.mean([SENTIMENTS[k] == cell(r)[1] for k, r in zip(pred, recs)]))
        s["fidelity_per_class"] = {c: float(np.mean([SENTIMENTS[k] == c for k, r in zip(pred, recs) if cell(r)[1] == c]))
                                   for c in SENTIMENTS}

    # Write JSON and tables.
    cols = ["imbalance", "msa_share", "dialectness", "mtld", "topic_spread", "vendi", "repeats", "fidelity"]
    out = {"set": tag, "corpus": corpus_of(tag), "n_sample": args.n, "seed": args.seed, "aldi_cutoff": cutoff, "real_file": str(args.real or corpus["train"]),
           "sets": {k: {c: s[c] for c in cols + ["fidelity_per_class"]} | {"name": s["name"], "n": len(s["all"])}
                    for k, s in sets.items()},
           "inputs": {k: sha256(SYN / f"{tag}_{k}.selected.jsonl") for k in GENERATORS} | {"train": sha256(corpus["train"]), "dev": sha256(corpus["dev"])},
           "git_commit": git_commit(), "seconds": round(time.time() - started), "finished": time.strftime("%Y-%m-%d %H:%M")}
    Path("results/quality/sentiment").mkdir(parents=True, exist_ok=True)
    with open(f"results/quality/sentiment/{tag}_quality.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    # The tables are the combined dataset table (Ammar, 2026-10-31: no separate table per set).
    from src.sentiment import summarize_quality
    summarize_quality.main()

if __name__ == "__main__":
    sys.exit(main())
