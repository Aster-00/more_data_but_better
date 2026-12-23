"""Score a trained DART dialect classifier on the dialect labels of another corpus (ArSarcasm-v2).

Nothing is trained and nothing is chosen with these scores. The other corpus has its own label names,
mapped to the classifier's classes with --map; labels without a class there (ArSarcasm-v2: msa) are
not scored, only the spread of the predictions on them is reported. A class the classifier has but
the corpus lacks (IRQ) can still be predicted, and counts as an error.

Per split: accuracy, macro F1 over the mapped classes, per-class precision / recall / F1, the
confusion table (rows gold, columns predicted), and the predictions on the unmapped labels.

Outputs: <out>/<run name>/{scores.json, scores.md, <split>_predictions.jsonl}

Usage:
  python -m src.evaluation.cross_dataset_dialect --run results/dialect/runs/dr01_dart_marbertv2_seed990 \
      --sets train=data/processed/sentiment/arsarcasm_v2_train.jsonl dev=... test=... --out results/dialect/cross/arsarcasm_v2
  ... --limit 200     # tiny mode: first 200 texts per split
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.build_dataset import git_commit, sha256
from src.sentiment.common import predict_logits

DEFAULT_MAP = {"egypt": "EGY", "gulf": "GLF", "levant": "LEV", "magreb": "MGH"}


def main() -> None:
    """Predict every split, score the mapped labels, write JSON, Markdown and predictions."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run folder with model/ and train_log.json")
    p.add_argument("--sets", nargs="+", required=True, help="name=path.jsonl pairs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label-field", default="dialect")
    p.add_argument("--map", type=json.loads, default=DEFAULT_MAP, help="JSON: corpus label -> classifier class")
    p.add_argument("--limit", type=int, default=None, help="tiny mode")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    with open(args.run / "train_log.json", encoding="utf-8") as f:
        cfg = json.load(f)["config"]
    classes = cfg["classes"]
    tokenizer = AutoTokenizer.from_pretrained(args.run / "model")
    model = AutoModelForSequenceClassification.from_pretrained(args.run / "model").to(args.device)
    assert [model.config.id2label[i] for i in range(len(classes))] == classes
    scored = [c for c in classes if c in args.map.values()]
    out_dir = args.out / (args.run.name + (f"_limit{args.limit}" if args.limit else ""))
    if out_dir.exists():
        sys.exit(f"{out_dir} exists; not overwritten")
    out_dir.mkdir(parents=True)

    t0, res = time.time(), {}
    for spec in args.sets:
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f][:args.limit]
        logits = predict_logits(model, tokenizer, [r[cfg.get("text_field", "text")] for r in rows], cfg["max_length"], args.device)
        pred = [classes[i] for i in logits.argmax(1)]
        with open(out_dir / f"{name}_predictions.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r, pr, lg in zip(rows, pred, logits):
                f.write(json.dumps({"text_id": r["text_id"], "gold_corpus_label": r[args.label_field],
                                    "gold": args.map.get(r[args.label_field]), "pred": pr,
                                    "logits": [round(float(x), 4) for x in lg]}, ensure_ascii=False) + "\n")
        pairs = [(args.map[r[args.label_field]], pr) for r, pr in zip(rows, pred) if r[args.label_field] in args.map]
        gold, pd_ = [g for g, _ in pairs], [q for _, q in pairs]
        pr_, rc, f1, sup = precision_recall_fscore_support(gold, pd_, labels=scored, zero_division=0)
        other = Counter(pr for r, pr in zip(rows, pred) if r[args.label_field] not in args.map)
        res[name] = {"path": path, "sha256": sha256(Path(path)), "n": len(rows), "n_scored": len(gold),
                     "accuracy": 100 * accuracy_score(gold, pd_), "macro_f1": 100 * float(f1.mean()),
                     "per_class": {c: {"precision": 100 * float(a), "recall": 100 * float(b), "f1": 100 * float(d), "support": int(s)}
                                   for c, a, b, d, s in zip(scored, pr_, rc, f1, sup)},
                     "confusion_rows_gold_cols_pred": confusion_matrix(gold, pd_, labels=classes).tolist(),
                     "unmapped_n": sum(other.values()), "unmapped_predictions": {c: other.get(c, 0) for c in classes}}
        print(f"{name}: {len(gold)} scored, accuracy {res[name]['accuracy']:.2f}, macro F1 {res[name]['macro_f1']:.2f}", flush=True)

    out = {"run": str(args.run), "classes": classes, "scored_classes": scored, "label_map": args.map, "sets": res,
           "git_commit": git_commit(), "seconds": round(time.time() - t0), "finished": time.strftime("%Y-%m-%d %H:%M")}
    with open(out_dir / "scores.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    md = [f"# {args.run.name} on another corpus's dialect labels", "",
          "Generated by `python -m src.evaluation.cross_dataset_dialect`. Do not edit by hand.", "",
          "| Split | Scored texts | Accuracy | Macro F1 | " + " | ".join(f"F1 {c} (n)" for c in scored) + " |", "|" + "---|" * (4 + len(scored))]
    for k, r in res.items():
        md.append(f"| {k} | {r['n_scored']:,} of {r['n']:,} | {r['accuracy']:.2f} | {r['macro_f1']:.2f} | "
                  + " | ".join(f"{r['per_class'][c]['f1']:.1f} ({r['per_class'][c]['support']})" for c in scored) + " |")
    for k, r in res.items():
        md += ["", f"## {k}: confusion (rows gold, columns predicted)", "", "| | " + " | ".join(classes) + " |", "|" + "---|" * (len(classes) + 1)]
        md += [f"| {c} | " + " | ".join(map(str, row)) + " |" for c, row in zip(classes, r["confusion_rows_gold_cols_pred"]) if c in scored]
        md.append(f"| not scored ({r['unmapped_n']:,}) | " + " | ".join(str(r["unmapped_predictions"][c]) for c in classes) + " |")
    with open(out_dir / "scores.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md[4:]))


if __name__ == "__main__":
    sys.exit(main())
