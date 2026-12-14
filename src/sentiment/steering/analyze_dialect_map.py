"""How one generator maps the dialects to directions and neurons (DV01, CPU step).

Reads the outputs of the reading pass (`extract`, `analyze_real`, `select_neurons`) of one generator;
no model is loaded and only the training subset was read. Reports, for the dialect classes:

  directions   cosine between the dialect directions at the best layer. Each direction is "dialect
               minus the others", so with C classes unrelated directions have cosine -1 / (C - 1);
               a higher value means the generator holds the two dialects closer than average.
  confusion    held-out (k-fold) result of classifying a tweet by its largest projection on the
               dialect directions at the best layer: which dialects the directions mix up.
  neurons      size of each dialect's LAPE and AP list, how many LAPE neurons belong to one, two or
               more dialects, the overlap (Jaccard) between the dialects' lists, and where in the
               depth of the model each dialect's neurons sit.

Outputs in <report_root>/<run_name>_map/: metrics.json, report.md, map.png.

Usage:
  python -m src.sentiment.steering.analyze_dialect_map --config configs/dialect/steering/dv01_dart_fanar.json
  python -m src.sentiment.steering.analyze_dialect_map --config configs/dialect/steering/dv01_dart_fanar.json --limit 48
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.build_dataset import git_commit
from src.sentiment.steering.analyze_generated import ovr_vector, unit
from src.sentiment.steering.explore_real import folds_of


def confusion(X: torch.Tensor, y: np.ndarray, classes: list[str], folds: int, seed: int) -> np.ndarray:
    """Held-out confusion counts [true, predicted] of the direction-only classifier at one layer."""
    fold, idx_all = folds_of(len(y), folds, seed), np.arange(len(y))
    dia = np.array(["all"] * len(y))
    out = np.zeros((len(classes), len(classes)), dtype=int)
    for f in range(folds):
        tr, te = idx_all[fold != f], idx_all[fold == f]
        vecs = torch.stack([unit(ovr_vector(X, y, dia, tr, c, ["all"], 1, "pooled")) for c in classes])  # [C, H]
        pred = ((X[te] - X[tr].mean(0)) @ vecs.T).argmax(-1).numpy()
        for t, p in zip(y[te], pred):
            out[classes.index(t), p] += 1
    return out


def neuron_sets(entry: dict, n_int: int, positive_only: bool) -> set:
    """Flat neuron ids of one list (AP: only the part that fires more for the class)."""
    flat = entry["layer"] * n_int + entry["neuron"]
    if positive_only and "part" in entry:
        flat = flat[entry["part"] > 0]
    return set(flat.tolist())


def table(names: list[str], m: np.ndarray, fmt: str) -> list[str]:
    """Markdown table of a square matrix with class names on both sides."""
    rows = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    return rows + [f"| {a} | " + " | ".join(format(v, fmt) for v in m[i]) + " |" for i, a in enumerate(names)]


def main() -> None:
    """CLI entry point."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="analyse the tiny-mode pass (_limitN)")
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    classes, suffix = list(cfg["classes"]), f"_limit{args.limit}" if args.limit is not None else ""
    data_dir = Path(cfg["output_dir"] + suffix)
    neu_dir = Path(cfg["output_dir"] + "_neurons_pertext" + suffix)
    root = Path(cfg["report_root"])
    rep = root / (data_dir.name.replace(suffix, "") + "_map" + suffix)
    rep.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Directions: cosine between the dialect vectors at the layer with the best held-out F1.
    with open(root / data_dir.name / "metrics.json", encoding="utf-8") as f:
        layer_metrics = json.load(f)
    best = layer_metrics["top_layers"][0]
    vec = torch.load(data_dir / "vectors.pt", weights_only=False)["vectors"]
    V = torch.stack([vec[c.lower()]["pooled"][best] for c in classes])            # [C, H], unit rows
    cos = (V @ V.T).numpy()

    # Confusion of the direction-only classifier on held-out tweets at the same layer.
    tv = torch.load(data_dir / "text_vectors.pt", weights_only=False)
    X = tv["vectors"][:, list(tv["layers"]).index(best)].float()
    y = np.array(tv["sentiment"])                                                # the class is stored here
    conf = confusion(X, y, classes, 2 if args.limit is not None else args.folds, cfg["seed"])
    recall = conf / conf.sum(1, keepdims=True).clip(min=1)

    # Neurons: list sizes, sharing between dialects, overlap and depth.
    neurons = torch.load(neu_dir / "neurons.pt", weights_only=False)["methods"]
    with open(neu_dir / "neurons.json", encoding="utf-8") as f:
        info = json.load(f)
    n_int, n_layers = info["neurons_per_layer"], info["n_layers"]
    sets = {m: [neuron_sets(neurons[m][c], n_int, m == "ap") for c in classes] for m in ("lape", "ap")}
    jac = {m: np.array([[len(a & b) / max(len(a | b), 1) for b in s] for a in s]) for m, s in sets.items()}
    membership: dict[int, int] = {}
    for s in sets["lape"]:
        for n in s:
            membership[n] = membership.get(n, 0) + 1
    shared = {k: sum(v == k for v in membership.values()) for k in range(1, len(classes) + 1)}
    only = {c: sum(membership[n] == 1 for n in s) for c, s in zip(classes, sets["lape"])}
    depth = {c: torch.bincount(neurons["lape"][c]["layer"], minlength=n_layers).tolist() for c in classes}

    m = {"run_name": cfg["run_name"], "generator": cfg["generator"], "data_name": cfg["data_name"], "classes": classes,
         "n_texts": int(len(y)), "best_layer": best, "f1_at_best_layer": layer_metrics["f1_mean"][layer_metrics["layers"].index(best)],
         "f1_at_embeddings": layer_metrics["f1_mean"][0], "best_layer_by_d": layer_metrics.get("best_layer_by_d"),
         "cosine_unrelated": round(-1 / (len(classes) - 1), 3), "direction_cosine": cos.round(3).tolist(),
         "confusion_counts": conf.tolist(), "confusion_share": recall.round(3).tolist(),
         "lape_count": {c: len(s) for c, s in zip(classes, sets["lape"])}, "lape_only_this_dialect": only,
         "lape_neurons_by_number_of_dialects": shared, "lape_jaccard": jac["lape"].round(3).tolist(),
         "ap_positive_jaccard": jac["ap"].round(3).tolist(), "lape_by_layer": depth,
         "git_commit": git_commit(), "seconds": round(time.time() - t0), "finished": time.strftime("%Y-%m-%d %H:%M")}
    with open(rep / "metrics.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)

    # One figure: direction cosines, confusion, neuron overlap, depth of the neurons.
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, mat, title in ((axs[0], cos, f"direction cosine, layer {best}"), (axs[1], recall, "held-out confusion (row = true)"),
                           (axs[2], jac["lape"], "LAPE neuron overlap (Jaccard)")):
        im = ax.imshow(mat, cmap="viridis")
        ax.set_xticks(range(len(classes)), classes); ax.set_yticks(range(len(classes)), classes); ax.set_title(title)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    for c in classes:
        axs[3].plot(range(n_layers), depth[c], label=c)
    axs[3].set(xlabel="decoder layer", ylabel="LAPE neurons", title="where each dialect's neurons sit")
    axs[3].legend()
    fig.suptitle(f"{cfg['run_name']}: {cfg['generator']}")
    fig.tight_layout(); fig.savefig(rep / "map.png", dpi=130); plt.close(fig)

    L = [f"# {cfg['run_name']}: how {cfg['generator']} maps the dialects", "",
         f"Generated by `src.sentiment.steering.analyze_dialect_map`; do not edit. {m['n_texts']} texts of {cfg['data_name']}; "
         "these numbers describe what the model reads in real tweets, not what steering does.", "",
         f"- Best layer (held-out direction-only macro F1): {best}, F1 {m['f1_at_best_layer']:.3f} "
         f"(word-embedding layer {m['f1_at_embeddings']:.3f})",
         f"- Best layer per dialect by Cohen's d: {m['best_layer_by_d']}", "", "![map](map.png)", "",
         f"## Direction cosine at layer {best} (unrelated directions: {m['cosine_unrelated']})", "", *table(classes, cos, ".2f"), "",
         "## Held-out confusion of the direction-only classifier (row = true dialect, share of its tweets)", "",
         *table(classes, recall, ".2f"), "",
         "## LAPE neurons", "", "| Dialect | Neurons | Only this dialect |", "|---|---|---|",
         *[f"| {c} | {m['lape_count'][c]:,} | {only[c]:,} |" for c in classes], "",
         "Neurons by the number of dialects they belong to: " + ", ".join(f"{k}: {v:,}" for k, v in shared.items()), "",
         "### Overlap between the dialects' LAPE lists (Jaccard)", "", *table(classes, jac["lape"], ".2f"), "",
         "### Overlap between the dialects' AP lists, neurons that fire more for the dialect (Jaccard)", "",
         *table(classes, jac["ap"], ".2f"), ""]
    with open(rep / "report.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"saved {rep} ({m['seconds']}s); best layer {best}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
