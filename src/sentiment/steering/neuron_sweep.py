"""Small generation test for neuron steering: which method and alpha to use for the SNG sets (resumable).

For one generator, every setting (a neuron list, an intervention and an alpha) writes the same
requests with the same sampling seeds, so only the steering changes. The prompt names the sentiment
(D-031: neurons reinforce a property, they do not induce it), and each request is steered with the
neurons of its own class. The setting "base" is the unsteered prompt-only baseline.

Steps (one command each):
  generate   texts of every setting, appended to <output_dir>/texts.jsonl
  score      real-only MARBERT judge of the corpus (`judge_corpus`) on every text. Per setting: share
             judged as the requested class and its gain over "base" (normal-approximation 95% interval),
             unparsed share, exact repeats, distinct-2, words per text, share of Latin-script words.
             Written to <output_dir>/summary.json, summary.md and samples.csv (texts for reading).
             The choice of method and alpha is Ammar's.

Config keys: run_name, generator, cache_dir, quantization, neurons (neurons.pt of select_neurons),
template (with the sentiment), varieties, sentiments, per_cell, seed, sampling, batch_size,
output_dir, judge_corpus, strip_translation, settings: list of {name, method, intervention, alpha,
alpha_by_class (alpha 1 = that class is not steered), max_neurons, suppress_others} ("base" = {name: "base"} only).

Usage:
  python -m src.sentiment.steering.neuron_sweep --config <config> --step generate [--limit 6]
  python -m src.sentiment.steering.neuron_sweep --config <config> --step score
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.data.build_dataset import clean_text, git_commit
from src.generation.generate import existing_request_ids
from src.generation.prompts import Template, parse_output
from src.sentiment.generate import CLEAN_STEPS, build_plan, render_messages, strip_translation

CLASSES = ("NEG", "NEU", "POS")
LATIN_WORD = re.compile(r"^[A-Za-z]{2,}$")


def hook_cfg(cfg: dict, setting: dict) -> dict:
    """The NeuronSteerer settings of one sweep setting."""
    return {"neurons": cfg["neurons"], "method": setting["method"], "intervention": setting["intervention"],
            "alpha": setting.get("alpha", 1.0), "alpha_by_class": setting.get("alpha_by_class", {}),
            "max_neurons": setting.get("max_neurons"),
            "suppress_others": setting.get("suppress_others", False), "token_budget": setting.get("token_budget"),
            "by_sentiment": {c: c for c in CLASSES}}


def generate(cfg: dict, limit: int | None) -> None:
    """Texts of every setting; skips texts already written."""
    from src.generation.llm import Generator, Sampling, vram_mib
    from src.sentiment.steering.neuron_hook import NeuronSteerer
    template = Template.load(Path(cfg["template"]))
    if "{sentiment_name}" not in template.user:
        raise ValueError("neuron steering needs the sentiment in the prompt (D-031)")
    plan = build_plan({**cfg, "set_name": cfg["run_name"]})
    if limit is not None:
        plan = plan[:limit]
    out = Path(cfg["output_dir"]) / "texts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_request_ids(out)
    gen = Generator(cfg["generator"], cache_dir=Path(cfg["cache_dir"]), quantization=cfg["quantization"])
    sampling = Sampling(**cfg["sampling"])
    print(f"loaded {cfg['generator']} in {gen.load_seconds}s, VRAM {vram_mib()}", flush=True)
    bs, commit = cfg["batch_size"], git_commit()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for setting in cfg["settings"]:
            name = setting["name"]
            todo = [r for r in plan if f"{name}:{r.request_id}" not in done]
            if not todo:
                continue
            steerer = NeuronSteerer(gen.model, hook_cfg(cfg, setting)) if name != "base" else None
            t0 = time.time()
            for start in range(0, len(todo), bs):
                batch = todo[start:start + bs]
                # Seed from the request, not the setting: every setting sees the same sampling noise.
                seed = cfg["seed"] + int(hashlib.sha1(batch[0].request_id.encode()).hexdigest()[:6], 16)
                msgs = [render_messages(template, r) for r in batch]
                if steerer:
                    with steerer:
                        steerer.set_rows([r.sentiment for r in batch])
                        outs = gen.generate(msgs, sampling, seed=seed)
                else:
                    outs = gen.generate(msgs, sampling, seed=seed)
                for req, o in zip(batch, outs):
                    parsed = parse_output(o["raw_output"].replace("**", ""), 1, "arabic")
                    if parsed and cfg.get("strip_translation", True):
                        raw, _ = strip_translation(parsed[0])
                    else:
                        raw = parsed[0] if parsed else None
                    text = clean_text(raw, CLEAN_STEPS)[0] if raw else None
                    f.write(json.dumps({"request_id": f"{name}:{req.request_id}", "setting": name,
                                        "settings": setting, "variety": req.variety, "sentiment": req.sentiment,
                                        "text": text, "raw_output": o["raw_output"], "seed": seed,
                                        "new_tokens": o.get("new_tokens"),
                                        "neuron_counts": steerer.counts if steerer else None,
                                        "neurons_sha256": steerer.sha256 if steerer else None,
                                        "template_sha256": template.sha256, "git_commit": commit},
                                       ensure_ascii=False) + "\n")
                f.flush()
            print(f"{name}: {len(todo)} texts, {(time.time() - t0) / 60:.1f} min", flush=True)


def text_stats(texts: list[str]) -> dict:
    """Repeats, distinct-2, length and Latin-script word share of one setting's texts."""
    words = [t.split() for t in texts]
    bigrams = [b for w in words for b in zip(w, w[1:])]
    n_words = sum(len(w) for w in words)
    counts = Counter(texts)
    return {"repeats": round(1 - len(counts) / max(1, len(texts)), 4),
            "distinct2": round(len(set(bigrams)) / max(1, len(bigrams)), 4),
            "words": round(n_words / max(1, len(texts)), 1),
            "latin_words": round(sum(bool(LATIN_WORD.match(x.strip(".,!?:;\"'()"))) for w in words for x in w) / max(1, n_words), 4)}


def score(cfg: dict) -> None:
    """Judge every text; per setting the share judged as the requested class, against "base"."""
    from src.sentiment.measure_quality import CORPORA, SENTIMENTS, sentiment_probs
    d = Path(cfg["output_dir"])
    with open(d / "texts.jsonl", encoding="utf-8") as f:
        every = [json.loads(line) for line in f]
    recs = [r for r in every if r["text"]]
    judges = CORPORA[cfg.get("judge_corpus", "ArSarcasm-v2")]["classifiers"]
    probs = sentiment_probs([r["text"] for r in recs], "cuda" if torch.cuda.is_available() else "cpu", judges)
    for r, k in zip(recs, probs.argmax(1)):
        r["judged"] = SENTIMENTS[k]
    names = [s["name"] for s in cfg["settings"]]
    base = [r for r in recs if r["setting"] == "base"]
    base_share = float(np.mean([r["sentiment"] == r["judged"] for r in base])) if base else float("nan")
    rows = {}
    for s in cfg["settings"]:
        name = s["name"]
        rs = [r for r in recs if r["setting"] == name]
        n_req = sum(r["setting"] == name for r in every)
        if not rs:
            continue
        share = float(np.mean([r["sentiment"] == r["judged"] for r in rs]))
        se = math.sqrt(share * (1 - share) / len(rs) + (base_share * (1 - base_share) / len(base) if base else 0))
        rows[name] = {"settings": s, "requests": n_req, "unparsed": round(1 - len(rs) / n_req, 4),
                      "share": round(share, 4), "gain": round(share - base_share, 4),
                      "gain_low": round(share - base_share - 1.96 * se, 4),
                      "gain_high": round(share - base_share + 1.96 * se, 4),
                      "per_class": {c: round(float(np.mean([r["judged"] == c for r in rs if r["sentiment"] == c])), 4)
                                    for c in CLASSES if any(r["sentiment"] == c for r in rs)},
                      "neuron_counts": rs[0].get("neuron_counts"), **text_stats([r["text"] for r in rs])}
    summary = {"run_name": cfg["run_name"], "judge_corpus": cfg.get("judge_corpus", "ArSarcasm-v2"),
               "baseline_share": round(base_share, 4), "settings": rows, "git_commit": git_commit(),
               "finished": time.strftime("%Y-%m-%d %H:%M")}
    with open(d / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    L = [f"# {cfg['run_name']}: neuron steering test", "",
         "Generated by `src.sentiment.steering.neuron_sweep --step score`; do not edit. Share = texts the real-only MARBERT "
         f"judge ({summary['judge_corpus']}) reads as the requested class; the prompt names the class in every setting. "
         "base = no steering. Gain interval: normal approximation, 95%.", "",
         "| Setting | Neurons NEG / NEU / POS | Unparsed | Share | Gain over base (95%) | NEG | NEU | POS | Repeats | Distinct-2 | Words | Latin words |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        if name not in rows:
            continue
        r, pc = rows[name], rows[name]["per_class"]
        nc = r["neuron_counts"]
        L.append(f"| {name} | {' / '.join(str(nc[c]) for c in CLASSES) if nc else '–'} | {r['unparsed']:.1%} | {r['share']:.3f} | "
                 f"{r['gain']:+.3f} ({r['gain_low']:+.3f} to {r['gain_high']:+.3f}) | "
                 f"{pc.get('NEG', float('nan')):.2f} | {pc.get('NEU', float('nan')):.2f} | {pc.get('POS', float('nan')):.2f} | "
                 f"{r['repeats']:.1%} | {r['distinct2']:.3f} | {r['words']} | {r['latin_words']:.1%} |")
    with open(d / "summary.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    # Every text next to its request and the judge's reading, for reading by hand.
    with open(d / "samples.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "requested", "judged", "text"])
        for name in names:
            for r in every:
                if r["setting"] == name:
                    w.writerow([name, r["sentiment"], r.get("judged", ""), r["text"] or f"[unparsed] {r['raw_output'][:200]}"])
    print("\n".join(L), flush=True)


def main() -> None:
    """CLI entry point."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--step", choices=("generate", "score"), required=True)
    p.add_argument("--limit", type=int, default=None, help="tiny mode: first N requests per setting, own output folder")
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if args.limit is not None:
        cfg["output_dir"] = str(Path(cfg["output_dir"]).with_name(Path(cfg["output_dir"]).name + f"_limit{args.limit}"))
    if args.step == "generate":
        generate(cfg, args.limit)
    else:
        score(cfg)


if __name__ == "__main__":
    sys.exit(main())
