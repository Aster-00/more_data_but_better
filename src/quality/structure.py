"""Surface sentence-structure statistics of data sets (descriptive; no model, no text written).

There is no syntactic parse here: these are rule-based counts on the cleaned text (links -> URL,
mentions -> USER), meant to show how varied the tweets of a set are in form.

Per set, on the whole set:
  words            mean and standard deviation of words per text
  segments         mean number of clauses per text (split at . ! ? ؟ ، , ؛ … and line breaks) and
                   the share of texts that are one unbroken segment
  shares           texts with a question mark, an exclamation mark, an emoji, laughter (ههه),
                   a hashtag, a mention, a link; texts that are retweets (start with RT)
Per set, on `repeats` samples of `sample` texts (size-dependent, so equal samples):
  openers          effective number (exp of entropy) of first words and of first two words, and the
                   share of texts that start with one of the 10 commonest first words
  patterns         effective number of surface patterns and the share of the commonest one. A pattern
                   is the text with every run of words replaced by W, numbers by N, emoji by E,
                   hashtags by #, mentions by @, links by L, and punctuation marks kept.
  distinct_2       share of distinct word pairs
  self_bleu        Self-BLEU-4 (higher = texts copy each other's phrasing more)

Outputs: <out>.json and <out>.md.

Usage:
  python -m src.quality.structure --sets "DART train=data/processed/dialect/dart_train.jsonl" --out results/quality/dialect/structure_dart
  ... --limit 300     # tiny mode: first 300 texts per set, 2 samples of 100
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.build_dataset import git_commit, sha256
from src.quality.lexical import distinct_n, self_bleu, tokenize

EMOJI = r"[\U0001F000-\U0001FAFF☀-➿←-⇿⬀-⯿‍️]"
TOKEN_RE = re.compile(rf"(?P<L>\bURL\b)|(?P<M>\bUSER\b)|(?P<H>#\w+)|(?P<N>[0-9٠-٩]+)|(?P<E>{EMOJI}+)|(?P<W>\w+)|(?P<P>[^\w\s])")
SPLIT_RE = re.compile(r"[.!?؟،,؛…\n]+")
LEAD_RE = re.compile(r"^(?:\s*(?:RT\b|USER\b|:))+\s*")


def pattern(text: str) -> str:
    """Surface pattern of a text: word runs -> W, other token kinds as one symbol, punctuation kept."""
    out: list[str] = []
    for m in TOKEN_RE.finditer(text):
        kind = m.lastgroup
        sym = {"L": "L", "M": "@", "H": "#", "N": "N", "E": "E", "W": "W"}.get(kind, m.group())
        if not out or out[-1] != sym:
            out.append(sym)
    return " ".join(out)


def effective(items: list) -> float:
    """exp(Shannon entropy): the number of equally frequent kinds the distribution equals."""
    c, n = Counter(items), len(items)
    return math.exp(-sum(v / n * math.log(v / n) for v in c.values())) if n else 0.0


def whole_set(texts: list[str]) -> dict:
    """Measures that do not depend on the set size."""
    words = np.array([len(t.split()) for t in texts])
    segs = np.array([sum(bool(s.strip()) for s in SPLIT_RE.split(t)) for t in texts])
    share = lambda rx: float(np.mean([bool(re.search(rx, t)) for t in texts]))
    return {"words_mean": float(words.mean()), "words_sd": float(words.std()),
            "segments_mean": float(segs.mean()), "one_segment_share": float((segs <= 1).mean()),
            "question": share(r"[?؟]"), "exclamation": share(r"!"), "emoji": share(EMOJI), "laughter": share(r"ه{3,}"),
            "hashtag": share(r"#\w"), "mention": share(r"\bUSER\b"), "link": share(r"\bURL\b"),
            "retweet": share(r"^\s*RT\b")}


def sampled(texts: list[str], sample: int, repeats: int) -> dict:
    """Size-dependent measures, mean over equal-size samples (seeds 0..repeats-1)."""
    acc: dict[str, list[float]] = {}
    for seed in range(repeats):
        idx = np.random.default_rng(seed).choice(len(texts), min(sample, len(texts)), replace=False)
        part = [texts[i] for i in idx]
        heads = [tokenize(LEAD_RE.sub("", t)) for t in part]
        first = [h[0] for h in heads if h]
        top10 = {w for w, _ in Counter(first).most_common(10)}
        pats = [pattern(t) for t in part]
        sents = [tokenize(t) for t in part]
        row = {"first_word_effective": effective(first), "first_two_words_effective": effective([tuple(h[:2]) for h in heads if len(h) > 1]),
               "top10_first_word_share": sum(w in top10 for w in first) / max(len(first), 1),
               "pattern_effective": effective(pats), "top_pattern_share": Counter(pats).most_common(1)[0][1] / len(pats),
               "distinct_2": distinct_n(sents, 2), "self_bleu": self_bleu(sents)}
        for k, v in row.items():
            acc.setdefault(k, []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items()} | {f"{k}_sd": float(np.std(v)) for k, v in acc.items()}


def main() -> None:
    """Measure every set; write JSON and a Markdown table."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True, help="name=path.jsonl pairs")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    p.add_argument("--sample", type=int, default=800)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--limit", type=int, default=None, help="tiny mode")
    args = p.parse_args()
    if args.limit:
        args.sample, args.repeats = 100, 2
    t0, res = time.time(), {}
    for spec in args.sets:
        key, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            texts = [r["text"] for r in map(json.loads, f) if r.get("text") and r.get("split", "train") in ("train", "dev", "test")]
        texts = texts[:args.limit] if args.limit else texts
        pats, first = Counter(pattern(t) for t in texts), Counter(h[0] for h in (tokenize(LEAD_RE.sub("", t)) for t in texts) if h)
        res[key] = {"path": path, "sha256": sha256(Path(path)), "n": len(texts), **whole_set(texts), **sampled(texts, args.sample, args.repeats),
                    "top_patterns": [[k, v / len(texts)] for k, v in pats.most_common(5)],
                    "top_first_words": [[k, v / len(texts)] for k, v in first.most_common(8)]}
        print(f"{key}: {len(texts)} texts done", flush=True)
    out = {"sample": args.sample, "repeats": args.repeats, "sets": res, "git_commit": git_commit(),
           "seconds": round(time.time() - t0), "finished": time.strftime("%Y-%m-%d %H:%M")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pc = lambda x: f"{100 * x:.0f}%"
    md = ["# Surface sentence structure", "", f"Generated by `python -m src.quality.structure`. Do not edit by hand. Sampled columns: mean over "
          f"{args.repeats} samples of {args.sample} texts.", "",
          "| Set | Texts | Words (mean ± sd) | Clauses per text | One clause | Question | Emoji | Laughter | Retweet | First words (effective) | "
          "Top-10 first words | Patterns (effective) | Commonest pattern | Distinct-2 | Self-BLEU |", "|" + "---|" * 15]
    for k, r in res.items():
        md.append(f"| {k} | {r['n']:,} | {r['words_mean']:.1f} ± {r['words_sd']:.1f} | {r['segments_mean']:.2f} | {pc(r['one_segment_share'])} | "
                  f"{pc(r['question'])} | {pc(r['emoji'])} | {pc(r['laughter'])} | {pc(r['retweet'])} | {r['first_word_effective']:.0f} | "
                  f"{pc(r['top10_first_word_share'])} | {r['pattern_effective']:.0f} | {pc(r['top_pattern_share'])} | {r['distinct_2']:.3f} | {r['self_bleu']:.3f} |")
    with open(args.out.with_suffix(".md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md[4:]))


if __name__ == "__main__":
    sys.exit(main())
