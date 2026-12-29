"""Hard cases: tweets that the SR02 BERT runs get wrong, for grouping into error types (SG03 / SG04).

SG03 grouped the dev tweets wrong in all 63 SR02 runs (7 BERTs x 3 generators x seeds 42/43/44).
SG04 does the same on the official test set (Ammar, 2026-11-02; test-contaminated, see decisions.md):
the test set then shaped the prompts, so SG04 test scores are not an unbiased result.

Per tweet: wrong_runs = runs whose prediction differs from gold, majority_wrong_pred = most common
wrong prediction, sg03_types = the SG03 types the tweet matches (keyword rules of
src.sentiment.error_by_type; "other" = none), cue_tags = rough keyword cues for grouping the
test errors (CUES below; a tweet can have several, "-" = none). Kept: tweets with wrong_runs >= --min-wrong (default: a majority, 32 of 63, as
the dev list), sorted by wrong_runs, then file order.

EESA (D-032, --corpus eesa): the same rule over the 63 SR02-EESA runs on EESA dev, for the SG03-EESA types.
Dev only: EESA test must not shape any generation.

2,000 real texts (D-046, --corpus ar2k): the same rule over the 63 SR02-2k runs on the 222-text dev set, for the
SR05-2k pair types. Dev only. Extra columns: wrong runs of real only (SR01-2k, 21 BERT runs), few-shot (SR04-2k, 63)
and the LLM classifiers (SR01/SR02/SR04-2k, 39), whether the tweet is also a full-size SR02 hard case, and an empty
my_type column to fill in while reading. The md starts with error counts over all runs and classes.

Outputs: data/inspect/hard_cases/sr02_<split>_hard_cases.{csv,md}; EESA: sr02_eesa_dev_hard_cases.{csv,md};
2k: sr02_ar2k_dev_hard_cases.{csv,md}.

Usage:
  python -m src.sentiment.hard_cases --split test
  python -m src.sentiment.hard_cases --split dev --min-wrong 60
  python -m src.sentiment.hard_cases --split dev --corpus eesa
  python -m src.sentiment.hard_cases --split dev --corpus ar2k
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.sentiment.error_by_type import types_of

RUNS_DIR = Path("results/sentiment/runs")
OUT_DIR = Path("data/inspect/hard_cases")
BERTS = ["marbertv2", "arabertv02_twitter", "marbert", "camelbert_mix", "camelbert_da", "arbert", "arbertv2"]
GENS = ["fanar", "qwen3", "aya"]
SEEDS = [42, 43, 44]
LLMS = ["fanar", "jais2", "aya", "qwen3", "falcon_h1"]
# corpus -> (run folder prefix, data file stem without the split)
CORPORA = {"arsarcasm_v2": ("sr02", "arsarcasm_v2_{}"), "eesa": ("sr02_eesa", "eesa_{}"),
           "ar2k": ("sr02_ar2k", "arsarcasm_v2_{}2k")}
# Keyword cues for grouping the test hard cases (proposal, 2026-11-02; rough, not validated).
CUES = {
    "spam_hashtag": r"#\S*(\S)\1\1\S*.*[A-Za-z0-9]{4,6}\s*$|#كلنا_ا+لدلماني|#\S*(\S)\2\2\S*_",
    "religious": r"اللهم|سبحان|استغفر|أستغفر|ﷺ|\(\(|﴿|\[[^\]]*:\s*\d+\]|لا اله الا|لا إله إلا|يارب|يا رب|الحمدلله|الحمد لله",
    "cry_laugh_emoji": r"😭|😂💔|💔😂|ه{6,}",
    "football": r"النصر|الهلال|الاهلي|الأهلي|الاتحاد|الدوري|مباراة|المباراه|المنتخب|هدف|ريال مدريد|برشلونة|الليغا",
    "politics": r"انتخاب|مجلس|نائب|النواب|الحكوم|السيسي|الرئيس|حزب|الوزير|وزير|البرلمان|الشعب|الثور|الحوثي|داعش|ايران|إيران",
    "kpop_fan": r"جين|يونجون|بانقتان|كيبوب|تيهيونق|سونقدوك|جيمين|بيكهيون|تيزر|ألبوم|البوم",
}


def cues_of(text: str) -> str:
    """Keyword cues of one tweet, plus very_short (at most 4 words)."""
    out = [k for k, pat in CUES.items() if re.search(pat, text)]
    if len(text.split()) <= 4:
        out.append("very_short")
    return " ".join(out) or "-"


COLS = ["text_id", "text", "wrong_runs", "of_runs", "majority_wrong_pred", "sg03_types", "cue_tags", "source", "origin", "split",
        "sentiment", "sarcasm", "dialect", "raw_rows", "label_conflict", "cleaning"]


def read_wrong(paths: list[Path], ids: list[str]) -> list[Counter]:
    """Wrong predictions per tweet over some runs (row order checked against the data file)."""
    out = [Counter() for _ in ids]
    for path in paths:
        recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        if [r["text_id"] for r in recs] != ids:
            sys.exit(f"row order differs from the data file: {path}")
        for c, r in zip(out, recs):
            if r["pred"] != r["gold"]:
                c[r["pred"]] += 1
    return out


def extras_2k(data: list[dict]) -> dict[str, tuple[int, list[Counter]]]:
    """Wrong counts of the other 2k runs: name -> (number of runs, counter per tweet)."""
    ids = [r["text_id"] for r in data]
    groups = {
        "real_only": [f"sr01_ar2k_{b}_seed{s}" for b in BERTS for s in SEEDS],
        "few_shot": [f"sr04_ar2k_{b}_{g}_seed{s}" for b in BERTS for g in GENS for s in SEEDS],
        "llm": [f"sr01_ar2k_{m}_seed{s}" for m in LLMS for s in SEEDS]
               + [f"{r}_ar2k_{m}_{g}_seed42" for r in ("sr02", "sr04") for m in LLMS for g in GENS if g != m]}
    return {k: (len(v), read_wrong([RUNS_DIR / x / "dev_predictions.jsonl" for x in v], ids)) for k, v in groups.items()}


def md_2k(data: list[dict], wrong: dict[int, Counter], n_runs: int, extra: dict, rows: list[dict], min_wrong: int) -> list[str]:
    """Markdown view of the 2k hard cases: overall error counts, then the tweets grouped by gold -> prediction."""
    sets = {"zero_shot": (n_runs, [wrong[i] for i in range(len(data))])} | extra
    label = {"real_only": "SR01-2k real only, 7 BERTs", "zero_shot": "SR02-2k zero-shot, 7 BERTs",
             "few_shot": "SR04-2k few-shot, 7 BERTs", "llm": "5 LLM classifiers, SR01/02/04-2k"}
    arrows = [(a, b) for a in ("NEG", "NEU", "POS") for b in ("NEG", "NEU", "POS") if a != b]
    md = ["# SR05-2k: dev hard cases of the 2k models", "",
          f"Made by `python -m src.sentiment.hard_cases --split dev --corpus ar2k`. Dev only ({len(data)} texts); the test set is not used. "
          f"Listed: tweets wrong in at least {min_wrong} of the {n_runs} SR02-2k BERT runs ({len(rows)} tweets), the rule used for SG03.", "",
          "## Errors by direction, all dev texts", "",
          "Share of all wrong predictions of the group (gold → predicted).", "",
          "| Runs | Number of runs | Mean errors per run | " + " | ".join(f"{a} → {b}" for a, b in arrows) + " |",
          "|---|---|---|" + "---|" * len(arrows)]
    for k in ("real_only", "zero_shot", "few_shot", "llm"):
        n, cs = sets[k]
        tot = sum(sum(c.values()) for c in cs)
        md.append(f"| {label[k]} | {n} | {tot / n:.1f} of {len(data)} | " + " | ".join(
            f"{100 * sum(c[b] for c, r in zip(cs, data) if r['sentiment'] == a) / tot:.1f}%" for a, b in arrows) + " |")
    md += ["", "## Hard cases by dialect and sarcasm", "", "| Group | Dev texts | Hard cases | Share |", "|---|---|---|---|"]
    for name, f in [(d, lambda r, d=d: r["dialect"] == d) for d in ("msa", "egypt", "levant", "gulf", "magreb", "maghreb")] + [
            ("sarcastic", lambda r: r["sarcasm"]), ("not sarcastic", lambda r: not r["sarcasm"])]:
        a, b = sum(map(f, data)), sum(map(f, rows))
        if a:
            md.append(f"| {name} | {a} | {b} | {100 * b / a:.0f}% |")
    md += ["", "## The tweets", "",
           "Columns: wrong runs of zero-shot (63) / real only (21) / LLMs (39). Full = also a hard case of the full-size SR02 runs. "
           "SG03 type = keyword guess with the old type rules (rough)."]
    groups = Counter((r["sentiment"], r["majority_wrong_pred"]) for r in rows)
    k = 0
    for (a, b), n in groups.most_common():
        md += ["", f"### {a} → {b} ({n})", "", "| # | Zero-shot | Real only | LLMs | Full | SG03 type | Sarc. | Dialect | Text |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if (r["sentiment"], r["majority_wrong_pred"]) == (a, b):
                k += 1
                r["nr"] = k
                text = r["text"].replace("|", "/").replace(chr(10), " ")
                md.append(f"| {k} | {r['wrong_runs']} | {r['wrong_real_only']} | {r['wrong_llm']} | {r['full_size_hard']} | "
                          f"{r['sg03_types']} | {'yes' if r['sarcasm'] else ''} | {r['dialect']} | {text} |")
    return md


def main() -> None:
    """CLI entry point."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--min-wrong", type=int, default=None, help="default: a majority of the runs")
    p.add_argument("--corpus", choices=list(CORPORA), default="arsarcasm_v2")
    args = p.parse_args()
    if args.corpus != "arsarcasm_v2" and args.split != "dev":
        sys.exit("EESA and 2k hard cases come from dev only (D-032, D-046): test must not shape generation")
    run, data_stem = CORPORA[args.corpus]

    # Wrong predictions per tweet over the 63 SR02 BERT runs.
    runs = [RUNS_DIR / f"{run}_{b}_{g}_seed{s}" / f"{args.split}_predictions.jsonl" for b in BERTS for g in GENS for s in SEEDS]
    missing = [r for r in runs if not r.exists()]
    if missing:
        sys.exit(f"missing predictions: {missing[:3]} ... ({len(missing)})")
    # Keyed by row position, not text_id: the test set has 5 ids on two rows with different gold labels.
    wrong: dict[int, Counter] = {}
    for path in runs:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                c = wrong.setdefault(i, Counter())
                if r["pred"] != r["gold"]:
                    c[r["pred"]] += 1
    min_wrong = args.min_wrong or len(runs) // 2 + 1

    # Keep the hard tweets with their data fields.
    rows = []
    with open(f"data/processed/sentiment/{data_stem.format(args.split)}.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            c = wrong[i]
            if sum(c.values()) >= min_wrong:
                rows.append((-sum(c.values()), i, r | {"wrong_runs": sum(c.values()), "of_runs": len(runs),
                                                       "majority_wrong_pred": c.most_common(1)[0][0],
                                                       "sg03_types": " ".join(types_of(r)), "cue_tags": cues_of(r["text"])}))
    rows = [r for *_, r in sorted(rows, key=lambda x: x[:2])]

    cols, md = COLS, None
    if args.corpus == "ar2k":
        with open(f"data/processed/sentiment/{data_stem.format(args.split)}.jsonl", encoding="utf-8") as f:
            data = [json.loads(line) for line in f]
        read_wrong(runs, [r["text_id"] for r in data])   # same row order as the data file
        extra = extras_2k(data)
        with open(OUT_DIR / "sr02_dev_hard_cases.csv", encoding="utf-8-sig", newline="") as f:
            full = {r["text_id"] for r in csv.DictReader(f)}
        pos = {r["text_id"]: i for i, r in enumerate(data)}
        for r in rows:
            r.update({f"wrong_{k}": sum(cs[pos[r["text_id"]]].values()) for k, (_, cs) in extra.items()},
                     full_size_hard="yes" if r["text_id"] in full else "", my_type="")
        md = md_2k(data, wrong, len(runs), extra, rows, min_wrong)
        rows.sort(key=lambda r: r["nr"])
        cols = ["nr", "text", "sentiment", "majority_wrong_pred", "dialect", "sarcasm", "my_type", "wrong_runs", "of_runs", "wrong_real_only",
                "wrong_few_shot", "wrong_llm", "full_size_hard", "sg03_types", "cue_tags", "text_id"]

    # CSV (with BOM, as the dev file, so Excel shows Arabic) and a markdown view.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"{run}_{args.split}_hard_cases"
    with open(stem.with_suffix(".csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    table = ["| # | Wrong | Gold → pred | SG03 type | Cues | Sarc. | Dialect | Text |", "|---|---|---|---|---|---|---|---|"]
    table += [f"| {k} | {r['wrong_runs']}/{r['of_runs']} | {r['sentiment']} → {r['majority_wrong_pred']} | "
           f"{r['sg03_types']} | {r['cue_tags']} | {'yes' if r.get('sarcasm') else ''} | {r['dialect']} | {r['text'].replace('|', '/').replace(chr(10), ' ')} |"
           for k, r in enumerate(rows, 1)]
    stem.with_suffix(".md").write_text("\n".join(md or table) + "\n", encoding="utf-8", newline="\n")
    print(f"{args.split}: {len(rows)} tweets wrong in >= {min_wrong}/{len(runs)} runs -> {stem}.md")
    print(dict(Counter(f"{r['sentiment']}->{r['majority_wrong_pred']}" for r in rows).most_common()))
    print(dict(Counter(t for r in rows for t in r["sg03_types"].split()).most_common()))
    print(dict(Counter(t for r in rows for t in r["cue_tags"].split()).most_common()))


if __name__ == "__main__":
    sys.exit(main())
