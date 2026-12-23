"""How far the SG04 pairs follow the prompt instructions of their type (rule checks, no model).

Each row is one instruction from prompts/sentiment/pairs_targeted_v2.json. Share of pairs passing,
on all parsed pairs ("generated": <set>.jsonl) and on the pairs trained on ("selected").
  exact    a fact of the text: shared emoji, word count, a word from a closed list of prayer markers
  keyword  a rough proxy from hand-written word lists (not validated): a pass does not prove the
           meaning is right, and a fail does not prove it is wrong
Whether B is really sarcastic, or A really neutral, can not be checked by rules: --sample writes a
seeded sample of pairs with empty verdict columns for reading by hand. The adherence measure itself
is that reading (D-024): --review draws Ammar's sample, per type and generator, sized by the
acceptance-sampling rule (lot of 151-280 pairs: 32, lot of 281-500: 50), rows shuffled within a type.

Outputs: docs/sentiment/tables/sg04_adherence.md; with --sample also
data/inspect/hard_cases/sg04_adherence_sample.csv; with --review
data/inspect/hard_cases/sg04_adherence_review.csv.

Usage:
  python -m src.sentiment.sg04_adherence
  python -m src.sentiment.sg04_adherence --sample 10    # 10 pairs per type and generator
  python -m src.sentiment.sg04_adherence --review       # the sample for the adherence review
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from src.filtering.dedup import dedup_key

SYN = Path("data/synthetic/sentiment")
PLAN = Path("prompts/sentiment/pairs_targeted_v2.json")
OUT = Path("docs/sentiment/tables/sg04_adherence.md")
SAMPLE = Path("data/inspect/hard_cases/sg04_adherence_sample.csv")
REVIEW = Path("data/inspect/hard_cases/sg04_adherence_review.csv")
REVIEW_SIZES = {"sarcastic_praise": 50, "public_jab": 50, "personal_remark": 50, "prayer": 32, "emoji_context": 50}
GENS = [("fanar", "Fanar"), ("qwen3", "Qwen3"), ("aya", "Aya")]
TYPE_NAMES = {"sarcastic_praise": "Sarcastic praise", "public_jab": "Public jab", "personal_remark": "Personal remark",
              "prayer": "Prayer", "emoji_context": "Emoji in context"}

EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")
WORD = re.compile(r"[^\W_]+")
PRAISE = r"مبروك|ما ?شاء ?الله|شكر|رائع|روعة|عظيم|ممتاز|[إا]نجاز|[إا]بداع|[أا]حسن|تسلم|يعطيك|بطل|جميل|حلو|عاش|برافو|تحفة|مذهل|فخر"
CONTRAST = r"للأسف|لكن|بس |ليش|لماذا|وين|أين|مش |ليه|مو |ما في|مافي|ما فيه"
PRAYER = r"اللهم|اللهمّ|يا ?رب|ربنا|ربي|الله|آمين|امين|[أا]ستغفر|سبحان|الحمد ?لله"
JOY = r"الحمد ?لله|شكر|سعيد|سعادة|فرح|مبسوط|ممتن|فخور|متحمس|نعمة|فرحان|[😍🤩🥰😊🤍💕❤]"
OPINION = r"للأسف|شكرا|شكراً|بصراحة|والله|يا سلام|ههه|طبعا|طبعًا|مش معقول|عجيب|غريب"
COMPLAINT = r"للأسف|ليش|ليه|زهقت|تعبت|قرف|مش معقول|مو معقول|كل مره|كل مرة|كالعادة|طفشت|[😠😒😡😤😞😔😩🙄]"
JAB = r"\"|«|“|'|\?|؟|!|😂|🤣|🙄|😏|ههه|طبعا|طبعًا|يا سلام|شكرا|شكراً|إنجاز|انجاز|ما شاء"


def words(text: str) -> set[str]:
    """Word set of a text (letters and digits only)."""
    return set(WORD.findall(text))


def overlap(a: str, b: str) -> float:
    """Word Jaccard of the two sides of a pair."""
    x, y = words(a), words(b)
    return len(x & y) / max(1, len(x | y))


def has(pattern: str, text: str) -> bool:
    """True if the pattern occurs in the text."""
    return bool(re.search(pattern, text))


def shared_praise(a: str, b: str) -> bool:
    """True if one praise word occurs on both sides."""
    return bool({m.group(0) for m in re.finditer(PRAISE, a)} & {m.group(0) for m in re.finditer(PRAISE, b)})


# Per type: (instruction, kind, check on the two texts).
CHECKS = {
    "sarcastic_praise": [
        ("Both sides use a praise word", "keyword", lambda a, b: has(PRAISE, a) and has(PRAISE, b)),
        ("B keeps the same praise word as A", "keyword", shared_praise),
        ("A has no contrast or complaint word (sincere)", "keyword", lambda a, b: not has(CONTRAST, a)),
    ],
    "public_jab": [
        ("A has no emoji and no ! (plain tone)", "exact", lambda a, b: not EMOJI.search(a) and "!" not in a),
        ("A has no opinion word", "keyword", lambda a, b: not has(OPINION, a)),
        ("B has a sarcasm signal (quotes, ?, !, 😂, irony word)", "keyword", lambda a, b: has(JAB, b)),
    ],
    "personal_remark": [
        ("Both sides under 20 words", "exact", lambda a, b: len(a.split()) < 20 and len(b.split()) < 20),
        ("A has no complaint word or negative emoji (neutral)", "keyword", lambda a, b: not has(COMPLAINT, a)),
        ("B has a complaint word or negative emoji", "keyword", lambda a, b: has(COMPLAINT, b)),
    ],
    "prayer": [
        ("Both sides contain a prayer marker", "exact", lambda a, b: has(PRAYER, a) and has(PRAYER, b)),
        ("A has no joy or gratitude word (prayer only)", "keyword", lambda a, b: not has(JOY, a)),
        ("B has a joy or gratitude word", "keyword", lambda a, b: has(JOY, b)),
        ("B is longer than A (adds the writer's feeling)", "exact", lambda a, b: len(b.split()) > len(a.split())),
    ],
    "emoji_context": [
        ("Both sides have an emoji", "exact", lambda a, b: bool(EMOJI.search(a)) and bool(EMOJI.search(b))),
        ("Both sides share the same emoji", "exact", lambda a, b: bool(set(EMOJI.findall(a)) & set(EMOJI.findall(b)))),
        ("Both sides share 😭, 😂 or 💔", "exact", lambda a, b: bool(set(EMOJI.findall(a)) & set(EMOJI.findall(b)) & set("😭😂💔"))),
    ],
}


def load_pairs(path: Path) -> dict[str, list[tuple[str, str, dict]]]:
    """Per type, the complete parsed pairs of a file: (text A, text B, record A)."""
    sides: dict[str, dict[str, dict]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("text"):
                sides[r["pair_id"]][r["pair_role"]] = r
    out = defaultdict(list)
    for roles in sides.values():
        if set(roles) == {"A", "B"}:
            out[roles["A"]["pair_type"]].append((roles["A"]["text"], roles["B"]["text"], roles["A"]))
    return out


def main() -> None:
    """Score every instruction per generator; write the table and the optional sample."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, default=0, help="pairs per type and generator for reading by hand")
    p.add_argument("--review", action="store_true", help="draw the adherence review sample (REVIEW_SIZES)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # Example sides of the template, to catch copies.
    plan = json.loads(PLAN.read_text(encoding="utf-8"))["types"]
    examples = {t: {dedup_key(s) for pair in v["pairs"] for s in pair} for t, v in plan.items()}
    data = {g: {"generated": load_pairs(SYN / f"sg04_{g}.jsonl"), "selected": load_pairs(SYN / f"sg04_{g}.selected.jsonl")}
            for g, _ in GENS}

    def share(pairs: list, check) -> str:
        return f"{100 * sum(bool(check(a, b)) for a, b, _ in pairs) / len(pairs):.1f}%" if pairs else "–"

    header = ["Instruction", "Check"] + [f"{gn} {s}" for _, gn in GENS for s in ("gen.", "sel.")]
    md = ["# SG04: do the pairs follow the prompt instructions?", "",
          "Generated by `python -m src.sentiment.sg04_adherence`. Do not edit by hand. Share of pairs passing each check. "
          "gen. = all parsed complete pairs; sel. = the 2,000 pairs trained on. `exact` = a fact of the text; `keyword` = "
          "a rough proxy from hand-written word lists, not validated. Whether B is really sarcastic or A really neutral "
          "needs reading by hand.", ""]
    common = [("Pair is close: word overlap of A and B at least 0.5", "exact", lambda a, b: overlap(a, b) >= 0.5),
              ("A and B differ in words, not only punctuation or emoji", "exact", lambda a, b: words(a) != words(b)),
              ("No template placeholder such as [name]", "exact", lambda a, b: not has(r"\[[^\]]*\]", a + " " + b)),
              ("Neither side copies a template example", "exact", None)]
    for t, name in TYPE_NAMES.items():
        md += [f"## {name} ({plan[t]['a']} → {plan[t]['b']})", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for label, kind, check in CHECKS[t] + common:
            fn = check or (lambda a, b, t=t: dedup_key(a) not in examples[t] and dedup_key(b) not in examples[t])
            cells = [share(data[g][s].get(t, []), fn) for g, _ in GENS for s in ("generated", "selected")]
            md.append(f"| {label} | {kind} | " + " | ".join(cells) + " |")
        mean = [f"{sum(overlap(a, b) for a, b, _ in data[g][s].get(t, [])) / max(1, len(data[g][s].get(t, []))):.2f}"
                for g, _ in GENS for s in ("generated", "selected")]
        md.append("| Mean word overlap of A and B | exact | " + " | ".join(mean) + " |")
        md.append("| Pairs | | " + " | ".join(f"{len(data[g][s].get(t, [])):,}" for g, _ in GENS for s in ("generated", "selected")) + " |")
        md.append("")
    OUT.write_text("\n".join(md), encoding="utf-8", newline="\n")
    print("\n".join(md))

    # Seeded sample of the trained pairs for reading by hand.
    if args.sample:
        rows = []
        for t in TYPE_NAMES:
            for g, gn in GENS:
                pairs = data[g]["selected"].get(t, [])
                for a, b, r in random.Random(f"{args.seed}:{t}:{g}").sample(pairs, min(args.sample, len(pairs))):
                    rows.append({"type": TYPE_NAMES[t], "generator": gn, "variety": r["dialect"], "hint": r["hint"],
                                 "label_a": plan[t]["a"], "tweet_a": a, "label_b": plan[t]["b"], "tweet_b": b,
                                 "a_ok": "", "b_ok": "", "note": ""})
        with open(SAMPLE, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} pairs to {SAMPLE}")

    # Review sample: never overwrites a file that may already hold verdicts.
    if args.review:
        if REVIEW.exists():
            sys.exit(f"{REVIEW} exists, not overwritten")
        rows = []
        for t, size in REVIEW_SIZES.items():
            block = []
            for g, gn in GENS:
                pairs = data[g]["selected"][t]
                for a, b, r in random.Random(f"review:{args.seed}:{t}:{g}").sample(pairs, size):
                    block.append({"type": TYPE_NAMES[t], "variety": r["dialect"], "hint": r["hint"],
                                  "label_a": plan[t]["a"], "tweet_a": a, "label_b": plan[t]["b"], "tweet_b": b,
                                  "a_ok": "", "b_ok": "", "note": "", "generator": gn, "pair_id": r["pair_id"]})
            random.Random(f"review:{args.seed}:{t}").shuffle(block)
            rows += block
        with open(REVIEW, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} pairs to {REVIEW}")


if __name__ == "__main__":
    sys.exit(main())
