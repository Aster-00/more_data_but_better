"""Build the label-check workbook: a seeded random sample of every generated set, for reading by hand.

One tab per dataset (ArSarcasm, EESA, MADAR) plus a README tab. Each row is one text. Pairs are
sampled whole and shown as two rows, A directly above B. The generator is not shown; the key file
maps every row ID back to its set, generator and request.

Columns filled here: ID, run type, further instructions, text, the class asked for, the computed
checks (share of English words: src/sentiment/cmi.py; shared words of a pair:
src/sentiment/sg04_adherence.py; Arabic script only). Columns left empty are filled by the reader.

Outputs in the config's out_dir (never overwritten; a new version needs a new out_dir):
  label_check.xlsx        the workbook, uploaded to Google Drive as a Google Sheet
  label_check_key.jsonl   one line per row: row ID, set, generator, request, the text
  label_check_meta.json   config, seed, git commit, file hashes, row counts

Usage:
  python scripts/quality/build_label_check_sheets.py --config configs/label_check.json
  python scripts/quality/build_label_check_sheets.py --config configs/label_check.json --limit 4   # tiny mode
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

from src.data.build_dataset import git_commit, sha256  # noqa: E402
from src.quality.measure import LATIN_LETTER_RE, PLACEHOLDER_RE  # noqa: E402
from src.sentiment.cmi import text_stats  # noqa: E402
from src.sentiment.sg04_adherence import overlap  # noqa: E402

SENT_DIALECT = {"msa": "MSA", "egypt": "Egyptian", "gulf": "Gulf", "levant": "Levantine", "magreb": "Maghrebi"}
MADAR_DIALECT = {"EGY": "Egyptian", "GLF": "Gulf", "IRQ": "Iraqi", "LEV": "Levantine", "MGH": "Maghrebi"}
SENT_WORD = {"POS": "positive", "NEG": "negative", "NEU": "neutral"}
SENTIMENTS = ["POS", "NEG", "NEU", "unclear"]
YES_PARTLY_NO = ["yes", "partly", "no"]
PROBLEMS = ["MSA", "unnatural", "off-topic"]
NONE_GIVEN = "none given"
NOT_APPLICABLE = "-"

# What tweets A and B are in the targeted ArSarcasm pairs (prompts/sentiment/pairs_targeted_v1.json).
TARGETED_TYPES = {
    "news_bad": ("News headline, bad event",
                 "a headline that only reports the event, no opinion or feeling (neutral)",
                 "the same event, with the writer's own anger, sadness or criticism added (negative)"),
    "news_good": ("News headline, good event",
                  "a headline that only reports the event, no opinion or feeling (neutral)",
                  "the same event, with the writer's own joy, pride or congratulations added (positive)"),
    "complaint": ("Short dialect complaint (under 15 words)",
                  "a complaint about an everyday situation: annoyed, disappointed, bored or fed up (negative)",
                  "the same situation as plain information or a question, no complaint (neutral)"),
    "lyric_pos": ("Song lines",
                  "only quotes one or two invented lines in the style of the singer or poet, no opinion (neutral)",
                  "about the same singer or poet in the writer's own words, praising the song (positive)"),
    "lyric_neg": ("Sad song lines",
                  "only quotes one or two invented sad lines in the style of the singer or poet (neutral)",
                  "the same sad feeling as the writer's own, about their own life, without quoting (negative)"),
    "fan_post": ("Fan post",
                 "a fan post that celebrates through hashtags, emojis and short phrases, not a headline (positive)",
                 "the same celebrity, team, show or product as plain information only (neutral)"),
}

FILL_HEAD_PROGRAM = PatternFill("solid", fgColor="D9D9D9")
FILL_HEAD_READER = PatternFill("solid", fgColor="FFE699")
FILL_PROGRAM = PatternFill("solid", fgColor="F2F2F2")
FILL_PAIR_A = PatternFill("solid", fgColor="DDEBF7")
FILL_PAIR_B = PatternFill("solid", fgColor="BDD7EE")
THIN = Side(style="thin", color="BFBFBF")


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def spread(units: list, primary, secondary, n: int, rng: random.Random) -> list:
    """Draw n units: equal numbers per primary value, round-robin over the secondary values inside each."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    for u in units:
        groups[primary(u)][secondary(u)].append(u)
    keys = sorted(groups, key=str)
    rng.shuffle(keys)
    queues = {}
    for k in keys:
        subs = [groups[k][s] for s in sorted(groups[k], key=str)]
        for s in subs:
            rng.shuffle(s)
        rng.shuffle(subs)
        queues[k] = [u for tup in itertools.zip_longest(*subs) for u in tup if u is not None]
    picked = []
    for k in itertools.cycle(keys):
        if len(picked) == n or not any(queues.values()):
            break
        if queues[k]:
            picked.append(queues[k].pop(0))
    if len(picked) < n:
        raise ValueError(f"only {len(picked)} of {n} units available")
    return picked


def instructions(kind: str, family: str, r: dict) -> str:
    """The further instructions of the prompt that produced this text, in a few plain sentences."""
    shots = len(r.get("few_shot_ids") or [])
    role = r.get("pair_role")
    if kind == "arsarcasm":
        dialect = SENT_DIALECT[r["dialect"]]
        if family == "open":
            return f"One tweet in {dialect}."
        if family == "fewshot":
            return f"One tweet in {dialect}. {shots} real tweets of the same dialect and sentiment were shown as examples; write about something else."
        a, b = r["pair_labels"]
        if family == "pairs_targeted":
            name, text_a, text_b = TARGETED_TYPES[r["pair_type"]]
            this = f"This is tweet A: {text_a}." if role == "A" else f"This is tweet B: {text_b}."
            other = f"Tweet B (next row): {text_b}." if role == "A" else "Tweet A is the row above."
            return (f"Text type: {name}. Subject given: {r.get('hint')}. In {dialect}. {this} {other} "
                    "B stays as close to A as possible and changes only what decides the sentiment.")
        this = (f"This is tweet A ({SENT_WORD[a]})." if role == "A"
                else f"This is tweet B: tweet A (row above) changed as little as possible so that it becomes {SENT_WORD[b]}.")
        return (f"A and B are about the same subject, in {dialect}. {this} "
                "No text type given; a real tweet was shown for the subject, not to be copied.")
    if kind == "eesa":
        base = "Egyptian YouTube comment, mostly Arabic script, mixing in English words where they come naturally."
        if family == "open":
            return base
        if family == "fewshot":
            return f"{base} {shots} real comments of the same sentiment were shown as examples."
        if family == "fewshot_typed":
            return (f"{base} {shots} real comments of the same sentiment were shown as examples, all of the type "
                    f"\"{r['controls'].get('type')}\" (the type is not named in the prompt).")
        if family == "steered":
            return f"{base} Same prompt as zero-shot; the model was steered towards the sentiment (not an instruction)."
        mix = "About 1 word in 5 from the other language. Arabic words in Arabic script, English words in Latin letters, no Franco-Arabic, no MSA."
        if family == "matrix_nm":
            return f"YouTube comment that mixes Egyptian Arabic and English. {mix}"
        if family == "matrix_dm":
            return f"YouTube comment: an Egyptian Arabic sentence with English words placed inside it. {mix}"
        if family == "matrix_em":
            return f"YouTube comment: an English sentence with Egyptian Arabic words placed inside it. {mix}"
    if kind == "madar":
        base = "Short everyday or travel sentence, Arabic script only, no English or French words."
        if family == "open":
            return base
        if family == "fewshot":
            return f"{base} {shots} real sentences of the dialect were shown as examples."
        a, b = (MADAR_DIALECT[d] for d in r["pair_labels"])
        this = (f"This is sentence A ({a}); sentence B (next row) is the same sentence in {b}." if role == "A"
                else f"This is sentence B ({b}): the same sentence as A (row above, {a}).")
        return f"{base} {this} A and B must mean the same thing and differ only where the two dialects differ. Real example pairs were shown."
    raise ValueError(f"no instructions for {kind} / {family}")


def sample_tab(tab: dict, cfg: dict, rng: random.Random, limit: int | None) -> list[list[dict]]:
    """Sample every set of a tab; returns shuffled units (a unit is one text or one whole pair)."""
    kind = tab["kind"]
    per_set = limit or cfg["per_set"]
    units: list[list[dict]] = []
    for spec, gen in itertools.product(tab["sets"], cfg["generators"]):
        path = Path(spec["path"].format(gen=gen))
        records = load_jsonl(path)
        meta = {"set": f"{spec['id']}_{gen}", "set_family": spec["id"], "generator": gen,
                "run_type": spec["run_type"], "family": spec["family"], "source_file": path.as_posix()}
        if "pairs" in spec["family"]:
            pairs: dict = defaultdict(dict)
            for r in records:
                pairs[r["pair_id"]][r["pair_role"]] = r
            whole = [[p["A"], p["B"]] for p in pairs.values() if set(p) == {"A", "B"}]
            picked = spread(whole, lambda u: u[0]["pair_type"], lambda u: u[0]["dialect"], per_set // 2, rng)
        else:
            label = "dialect" if kind == "madar" else "sentiment"
            second = (lambda u: u[0]["controls"].get("type")) if kind == "eesa" else (lambda u: u[0]["dialect"])
            picked = spread([[r] for r in records], lambda u: u[0][label], second, per_set, rng)
        for unit in picked:
            units.append([{**meta, "record": r, "instructions": instructions(kind, spec["family"], r)} for r in unit])
    real = load_jsonl(Path(tab["real"]))
    label = "dialect" if kind == "madar" else "sentiment"
    second = (lambda u: u[0].get("city")) if kind == "madar" else (lambda u: u[0]["dialect"])
    meta = {"set": "real", "set_family": "real", "generator": None, "run_type": "Real text", "family": "real",
            "source_file": Path(tab["real"]).as_posix()}
    for unit in spread([[r] for r in real], lambda u: u[0][label], second, limit or cfg["real_per_dataset"], rng):
        units.append([{**meta, "record": unit[0], "instructions": "Real text from the training data: no prompt."}])
    rng.shuffle(units)
    return units


def arabic_only(text: str) -> str:
    """'yes' if the text has no Latin letter (links and mentions removed)."""
    return "no" if LATIN_LETTER_RE.search(PLACEHOLDER_RE.sub(" ", text)) else "yes"


def columns(kind: str) -> list[dict]:
    """Column layout of a tab: key, header, who fills it, width, dropdown values."""
    c = [dict(key="id", head="ID", width=9),
         dict(key="run_type", head="Run type", width=24),
         dict(key="instructions", head="Further instructions in the prompt", width=52)]
    if kind != "eesa":
        c.append(dict(key="pair", head="Pair", width=6))
    c.append(dict(key="text", head="Text", width=62, rtl=True))
    if kind == "arsarcasm":
        c += [dict(key="asked", head="Sentiment asked", width=11),
              dict(key="asked2", head="Dialect asked", width=11),
              dict(key="mine", head="Correct sentiment", width=12, reader=True, choices=SENTIMENTS),
              dict(key="mine2", head="Correct dialect", width=12, reader=True, choices=[*SENT_DIALECT.values(), "unclear"]),
              dict(key="ok", head="Sentiment correct? (formula)", width=11),
              dict(key="ok2", head="Dialect correct? (formula)", width=11),
              dict(key="q1", head="Text type as asked?", width=11, reader=True, choices=[*YES_PARTLY_NO, NONE_GIVEN]),
              dict(key="q2", head="Pair as asked? (B rows: same subject, B changes only what it should)", width=16,
                   reader=True, choices=[*YES_PARTLY_NO, NOT_APPLICABLE]),
              dict(key="shared", head="Computed: words shared by A and B", width=11)]
    elif kind == "eesa":
        c += [dict(key="asked", head="Sentiment asked", width=11),
              dict(key="mine", head="Correct sentiment", width=12, reader=True, choices=SENTIMENTS),
              dict(key="ok", head="Sentiment correct? (formula)", width=11),
              dict(key="q1", head="Further instructions followed?", width=13, reader=True, choices=[*YES_PARTLY_NO, NONE_GIVEN]),
              dict(key="english", head="Computed: share of English words", width=11)]
    else:
        c += [dict(key="asked", head="Dialect asked", width=11),
              dict(key="mine", head="Correct dialect", width=12, reader=True, choices=[*MADAR_DIALECT.values(), "MSA", "unclear"]),
              dict(key="ok", head="Dialect correct? (formula)", width=11),
              dict(key="q2", head="Same meaning as A? (B rows)", width=12, reader=True, choices=[*YES_PARTLY_NO, NOT_APPLICABLE]),
              dict(key="arabic_only", head="Computed: Arabic script only", width=11),
              dict(key="shared", head="Computed: words shared by A and B", width=11)]
    c += [dict(key="problem", head="Problem", width=12, reader=True, choices=PROBLEMS),
          dict(key="note", head="Note", width=30, reader=True)]
    return c


def row_values(kind: str, item: dict, partner: dict | None) -> dict:
    """The program-filled cells of one row."""
    r = item["record"]
    role = r.get("pair_role") if item["family"] != "real" else None
    v = {"run_type": item["run_type"], "instructions": item["instructions"], "pair": role or "", "text": r["text"]}
    if kind == "madar":
        v["asked"] = MADAR_DIALECT[r["dialect"]]
        v["arabic_only"] = arabic_only(r["text"])
    else:
        v["asked"] = r["sentiment"]
        v["asked2"] = SENT_DIALECT[r["dialect"]]
    if kind == "eesa":
        v["english"] = round(text_stats(r["text"])["latin_word_share"], 3)
        if item["family"] == "real":
            v["q1"] = NONE_GIVEN
    if kind == "arsarcasm" and item["family"] != "pairs_targeted":
        v["q1"] = NONE_GIVEN
    if partner is not None:
        v["shared"] = round(overlap(r["text"], partner["record"]["text"]), 3)
    if "q2" in {c["key"] for c in columns(kind)} and role != "B":
        v["q2"] = NOT_APPLICABLE
    return v


def write_tab(ws, kind: str, prefix: str, units: list[list[dict]]) -> list[dict]:
    """Write one dataset tab; returns the key lines of its rows."""
    cols = columns(kind)
    letter = {c["key"]: get_column_letter(i + 1) for i, c in enumerate(cols)}
    n_rows = sum(len(u) for u in units)
    for i, c in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=i, value=c["head"])
        cell.font = Font(bold=True)
        cell.fill = FILL_HEAD_READER if c.get("reader") else FILL_HEAD_PROGRAM
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.border = Border(bottom=THIN)
        ws.column_dimensions[letter[c["key"]]].width = c["width"]
        if c.get("choices"):
            dv = DataValidation(type="list", formula1='"' + ",".join(c["choices"]) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{letter[c['key']]}2:{letter[c['key']]}{n_rows + 1}")
    ws.row_dimensions[1].height = 62
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{n_rows + 1}"

    key_lines, row = [], 1
    for unit in units:
        for j, item in enumerate(unit):
            row += 1
            partner = unit[1 - j] if len(unit) == 2 else None
            values = row_values(kind, item, partner)
            values["id"] = f"{prefix}-{row - 1:04d}"
            values["ok"] = (f'=IF({letter["mine"]}{row}="","",IF({letter["mine"]}{row}="unclear","unclear",'
                            f'IF({letter["mine"]}{row}={letter["asked"]}{row},"yes","no")))')
            if "ok2" in letter:
                values["ok2"] = (f'=IF({letter["mine2"]}{row}="","",IF({letter["mine2"]}{row}="unclear","unclear",'
                                 f'IF({letter["mine2"]}{row}={letter["asked2"]}{row},"yes","no")))')
            for i, c in enumerate(cols, start=1):
                cell = ws.cell(row=row, column=i, value=values.get(c["key"]))
                if c.get("rtl"):
                    cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="right", readingOrder=2)
                    cell.font = Font(size=13)
                else:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                if not c.get("reader"):
                    cell.fill = FILL_PROGRAM
                if c["key"] == "pair" and values["pair"]:
                    cell.fill = FILL_PAIR_A if values["pair"] == "A" else FILL_PAIR_B
                if c["key"] in ("english", "shared") and values.get(c["key"]) is not None:
                    cell.number_format = "0%"
            r = item["record"]
            key_lines.append({"row_id": values["id"], "tab": ws.title, "sheet_row": row, "set": item["set"],
                              "set_family": item["set_family"], "run_type": item["run_type"],
                              "generator": item["generator"], "source_file": item["source_file"],
                              "text_id": r.get("text_id"), "request_id": r.get("request_id"),
                              "pair_id": r.get("pair_id") if partner else None, "pair_role": values["pair"] or None,
                              "asked": values.get("asked"), "asked_dialect": values.get("asked2"),
                              "pair_type": r.get("pair_type"), "controls": r.get("controls"),
                              "computed": {k: values[k] for k in ("english", "shared", "arabic_only") if k in values},
                              "text": r["text"]})
    return key_lines


def real_pair_overlap(path: Path) -> list[tuple[str, float, int]]:
    """Mean shared-word share of real MADAR sentence pairs, per pair of dialects."""
    by_sentence: dict = defaultdict(dict)
    for r in load_jsonl(path):
        by_sentence[r["sentence_id"]][r["dialect"]] = r["text"]
    sums: dict = defaultdict(list)
    for texts in by_sentence.values():
        for a, b in itertools.combinations(sorted(texts), 2):
            sums[(a, b)].append(overlap(texts[a], texts[b]))
    return [(f"{MADAR_DIALECT[a]} - {MADAR_DIALECT[b]}", sum(v) / len(v), len(v)) for (a, b), v in sorted(sums.items())]


def write_readme(ws, cfg: dict, tab_info: list[dict], reference: list[tuple[str, float, int]]) -> None:
    """The README tab: progress, how to fill the columns, what the computed columns are."""
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 16
    ws.column_dimensions["D"].width = 80
    lines: list[list] = [["Label check: manual reading of a random sample of the generated sets"], [],
                         ["Progress", "Rows", "Answered", "How it is counted"]]
    for t in tab_info:
        col = t["letter"]["mine"]
        lines.append([t["name"], t["rows"], f"=COUNTA('{t['name']}'!{col}2:{col}{t['rows'] + 1})",
                      "rows with a correct class chosen"])
    lines += [[], ["Seconds for the first 30 texts", "", "", "fill in after timing the first 30 rows"], [],
              ["How to fill a row"],
              ["1", "", "", "Read the text. Yellow headers are yours to fill; grey columns are filled by the program."],
              ["2", "", "", "Correct class first: choose the class you think the text really has. \"Correct?\" is then worked out by a formula from the class asked for."],
              ["3", "", "", "Then the instruction questions: yes / partly / no. \"none given\" and \"-\" are already filled in where the question does not apply."],
              ["4", "", "", "Problem: only if there is one (MSA / unnatural / off-topic). Note: anything else."],
              ["Pairs", "", "", "The two texts of a pair are in two rows, A directly above B. Each gets its own correct class. The pair question is answered on the B row only."],
              ["Real texts", "", "", f"{cfg['real_per_dataset']} real training texts per dataset are mixed in as a reference (run type \"Real text\"; the class shown is the dataset's own label)."],
              [],
              ["Computed columns (not decided by hand)"],
              ["Share of English words", "", "", "EESA: Latin-script words (2+ letters) divided by all words; src/sentiment/cmi.py."],
              ["Words shared by A and B", "", "", "Pairs: words in both texts divided by words in either text (word Jaccard); src/sentiment/sg04_adherence.py. A program counts words; it cannot tell whether the meaning is right."],
              ["Arabic script only", "", "", "MADAR: yes if the text has no Latin letter."],
              [],
              ["Reference: words shared by real MADAR pairs", "Mean", "Pairs", "The same sentence in two dialects, MADAR train. Two dialects can need different words, so generated pairs are not expected to reach 100%."]]
    lines += [[name, round(mean, 3), n] for name, mean, n in reference]
    lines += [[], ["Sample"], ["Texts per generated set", cfg["per_set"]], ["Seed", cfg["seed"]],
              ["Generators (hidden in the tabs)", ", ".join(cfg["generators"])]]
    for t in tab_info:
        lines.append([f"{t['name']} run types", "", "", "; ".join(t["run_types"])])
    for i, line in enumerate(lines, start=1):
        for j, value in enumerate(line, start=1):
            cell = ws.cell(row=i, column=j, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if len(line) == 1 or (i == 3):
                cell.font = Font(bold=True)
            if isinstance(value, float):
                cell.number_format = "0%"


def main() -> None:
    """Sample, write the workbook, the key file and the meta file."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="tiny mode: N texts per set, output in <out_dir>_limitN")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = Path(cfg["out_dir"] + (f"_limit{args.limit}" if args.limit else ""))
    if (out / "label_check.xlsx").exists() and not args.limit:
        sys.exit(f"{out} already holds a workbook; a new version needs a new out_dir (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    readme = wb.active
    readme.title = "README"
    key_lines, tab_info, hashes, reference = [], [], {}, []
    for tab in cfg["tabs"]:
        rng = random.Random(f"{cfg['seed']}:{tab['name']}")
        units = sample_tab(tab, cfg, rng, args.limit)
        ws = wb.create_sheet(tab["name"])
        lines = write_tab(ws, tab["kind"], tab["prefix"], units)
        key_lines += lines
        cols = columns(tab["kind"])
        tab_info.append({"name": tab["name"], "rows": len(lines),
                         "letter": {c["key"]: get_column_letter(i + 1) for i, c in enumerate(cols)},
                         "run_types": [s["run_type"] for s in tab["sets"]]})
        for path in {line["source_file"] for line in lines}:
            hashes[path] = sha256(Path(path))
        if tab.get("real_parallel"):
            reference = real_pair_overlap(Path(tab["real_parallel"]))
        print(f"{tab['name']}: {len(lines)} rows, {len(units)} units")
    write_readme(readme, cfg, tab_info, reference)
    wb.save(out / "label_check.xlsx")
    with (out / "label_check_key.jsonl").open("w", encoding="utf-8") as f:
        for line in key_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    meta = {"config_file": args.config.as_posix(), "config": cfg, "limit": args.limit, "git_commit": git_commit(),
            "rows": {t["name"]: t["rows"] for t in tab_info}, "source_sha256": hashes,
            "workbook_sha256": sha256(out / "label_check.xlsx")}
    (out / "label_check_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out / 'label_check.xlsx'} ({len(key_lines)} rows)")


if __name__ == "__main__":
    main()
