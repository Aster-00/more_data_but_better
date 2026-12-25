"""Collect the scores of the MADAR MA1 dialect runs (D-043) into tables: mean ± std over seeds.

The dialect counterpart of src/sentiment/summarize_runs.py, for single-label region classification:
classes come from each run's config, there is no F1-PN, and the main score is macro F1 (accuracy is
reported next to it). configs/dialect/runs.json maps a result folder (name without "_seed<N>") to its
run (DR<NN>) and model tag; a run on generated data names its set in "run_data". Folders listed under
"not_results" (smoke tests) are skipped; tiny-subset folders ("_limit<N>") are always skipped; any other
folder missing from the registry is kept under run "unassigned", so nothing is dropped silently.

Outputs (docs/tables, generated, never edited by hand):
  madar_summary.csv   one row per model x split, full precision
  madar_summary.md    per run: dev and test side by side, per-class F1; then the mean over the 7 BERTs
                      per run and set, with the change against DR01 (real only) on the same BERTs and the
                      number of BERTs above their own DR01 score; then the paired comparisons listed in the
                      registry ("comparisons"): A against B over the 21 BERT x generator cells, mean change,
                      wins / losses / ties, two-sided exact sign test with Holm adjustment per split, the change
                      in per-region F1 and in test errors between DR05's target region pairs

Dev (MA1 dev, 1,000 sentences) chose nothing except where a run's notes say so (DR05's pair types came
from the DR01 dev confusion table). Test (MA1 test, 1,000 sentences) was scored once per model.

Usage:
  python -m src.evaluation.summarize_dialect_runs
  python -m src.evaluation.summarize_dialect_runs --out-dir <folder>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RUNS_DIR = Path("results/dialect/runs")
REGISTRY = Path("configs/dialect/runs.json")
OUT_DIR = Path("docs/tables")
SPLITS = ("dev", "test")
BERTS = ["marbertv2", "arabertv02_twitter", "marbert", "camelbert_mix", "camelbert_da", "arbert", "arbertv2"]
BASELINE = "DR01"   # overridden by the registry's "baseline"
NAMES = {"marbert": "MARBERT", "marbertv2": "MARBERTv2", "arabertv02_twitter": "AraBERTv02-Twitter", "arbert": "ARBERT",
         "arbertv2": "ARBERTv2", "camelbert_mix": "CAMeLBERT-mix", "camelbert_da": "CAMeLBERT-DA",
         "fanar": "Fanar", "jais2": "Jais-2", "aya": "Aya", "qwen3": "Qwen3", "falcon_h1": "Falcon-H1"}
TABLE_BERTS = ["marbert", "marbertv2", "arabertv02_twitter", "arbert", "arbertv2", "camelbert_mix", "camelbert_da"]
LLMS = ["fanar", "jais2", "aya", "qwen3", "falcon_h1"]
GENS = ["aya", "fanar", "qwen3"]


def load_logs(skip: set[str], pattern: str = "") -> dict[str, list[dict]]:
    """Train logs of every finished result folder matching `pattern`, grouped by folder name without "_seed<N>"."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for run_dir in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        key = re.sub(r"_seed\d+$", "", run_dir.name)
        if (re.search(r"_limit\d+$", run_dir.name) or key in skip or not re.search(pattern, run_dir.name)
                or not (run_dir / "train_log.json").exists()):
            continue
        log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8"))
        log["seed"] = log["config"]["seed"]
        groups[key].append(log)
    for logs in groups.values():
        logs.sort(key=lambda log: log["seed"])
    return groups


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def make_rows(member: dict, folder: str, logs: list[dict], run_data: dict, classes: list[str]) -> list[dict]:
    """The dev and test rows of one model: labels, then every score as mean and std over seeds."""
    generation = run_data.get(member["run"], {}).get("generation", "")
    classifier, generator = member["model"].rsplit("_", 1) if generation else (member["model"], "")
    rows = []
    for split in SPLITS:
        scores = [log[split] for log in logs if log.get(split)]
        if len(scores) != len(logs):
            continue
        row = {"run": member["run"], "id": f"{member['run']}-{member['model']}", "generation": generation,
               "classifier": classifier, "generator": generator, "split": split, "seeds": len(scores),
               "seed_list": " / ".join(str(log["seed"]) for log in logs),
               "seed_f1": " / ".join(f"{s['macro']['f1']:.2f}" for s in scores)}
        for name, get in (("macro_f1", lambda s: s["macro"]["f1"]), ("macro_precision", lambda s: s["macro"]["precision"]),
                          ("macro_recall", lambda s: s["macro"]["recall"]), ("accuracy", lambda s: s["accuracy"])):
            row[name], row[f"{name}_std"] = mean_std([get(s) for s in scores])
        row["weighted_f1"], row["weighted_f1_std"] = mean_std([
            sum(s["per_class"][c]["f1"] * s["per_class"][c]["gold"] for c in classes)
            / sum(s["per_class"][c]["gold"] for c in classes) for s in scores])
        for c in classes:
            row[f"f1_{c}"], row[f"f1_{c}_std"] = mean_std([s["per_class"][c]["f1"] for s in scores])
        for c in classes:
            for m in ("precision", "recall"):
                row[f"{m}_{c}"], row[f"{m}_{c}_std"] = mean_std([s["per_class"][c][m] for s in scores])
        for k in ("n_train", "n_train_real", "n_train_synthetic"):
            row[k] = logs[0].get(k, "")
        row["peak_vram_mib"] = statistics.fmean(log.get("peak_vram_mib") or 0 for log in logs)
        row["best_epochs"] = " / ".join(str(log.get("best_epoch")) for log in logs)
        row["minutes_per_seed"] = statistics.fmean(log["total_seconds"] for log in logs) / 60
        row["folder"] = folder
        rows.append(row)
    return rows


def pm(row: dict, key: str) -> str:
    """A score as "mean ± std" (std left out for one seed)."""
    return f"{row[key]:.2f}" if row["seeds"] < 2 else f"{row[key]:.2f} ± {row[key + '_std']:.2f}"


def bert_means(rows: list[dict], registry: dict) -> list[str]:
    """Mean over the 7 BERTs per run and set, against DR01 on the same BERTs, per split."""
    by = defaultdict(dict)
    for r in rows:
        if r["classifier"] in BERTS:
            by[(r["run"], r["generator"], r["split"])][r["classifier"]] = r
    out = [f"| Run | Set | Split | BERTs | Seeds each | Macro F1 | Δ vs {BASELINE} | BERTs above {BASELINE} | Accuracy |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (run, gen, split), members in sorted(by.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        base = by.get((BASELINE, "", split), {})
        same = [b for b in members if b in base]
        mean = statistics.fmean(m["macro_f1"] for m in members.values())
        acc = statistics.fmean(m["accuracy"] for m in members.values())
        if run == BASELINE or not same:
            delta, above = "", ""
        else:
            delta = f"{mean - statistics.fmean(base[b]['macro_f1'] for b in same):+.2f}"
            above = f"{sum(members[b]['macro_f1'] > base[b]['macro_f1'] for b in same)} of {len(same)}"
        seeds = "/".join(sorted({str(m["seeds"]) for m in members.values()}))
        label = "real only" if not gen else f"+ {registry['run_data'][run]['generation']} {gen}"
        out.append(f"| {run} | {label} | {split} | {len(members)} | {seeds} | {mean:.2f} | {delta} | {above} | {acc:.2f} |")
    return out


def seed_score(row: dict, seed: int) -> float | None:
    """One seed's macro F1 from a row's per-seed list, or None."""
    for s, f in zip(row["seed_list"].split(" / "), row["seed_f1"].split(" / ")):
        if s == str(seed):
            return float(f)
    return None


def paired_table(run: str, ref: str, generation: str, cell: dict, planned: set) -> list[str]:
    """One run against another run on generated data: two columns per generator, `ref` and `run` with its change.

    Every change is against `ref` with the same classifier and the same generator. BERTs: means over seeds;
    LLMs: seed 42 in both runs. The mean rows use only classifiers that have both scores.
    """
    out = [f"**{run} (+ {generation}) against {ref}, same generator**", "",
           "| Classifier | " + " | ".join(f"{ref} + {NAMES[g]} | {run} + {NAMES[g]}" for g in GENS) + " |",
           "|---|" + "---|---|" * len(GENS)]
    for group, label in ((TABLE_BERTS, "BERTs"), (LLMS, "LLMs")):
        both: dict[str, list[tuple[float, float]]] = {g: [] for g in GENS}
        shown = 0
        for c in group:
            if not any((r, c, g) in cell or (r, c, g) in planned for r in (run, ref) for g in GENS):
                continue
            shown += 1
            line = f"| {NAMES[c]}{' (LLM)' if c in LLMS else ''} |"
            for g in GENS:
                if g == c:
                    line += " – | – |"
                    continue
                a, b = cell.get((run, c, g)), cell.get((ref, c, g))
                line += f" {pm(b, 'macro_f1')} |" if b else " -- |"
                if a and b:
                    both[g].append((a["macro_f1"], b["macro_f1"]))
                    line += f" {a['macro_f1']:.2f} ({a['macro_f1'] - b['macro_f1']:+.2f}) |"
                else:
                    line += f" {a['macro_f1']:.2f} |" if a else " -- |"
            out.append(line)
        if any(both.values()):
            line = f"| **Mean of {shown} BERTs** |" if label == "BERTs" else "| **Mean of the LLMs with both runs** |"
            for g in GENS:
                v, todo = both[g], sum((run, c, g) in planned for c in group)
                part = f" ({len(v)} of {todo} done)" if len(v) < todo else ""
                line += (f" **{statistics.fmean(b for _, b in v):.2f}** | **{statistics.fmean(a for a, _ in v):.2f} "
                         f"({statistics.fmean(a - b for a, b in v):+.2f})**{part} |" if v else " -- | -- |")
            out.append(line)
    return out + [""]


def per_model_tables(rows: list[dict], registry: dict, split: str = "test") -> list[str]:
    """One table per run on generated data, in the style of the SR04-EASA tables: rows = classifiers,
    columns = real only and + each generator's set, each cell the score and its change from real only.

    BERTs: mean over seeds against the same BERT's real-only mean. LLMs: seed 42 only (their runs on
    generated data have one seed), against the same LLM's real-only seed-42 score; – = the LLM's own set
    (never run); -- = a run in the registry that has not finished yet.
    """
    cell = {(r["run"], r["classifier"], r["generator"]): r for r in rows if r["split"] == split}
    planned = {(m["run"], *m["model"].rsplit("_", 1)) for m in registry["members"].values()
               if m["run"] in registry["run_data"]}
    base = {c: cell[(BASELINE, c, "")] for c in TABLE_BERTS + LLMS if (BASELINE, c, "") in cell}
    out = [f"## Per-model results ({split} macro F1; BERTs: mean ± std over 3 seeds; LLMs: seed 42 only)", "",
           f"Rows: classifiers; columns: {BASELINE} (real only) and real + one generator's set. Each cell: the score "
           f"and, in brackets, its change from the same classifier's {BASELINE} score. LLMs are compared with their "
           f"{BASELINE} seed-42 run; – = the LLM's own generator's set (not run); -- = not finished yet. "
           "A run whose registry entry names another run on generated data (`compare_to`) gets two columns per generator "
           "instead: that run and this one, with the change against it for the same classifier and generator. DR05 / DR05-2k dev scores are dev-informed "
           "(its pair types came from the dev confusion table); test is not.", ""]
    plain = [r for r in registry["runs"] if r not in registry["run_data"] and any(k[0] == r for k in cell)]
    if plain:   # runs without a generated set (zero-shot, real only): one column each
        out += ["**" + ", ".join(plain) + " (no generated set)**", "",
                "| Classifier | " + " | ".join(plain) + " |", "|---|" + "---|" * len(plain)]
        for c in TABLE_BERTS + LLMS:
            if any((r, c, "") in cell for r in plain):
                out.append(f"| {NAMES[c]}{' (LLM)' if c in LLMS else ''} | " + " | ".join(
                    pm(cell[(r, c, "")], "macro_f1") if (r, c, "") in cell else "" for r in plain) + " |")
        out.append("")
    for run, info in registry["run_data"].items():
        if not any(k[0] == run for k in cell):
            continue
        ref = info.get("compare_to", BASELINE)
        if ref != BASELINE:
            out += paired_table(run, ref, info["generation"], cell, planned)
            continue
        out += [f"**{run} (+ {info['generation']})**", "",
                f"| Classifier | {BASELINE} (real only) | " + " | ".join(f"+ {NAMES[g]}" for g in GENS) + " |",
                "|---|---|" + "---|" * len(GENS)]
        means = {g: [] for g in GENS}
        for c in TABLE_BERTS:
            if c not in base:
                continue
            b = base[c]
            line = f"| {NAMES[c]} | {pm(b, 'macro_f1')} |"
            for g in GENS:
                r = cell.get((run, c, g))
                if r:
                    means[g].append((r["macro_f1"], b["macro_f1"]))
                    line += f" {r['macro_f1']:.2f} ({r['macro_f1'] - b['macro_f1']:+.2f}) |"
                else:
                    line += " -- |"
            out.append(line)
        if any(means.values()):
            bm = statistics.fmean(base[c]["macro_f1"] for c in TABLE_BERTS if c in base)
            line = f"| **Mean of {sum(c in base for c in TABLE_BERTS)} BERTs** | **{bm:.2f}** |"
            for g in GENS:
                v = means[g]
                line += (f" **{statistics.fmean(a for a, _ in v):.2f} ({statistics.fmean(a - b for a, b in v):+.2f})** |"
                         if v else " |")
            out.append(line)
        changes = {g: [] for g in GENS}
        for c in LLMS:
            if not any((run, c, g) in cell or (run, c, g) in planned for g in GENS):
                continue
            b42 = seed_score(base[c], 42) if c in base else None
            line = f"| {NAMES[c]} (LLM) | {b42:.2f} |" if b42 is not None else f"| {NAMES[c]} (LLM) | -- |"
            for g in GENS:
                r = cell.get((run, c, g))
                if g == c:
                    line += " – |"
                elif r and b42 is not None:
                    changes[g].append(r["macro_f1"] - b42)
                    line += f" {r['macro_f1']:.2f} ({r['macro_f1'] - b42:+.2f}) |"
                elif r:
                    line += f" {r['macro_f1']:.2f} |"
                else:
                    line += " -- |"
            out.append(line)
        if any(changes.values()):
            n = sum(c in base and any((run, c, g) in cell for g in GENS) for c in LLMS)
            todo = {g: sum((run, c, g) in planned for c in LLMS) for g in GENS}
            out.append(f"| **Mean change, {n} LLMs** | |" + "".join(
                (f" **{statistics.fmean(v):+.2f}**" + (f" ({len(v)} of {todo[g]} done)" if len(v) < todo[g] else "") + " |")
                if v else " -- |" for g, v in changes.items()))
        out.append("")
    return out


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def target_errors(groups: dict[str, list[dict]], registry: dict, classes: list[str]) -> dict[tuple[str, str], float]:
    """(folder, split) -> mean count (over seeds) of errors between DR05's target region pairs, both directions."""
    pairs = [(classes.index(a), classes.index(b)) for a, b in registry["target_pairs"]["pairs"]]
    out = {}
    for folder, logs in groups.items():
        for split in SPLITS:
            counts = []
            for log in logs:
                conf = log[split]["confusion"]   # rows = gold, columns = predicted, in `classes` order
                counts.append(sum(conf[i][j] + conf[j][i] for i, j in pairs))
            out[(folder, split)] = statistics.fmean(counts)
    return out


def comparisons(rows: list[dict], registry: dict, classes: list[str], terrs: dict[str, float]) -> list[str]:
    """Paired comparisons of the registry over the 21 BERT x generator cells, per split.

    A cell is one BERT with one generator's set: the mean of its 3 seeds under A minus the same under B.
    A real-only side (no generator) has one value per BERT, used for all three generators. Wins / losses /
    ties count the cells; the sign test drops ties; Holm adjusts over the comparisons of one split.
    """
    cell: dict[tuple, dict] = {}
    for r in rows:
        if r["classifier"] in BERTS:
            cell[(r["run"], r["classifier"], r["generator"], r["split"])] = r
    gens = sorted({r["generator"] for r in rows if r["generator"]})
    plan = registry.get("comparisons", [])
    out = ["## Paired comparisons (7 BERTs x 3 generators = 21 cells)", "",
           "Each cell: one BERT with one generator's set, mean of its 3 seeds under A minus the same under B "
           "(a real-only side has one value per BERT). Two-sided exact sign test over the cells, ties dropped; "
           "p (Holm) adjusts over the comparisons of one split. Improvement is claimed only when the test-split "
           "mean Δ is positive and p (Holm) < 0.05. Target-pair errors: test errors between the four region pairs "
           f"{registry['target_pairs']['run']} was aimed at ({', '.join('-'.join(x) for x in registry['target_pairs']['pairs'])}), "
           "both directions, mean per run, on the split of the table.", ""]
    for split in SPLITS:
        results = []
        for c in plan:
            deltas, region, terr = [], defaultdict(list), []
            for b in BERTS:
                for g in gens:
                    ka = (c["a"], b, g, split)
                    kb = (c["b"], b, "" if (c["b"], b, "", split) in cell else g, split)
                    if ka not in cell or kb not in cell:
                        continue
                    ra, rb = cell[ka], cell[kb]
                    deltas.append(ra["macro_f1"] - rb["macro_f1"])
                    for cl in classes:
                        region[cl].append(ra[f"f1_{cl}"] - rb[f"f1_{cl}"])
                    terr.append(terrs[(ra["folder"], split)] - terrs[(rb["folder"], split)])
            if not deltas:
                continue
            w, l = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
            results.append((c, deltas, w, l, len(deltas) - w - l, sign_test(w, l), region, terr))
        adj = holm([r[5] for r in results])
        out += [f"### {split.capitalize()}", "",
                "| A | B | Question | Cells | Mean Δ macro F1 | Wins / losses / ties | p | p (Holm) | "
                + " | ".join(f"Δ F1 {cl}" for cl in classes) + " | Δ target-pair errors |",
                "|---|---|---|---|---|---|---|---|" + "---|" * len(classes) + "---|"]
        for (c, deltas, w, l, t, pv, region, terr), pa in zip(results, adj):
            out.append(f"| {c['a']} | {c['b']} | {c['question']} | {len(deltas)} | {statistics.fmean(deltas):+.2f} | "
                       f"{w} / {l} / {t} | {pv:.3f} | {pa:.3f} | "
                       + " | ".join(f"{statistics.fmean(region[cl]):+.1f}" for cl in classes)
                       + f" | {statistics.fmean(terr):+.1f} |")
        out.append("")
    for split in SPLITS:
        base = [terrs[(r["folder"], split)] for r in rows if r["run"] == BASELINE and r["classifier"] in BERTS and r["split"] == split]
        if base:
            out.append(f"- Target-pair errors of {BASELINE} (real only) on {split}, mean of the 7 BERTs: {statistics.fmean(base):.1f} "
                       "of 1,000 sentences.")
    out.append("")
    return out


def write_markdown(registry: dict, rows: list[dict], classes: list[str], path: Path,
                   extra: list[str] | None = None, reg_path: Path = REGISTRY) -> None:
    """Per run: dev and test scores side by side and per-class F1; then the BERT means."""
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["split"]] = r
    cmd = "python -m src.evaluation.summarize_dialect_runs" + ("" if reg_path == REGISTRY else f" --registry {reg_path.as_posix()}")
    lines = [f"# {registry.get('title', 'MADAR MA1 dialect scores')}", "",
             f"Generated by `{cmd}` from `results/dialect/runs/*` and "
             f"`{reg_path.as_posix()}`. Do not edit by hand. Full precision: `{path.with_suffix('.csv').name}`.", "",
             f"- **Data:** {registry['data_note']}",
             "- **Dev** is used for reading results during the work; **test** was scored once per model and chose nothing.",
             "- **Macro F1** over the 5 regions is the main score. Scores are mean ± std over seeds; a model with "
             "1 seed has no spread and is not a result on its own.", "",
             "## Mean over the 7 BERTs", ""] + bert_means(rows, registry) + [""] + per_model_tables(rows, registry) + (extra or [])
    for run in dict.fromkeys(r["run"] for r in rows):
        ids = [i for i, s in by_id.items() if s["dev"]["run"] == run]
        lines += [f"## {run}: {registry['runs'].get(run, 'not in ' + reg_path.as_posix())}", "",
                  "| ID | Seeds | Dev F1 | Dev acc | Dev F1 per seed | Test F1 | Test acc | Test F1 per seed | "
                  "Best epoch | Min/seed | Result folder |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i in ids:
            d, t = by_id[i]["dev"], by_id[i]["test"]
            lines.append(f"| {i} | {d['seeds']} | **{pm(d, 'macro_f1')}** | {pm(d, 'accuracy')} | {d['seed_f1']} | "
                         f"**{pm(t, 'macro_f1')}** | {pm(t, 'accuracy')} | {t['seed_f1']} | {d['best_epochs']} | "
                         f"{d['minutes_per_seed']:.0f} | `{d['folder']}` |")
        lines += ["", "Per-region F1 (mean over seeds):", "",
                  "| ID | " + " | ".join(f"Dev {c}" for c in classes) + " | " + " | ".join(f"Test {c}" for c in classes) + " |",
                  "|---" * (2 * len(classes) + 1) + "|"]
        for i in ids:
            d, t = by_id[i]["dev"], by_id[i]["test"]
            lines.append(f"| {i} | " + " | ".join(f"{d[f'f1_{c}']:.1f}" for c in classes) + " | "
                         + " | ".join(f"{t[f'f1_{c}']:.1f}" for c in classes) + " |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Group result folders by model, average over seeds, write the CSV and markdown tables."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--registry", type=Path, default=REGISTRY)
    args = p.parse_args()

    global BASELINE
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    BASELINE = registry.get("baseline", BASELINE)
    stem = registry.get("out_name", "madar_summary")
    groups = load_logs(set(registry.get("not_results", [])), registry.get("folder_pattern", ""))
    if not groups:
        sys.exit(f"no finished result folders match {registry.get('folder_pattern')!r}")
    classes = groups[next(iter(groups))][0]["config"]["classes"]
    rows, unassigned = [], []
    for folder, logs in groups.items():
        if logs[0]["config"]["classes"] != classes:
            sys.exit(f"{folder}: classes {logs[0]['config']['classes']} differ from {classes}")
        member = registry["members"].get(folder)
        if member is None:
            unassigned.append(folder)
            member = {"run": "unassigned", "model": folder}
        rows += make_rows(member, folder, logs, registry["run_data"], classes)
    order = {run: k for k, run in enumerate(registry["runs"])}
    dev_f1 = {r["id"]: r["macro_f1"] for r in rows if r["split"] == "dev"}
    rows.sort(key=lambda r: (order.get(r["run"], len(order)), -dev_f1[r["id"]], r["id"], r["split"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rounded = [{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    with open(args.out_dir / f"{stem}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rounded[0]))
        writer.writeheader()
        writer.writerows(rounded)
    extra = comparisons(rows, registry, classes, target_errors(groups, registry, classes)) if registry.get("comparisons") else []
    write_markdown(registry, rows, classes, args.out_dir / f"{stem}.md", extra, args.registry)
    print(f"wrote {len(rows)} rows ({len(rows) // 2} models) to {stem}.csv and {stem}.md in {args.out_dir}"
          + (f"; unassigned: {unassigned}" if unassigned else ""))


if __name__ == "__main__":
    sys.exit(main())
