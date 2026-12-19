"""Generate a synthetic sentiment set (ArSarcasm-v2 track) from a config, resumably.

Pipeline stage 2 (open) for the sentiment track. The plan has one cell per (variety,
sentiment), with variety one of the ArSarcasm-v2 region labels (msa/egypt/gulf/levant;
magreb is left out, 37 train tweets) and `per_cell` requests in every cell. The plan is
fixed before anything is generated, so sets from different generators match cell for cell.
Requests are interleaved over cells, so a tiny run (--limit) or a partial run stays balanced.

Reuses the dialect track's generator loader (src/generation/llm.py) and output parser
(src/generation/prompts.py). One addition, sentiment track only: `strip_translation`
removes an English translation appended on the same line as the tweet (Fanar did this in
16/20 G01 outputs; the shared parser only drops translations on their own line; config
`strip_translation: false` turns it off, for the code-switched EESA sets, D-032), and
Markdown bold markers (**) are removed before parsing (the shared parser drops lines
starting with ** as preambles; Jais-2 bolds whole tweets). Then the same link/mention
cleaning as the real S1 data (URL, USER) is applied; the uncleaned text is kept as text_raw.

Few-shot (optional, SG02): with a `few_shot` block {k, source} in the config, every request
gets k real tweets of its own (variety, sentiment) cell from S1 train, drawn afresh per request
and reproducibly from (seed, request_id). Only S1 train is allowed as the source (never dev or
test); the example ids are stored in the record (few_shot_ids).

Typed cells (optional, SG06-EESA, D-034): with a `cells` list [{type, sentiment, target}] in the config,
the plan has one cell per entry (type None = sentiment only) and ceil(target x request_margin) requests
in it, instead of per_cell requests in every variety x sentiment cell. The variety is varieties[0].
With few_shot.match "type_sentiment" the examples come from the source records whose error_type and
sentiment equal the request's; few_shot.splits names the splits allowed as source (default train;
SG06-EESA uses dev, D-034); few_shot.use_all_if_fewer gives a cell with fewer than k candidates all of them.

Dialect track (D-043): with "sentiments": ["any"] the plan has one cell per variety and the variety
is the class (MADAR regions); the few-shot examples are then real train texts of the request's variety.

Steering (optional, SD-009): with a `steering` block {vectors, mode, layer, alpha, strength,
token_budget, by_sentiment} in the config, every row of a batch gets the vector of its sentiment
added during generation (src/sentiment/steering/hook.py). With a `neuron_steering` block, the chosen
neurons of its sentiment are changed (src/sentiment/steering/neuron_hook.py). Both can be combined.
The settings are stored in every record. Neuron steering is never used with a template that leaves
the sentiment out of the prompt (D-031).

Output: one JSONL record per request, appended as batches finish; on restart, requests that
already have a record are skipped. Sidecar <output>.meta.json: config, template hash,
generator revision, git commit, timing.

Record schema: text_id, request_id, text, source="synthetic", origin, condition, generator,
  generator_revision, quantization, template_id, template_version, template_sha256,
  controls{variety, sentiment}, dialect, target_dialect (= variety, for the shared filter),
  sentiment, sarcasm (None: not controlled), few_shot_ids, sampling, seed, prompt, raw_output, parse_ok,
  translation_stripped, text_raw, cleaning, created, git_commit, config_file

Usage:
  python -m src.sentiment.generate --config configs/sentiment/generation/sg01_jais2.json --dry-run
  python -m src.sentiment.generate --config configs/sentiment/generation/sg01_jais2.json --limit 24
  python -m src.sentiment.generate --config configs/sentiment/generation/sg01_jais2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from src.data.build_dataset import CLEANING_STEPS, clean_text, git_commit
from src.generation.generate import existing_request_ids
from src.generation.prompts import ARABIC_LETTER_RE, Template, parse_output

# Same-line translation: a run of >= 3 Latin words (optionally in brackets or after a dash,
# "Translation:" etc.) at the end of a line that also contains Arabic.
TRANSLATION_TAIL_RE = re.compile(
    r"[\s\-–—|:]*[\(\[]?\s*(?:translation|english|meaning)?\s*[:：]?\s*"
    r"[A-Za-z][A-Za-z'’\-]*(?:[\s,.;:!?\"]+[A-Za-z'’\-]+){2,}[\s.!?\"]*[\)\]]?\s*$", re.I)


# Dialect track (MADAR, D-043): the class is the variety itself, so the config has "sentiments": ["any"]
# (one cell per variety) and the template has no sentiment options. Records then carry the class in
# `dialect` and "any" in `sentiment`.
NO_CLASS = "any"

# Cleaning steps applied to every synthetic text (S1 used the same two).
CLEAN_STEPS = list(CLEANING_STEPS)


@dataclass
class Request:
    """One generation request: a (variety, sentiment) cell and its index within the cell."""
    request_id: str
    variety: str
    sentiment: str
    index: int
    type: str | None = None
    few_shot_ids: list[str] = field(default_factory=list)
    few_shot_texts: list[str] = field(default_factory=list)


def build_plan(cfg: dict) -> list[Request]:
    """Every request of a run, interleaved over cells: index 0 of every cell, then index 1, ..."""
    if cfg.get("cells"):
        return build_typed_plan(cfg)
    cells = [(v, s) for v in cfg["varieties"] for s in cfg["sentiments"]]
    return [Request(f"{cfg['set_name']}:{v}:{s}:{j}", v, s, j)
            for j in range(cfg["per_cell"]) for v, s in cells]


def cell_requests(cfg: dict) -> dict[tuple[str | None, str], int]:
    """Requests per typed cell: ceil(target x request_margin)."""
    m = cfg.get("request_margin", 1.0)
    return {(c.get("type"), c["sentiment"]): math.ceil(c["target"] * m) for c in cfg["cells"]}


def build_typed_plan(cfg: dict) -> list[Request]:
    """Typed plan (D-034), interleaved: index 0 of every cell, then index 1, ...; small cells end early."""
    v, n = cfg["varieties"][0], cell_requests(cfg)
    slug = lambda t: (t or "any").lower().replace(" ", "_").replace('"', "").replace("?", "")
    return [Request(f"{cfg['set_name']}:{slug(t)}:{s}:{j}", v, s, j, type=t)
            for j in range(max(n.values())) for (t, s), k in n.items() if j < k]


def assign_few_shot(plan: list[Request], cfg: dict) -> None:
    """Give every request k real S1-train tweets of its own cell, reproducibly from (seed, request_id)."""
    fs = cfg.get("few_shot") or {}
    if not fs.get("k"):
        return
    # Per cell, every real record of the allowed splits is a candidate: (variety, sentiment) by
    # default, (error_type, sentiment) with match "type_sentiment" (D-034).
    by_type = fs.get("match") == "type_sentiment"
    splits = set(fs.get("splits", ["train"]))
    pool: dict[tuple[str, str], list[dict]] = {}
    with open(Path(fs["source"]), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("source") != "real" or r.get("split") not in splits:
                raise ValueError(f"few-shot source must be real data from {sorted(splits)}")
            # Dialect track: the records have no sentiment; their one cell per variety is NO_CLASS.
            pool.setdefault((r["error_type"] if by_type else r["dialect"], r.get("sentiment") or NO_CLASS), []).append(r)
    for req in plan:
        candidates = pool.get((req.type if by_type else req.variety, req.sentiment), [])
        k = fs["k"]
        if len(candidates) < k:
            if not (fs.get("use_all_if_fewer") and candidates):
                raise ValueError(f"only {len(candidates)} few-shot candidates for {req.type or req.variety}/{req.sentiment}")
            k = len(candidates)
        chosen = random.Random(f"{cfg['seed']}:{req.request_id}").sample(candidates, k)
        req.few_shot_ids = [c["text_id"] for c in chosen]
        req.few_shot_texts = [c["text"] for c in chosen]


def render_messages(template: Template, req: Request) -> list[dict]:
    """Fill the template with the request's variety, sentiment and examples; return chat messages."""
    var = template.options["variety"][req.variety]
    sen = template.options.get("sentiment", {}).get(req.sentiment) or {"name": "", "definition": ""}
    values = {"variety_name": var["name"], "variety_instruction": var["instruction"],
              "sentiment_name": sen["name"], "sentiment_definition": sen["definition"], "few_shot_block": ""}
    if req.few_shot_texts:
        items = "\n".join(template.few_shot_item.format(text=t) for t in req.few_shot_texts)
        values["few_shot_block"] = template.few_shot_header.format(**values) + "\n" + items + "\n\n"
    messages = [{"role": "system", "content": template.system.format(**values)}] if template.system else []
    return messages + [{"role": "user", "content": template.user.format(**values)}]


def strip_translation(text: str) -> tuple[str, bool]:
    """Remove a same-line English translation after the Arabic tweet; return (text, stripped?)."""
    m = TRANSLATION_TAIL_RE.search(text)
    # Only strip when Arabic remains before the Latin tail (an all-Latin text is left alone).
    if m and ARABIC_LETTER_RE.search(text[:m.start()]):
        return text[:m.start()].rstrip(" -–—|:([").strip(), True
    return text, False


def make_record(req: Request, text: str | None, text_raw: str | None, stripped: bool, out: dict, cfg: dict,
                template: Template, gen_revision: str | None, provenance: dict) -> dict:
    """Assemble the output record of one request (text None = nothing parseable)."""
    return {
        "text_id": "s" + hashlib.sha1(req.request_id.encode("utf-8")).hexdigest()[:16],
        "request_id": req.request_id,
        "text": text,
        "source": "synthetic",
        "origin": cfg["generator"],
        "condition": cfg["condition"],
        "generator": cfg["generator"],
        "generator_revision": gen_revision,
        "quantization": cfg["quantization"],
        "template_id": template.id,
        "template_version": template.version,
        "template_sha256": template.sha256,
        "controls": {"variety": req.variety, "sentiment": req.sentiment, **({"type": req.type} if req.type else {})},
        "dialect": req.variety,
        "target_dialect": req.variety,
        "sentiment": req.sentiment,
        "sarcasm": None,
        "few_shot_ids": req.few_shot_ids,
        "sampling": cfg["sampling"],
        "seed": out.get("seed"),
        "prompt": out.get("prompt"),
        "raw_output": out.get("raw_output"),
        "parse_ok": text is not None,
        "translation_stripped": stripped,
        "text_raw": text_raw,
        "cleaning": CLEAN_STEPS,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **provenance,
    }


def run(cfg: dict, config_file: str, limit: int | None, dry_run: bool) -> dict:
    """Build the plan, generate what is missing, append records; return a summary."""
    template = Template.load(Path(cfg["template"]))
    if template.condition != cfg["condition"]:
        raise ValueError(f"template {template.id} is for {template.condition}, config says {cfg['condition']}")
    # D-031: neurons could not induce a property absent from the prompt, so they need the label in it.
    if cfg.get("neuron_steering") and "{sentiment_name}" not in template.user:
        raise ValueError("neuron steering needs the sentiment in the prompt (D-031)")
    plan = build_plan(cfg)
    assign_few_shot(plan, cfg)
    # Tiny mode: the first `limit` requests (interleaving keeps every cell represented).
    if limit is not None:
        plan = plan[:limit]

    # Dry run: show rendered prompts and plan size, load no model.
    if dry_run:
        for req in plan[:3]:
            print(f"--- {req.request_id}")
            for m in render_messages(template, req):
                print(f"[{m['role']}] {m['content']}")
        n_cells = len(cfg["cells"]) if cfg.get("cells") else len(cfg["varieties"]) * len(cfg["sentiments"])
        print(f"plan: {len(plan)} requests over {n_cells} cells")
        return {"dry_run": True, "requests": len(plan)}

    # Resume: skip requests that already have a record.
    out_path = Path(cfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = existing_request_ids(out_path)
    todo = [r for r in plan if r.request_id not in done]
    print(f"plan {len(plan)} requests, {len(done)} already done, {len(todo)} to generate", flush=True)
    if not todo:
        return {"requests": len(plan), "generated_now": 0}

    # Load the generator only now (slow, needs the GPU).
    from src.generation.llm import Generator, Sampling, vram_mib
    gen = Generator(cfg["generator"], cache_dir=Path(cfg["cache_dir"]), quantization=cfg["quantization"])
    sampling = Sampling(**cfg["sampling"])
    provenance = {"git_commit": git_commit(), "config_file": config_file}
    print(f"loaded {cfg['generator']} in {gen.load_seconds}s, VRAM {vram_mib()}", flush=True)

    # Optional steering (vector, neuron or both); without the blocks nothing is hooked and the
    # records keep their schema.
    steer, steerer = cfg.get("steering"), None
    if steer:
        from src.sentiment.steering.hook import Steerer
        steerer = Steerer(gen.model, steer)
        provenance["steering"] = {**steer, "vectors_sha256": steerer.sha256,
                                  "scales": {n: round(s, 4) for n, s in steerer.scales.items()}}
        print(f"steering: layer {steer['layer']}, alpha {steer['alpha']}, added norms "
              f"{ {n: round(s, 2) for n, s in steerer.scales.items()} }", flush=True)
    nsteer, nsteerer = cfg.get("neuron_steering"), None
    if nsteer:
        from src.sentiment.steering.neuron_hook import NeuronSteerer
        nsteerer = NeuronSteerer(gen.model, nsteer)
        provenance["neuron_steering"] = {**nsteer, "neurons_sha256": nsteerer.sha256, "counts": nsteerer.counts}
        print(f"neuron steering: {nsteer['method']}, {nsteer['intervention']}, neurons {nsteerer.counts}", flush=True)

    # Generate batch by batch and append immediately, so a crash loses at most one batch.
    started, n_done, n_failed, n_stripped, n_tokens = time.time(), 0, 0, 0, 0
    bs = cfg["batch_size"]
    with open(out_path, "a", encoding="utf-8", newline="\n") as f, steerer or nullcontext(), nsteerer or nullcontext():
        for b, start in enumerate(range(0, len(todo), bs), 1):
            batch = todo[start:start + bs]
            # Batch seed derived from the first request id, so a rerun gives the same text.
            seed = cfg["seed"] + int(hashlib.sha1(batch[0].request_id.encode()).hexdigest()[:6], 16)
            if steerer:
                steerer.set_rows([steer["by_sentiment"][r.sentiment] for r in batch])
            if nsteerer:
                nsteerer.set_rows([nsteer["by_sentiment"][r.sentiment] for r in batch])
            outs = gen.generate([render_messages(template, r) for r in batch], sampling, seed=seed)
            for req, out in zip(batch, outs):
                out["seed"] = seed
                parsed = parse_output(out["raw_output"].replace("**", ""), 1, "arabic")
                # EESA sets (D-032) keep their English words, so the translation cut can be switched off.
                if parsed and cfg.get("strip_translation", True):
                    text_raw, stripped = strip_translation(parsed[0])
                else:
                    text_raw, stripped = (parsed[0] if parsed else None), False
                text_raw = text_raw or None
                # Same link/mention cleaning as the real S1 tweets.
                text = clean_text(text_raw, CLEAN_STEPS)[0] if text_raw else None
                f.write(json.dumps(make_record(req, text, text_raw, stripped, out, cfg, template, gen.revision, provenance),
                                   ensure_ascii=False) + "\n")
                n_done, n_failed, n_stripped = n_done + 1, n_failed + (text is None), n_stripped + stripped
                n_tokens += out["new_tokens"]
            f.flush()
            if b % 20 == 0 or start + bs >= len(todo):
                el = time.time() - started
                print(f"  batch {b}: {n_done}/{len(todo)} records, {n_failed} unparsed, {n_stripped} translations "
                      f"stripped, {n_done / el:.2f} texts/s, {n_tokens / el:.1f} tok/s, {el / 60:.1f} min", flush=True)

    el = time.time() - started
    return {"requests": len(plan), "generated_now": n_done, "unparsed_now": n_failed,
            "translations_stripped_now": n_stripped, "seconds": round(el),
            "texts_per_second": round(n_done / max(1e-9, el), 3),
            "tokens_per_second": round(n_tokens / max(1e-9, el), 2), "vram": vram_mib(),
            "generator_revision": gen.revision, "system_role_supported": gen.system_role_supported}


def main() -> None:
    """CLI entry point."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="tiny mode: first N requests, output gets _limitN")
    p.add_argument("--per-cell", type=int, default=None,
                   help="top-up: raise requests per cell (same set; existing records are kept)")
    p.add_argument("--margin", type=float, default=None,
                   help="top-up for typed cells: raise request_margin (existing records are kept)")
    p.add_argument("--dry-run", action="store_true", help="print rendered prompts and plan size; no model")
    args = p.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if args.per_cell is not None:
        cfg["per_cell"] = args.per_cell
    if args.margin is not None:
        cfg["request_margin"] = args.margin
    # Tiny runs write to their own file so they never mix with the real set.
    if args.limit is not None:
        cfg["set_name"] += f"_limit{args.limit}"
        cfg["output"] = str(Path(cfg["output"]).with_name(f"{cfg['set_name']}.jsonl"))

    summary = run(cfg, str(args.config), args.limit, args.dry_run)
    summary.update(config=cfg, template_sha256=Template.load(Path(cfg["template"])).sha256,
                   git_commit=git_commit(), python=platform.python_version(),
                   finished=time.strftime("%Y-%m-%d %H:%M"))
    if not args.dry_run:
        with open(Path(cfg["output"]).with_suffix(".meta.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
