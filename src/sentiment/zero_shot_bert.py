"""SR00 for the BERT classifiers: zero-shot sentiment classification, no training.

A BERT has no chat prompt and its classification head is random until trained, so the
LLM method of src/sentiment/zero_shot.py cannot be used as it is. The masked-word head
the BERT was pre-trained with answers instead (cloze prompt):
  1. The comment (cut to `max_length` tokens, as in the trained runs) is put into a cloze
     sentence (template file in prompts/sentiment/) that ends in a gap.
  2. Each class has one answer word, the same words as in the LLM runs. A word of n word
     pieces gets a gap of n [MASK] tokens; its score is the summed log-probability of its
     pieces at those positions (one forward pass per class).
  3. Prediction = the class with the highest score. Deterministic, never unparsed.
The three scores are written as `logits`, so the per-text probabilities in the prediction
files are a softmax over the three answers. Metrics, prediction files and log keys are the
same as in the trained runs (src/sentiment/common.py).

Not the same prompt as the LLM runs (a cloze sentence, not a question in a chat turn), and
answer words of different lengths are scored with different numbers of gaps, so a longer
word is at a disadvantage. Both are limits of the comparison with the LLM rows.

Outputs in results/sentiment/runs/<run_name>/:
  train_log.json                 config, prompt, git commit, data hashes, dev/test scores (no training)
  {dev,test}_predictions.jsonl   per-text gold, prediction and class probabilities

Usage:
  python -m src.sentiment.zero_shot_bert --config configs/sentiment/sr00en_eesa_marbert.json
  python -m src.sentiment.zero_shot_bert --config ... --limit 30      # tiny-subset smoke test
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from src.data.build_dataset import git_commit, sha256
from src.sentiment.common import evaluate_splits, print_scores, run_classes

RUNS_DIR = Path("results/sentiment/runs")


class ClozeScorer:
    """Scores the class answer words in the gap of a cloze sentence with a BERT's masked-word head."""

    def __init__(self, cfg: dict, template: dict) -> None:
        """Load the tokenizer and the masked-word model; tokenise the answer words once."""
        self.cfg, self.template = cfg, template
        self.classes = run_classes(cfg)
        self.device = cfg["device"]
        self.tok = AutoTokenizer.from_pretrained(cfg["model"], cache_dir=cfg["cache_dir"])
        self.model, info = AutoModelForMaskedLM.from_pretrained(
            cfg["model"], cache_dir=cfg["cache_dir"], output_loading_info=True)
        # A checkpoint without the pre-trained masked-word head would score with random weights.
        if info["missing_keys"]:
            sys.exit(f"{cfg['model']}: masked-word head not in the checkpoint ({info['missing_keys'][:3]})")
        self.model.to(self.device).eval()
        self.answers = [self.tok(template["answers"][c], add_special_tokens=False)["input_ids"]
                        for c in self.classes]
        if any(self.tok.unk_token_id in a for a in self.answers):
            sys.exit(f"{cfg['model']}: an answer word contains an unknown token")
        self.n_truncated = 0

    def cut(self, text: str) -> str:
        """The comment cut to `max_length` word pieces, as the trained runs see it."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= self.cfg["max_length"]:
            return text
        self.n_truncated += 1
        return self.tok.decode(ids[:self.cfg["max_length"]], skip_special_tokens=True)

    def cloze_ids(self, text: str, n_masks: int) -> list[int]:
        """Token ids of the cloze sentence around `text` with a gap of `n_masks` [MASK] tokens."""
        gap = " ".join([self.tok.mask_token] * n_masks)
        return self.tok(self.template["pattern"].format(text=text, mask=gap))["input_ids"]

    @torch.no_grad()
    def score_batch(self, texts: list[str]) -> np.ndarray:
        """Summed log-probability of each class's answer word in the gap, one row per text."""
        mask_id, pad = self.tok.mask_token_id, self.tok.pad_token_id
        seqs = [self.cloze_ids(t, len(a)) for t in map(self.cut, texts) for a in self.answers]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=self.device)
        att = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=self.device)
        logp = self.model(input_ids=ids, attention_mask=att).logits.float().log_softmax(-1)
        out = np.zeros((len(texts), len(self.answers)))
        for row, seq in enumerate(seqs):
            a = self.answers[row % len(self.answers)]
            # The gap is the last len(a) [MASK] tokens (a comment could contain the mask string itself).
            gap = [i for i, t in enumerate(seq) if t == mask_id][-len(a):]
            if len(gap) != len(a):
                sys.exit("cloze sentence without the expected gap; check the template")
            out[row // len(self.answers), row % len(self.answers)] = sum(
                logp[row, pos, piece].item() for pos, piece in zip(gap, a))
        return out

    def predict(self, texts: list[str]) -> np.ndarray:
        """Class scores for a list of texts, with a progress line every 400 texts."""
        rows, t0, bs = [], time.time(), self.cfg["batch_size"]
        for start in range(0, len(texts), bs):
            rows.append(self.score_batch(texts[start:start + bs]))
            done = min(start + bs, len(texts))
            if done % 400 < bs or done == len(texts):
                print(f"  {done}/{len(texts)} texts, {done / (time.time() - t0):.1f} texts/s", flush=True)
        return np.concatenate(rows)


def main() -> None:
    """Score dev and test zero-shot from a config; write the log and prediction files."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="tiny-subset mode: first N texts per split")
    args = p.parse_args()

    # Config and tiny-subset mode, as in the trainers.
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if args.limit is not None:
        cfg.update(limit=args.limit, run_name=cfg["run_name"] + f"_limit{args.limit}")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        sys.exit("Config asks for cuda but CUDA is not available; set \"device\": \"cpu\" to run on CPU.")
    run_dir = RUNS_DIR / cfg["run_name"]
    if (run_dir / "train_log.json").exists():
        sys.exit(f"{run_dir} already has a finished run; rerun under a new name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg["template"], encoding="utf-8") as f:
        template = json.load(f)

    # Load once, score dev and test (no choice is made on either; nothing is tuned).
    started = time.time()
    torch.manual_seed(cfg["seed"])
    scorer = ClozeScorer(cfg, template)
    print(f"loaded {cfg['model']} on {cfg['device']}; answer word pieces "
          f"{dict(zip(scorer.classes, map(len, scorer.answers)))}", flush=True)
    log = {"config": cfg, "device": cfg["device"],
           "method": "zero-shot, cloze prompt, answer-word log-probability from the masked-word head (no training)",
           "template": template, "answer_token_ids": dict(zip(scorer.classes, scorer.answers)),
           "best_epoch": None}
    log.update(evaluate_splits(scorer.predict, cfg, run_dir))

    # Provenance alongside the results.
    log.update(n_truncated=scorer.n_truncated, git_commit=git_commit(), python=platform.python_version(),
               torch=torch.__version__,
               data_sha256={s: sha256(Path(cfg[f"{s}_data"])) for s in ("dev", "test")},
               config_file=str(args.config), total_seconds=round(time.time() - started))
    with open(run_dir / "train_log.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print_scores(log)
    print(f"{log['total_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
