"""Alpha for the Method 1 layer search, from the calibration on one middle layer (D-031, 2026-11-08).

Reads the scored calibration folders <output_dir>_alpha<a>/summary.json of `layer_sweep` and keeps the
smallest alpha whose gain over the unsteered baseline has its lower 95% bound above 0 at the
calibration layer. Writes <output_dir>_calibration.json and prints the alpha (nothing if none passes).

Usage:
  python -m src.sentiment.steering.pick_alpha --config configs/sentiment/steering/svm1_eesa_fanar.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    layer, out = str(cfg["calibration"]["layer"]), Path(cfg["output_dir"])
    rows, chosen = {}, None
    for a in sorted(cfg["calibration"]["alphas"]):
        with open(out.with_name(out.name + f"_alpha{a:g}") / "summary.json", encoding="utf-8") as f:
            s = json.load(f)
        r = s["layers"][layer]
        rows[f"{a:g}"] = {"baseline_share": s["baseline_share"], **{k: r[k] for k in ("n", "share", "gain", "gain_low", "per_class")}}
        if chosen is None and r["gain_low"] > 0:
            chosen = a
    res = {"run_name": cfg["run_name"], "layer": int(layer), "rule": "smallest alpha with gain_low > 0",
           "alphas": rows, "chosen_alpha": chosen, "finished": time.strftime("%Y-%m-%d %H:%M")}
    with open(out.with_name(out.name + "_calibration.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    if chosen is not None:
        print(f"{chosen:g}")


if __name__ == "__main__":
    sys.exit(main())
