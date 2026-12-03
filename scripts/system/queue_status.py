"""Status report for a chain of run queues: health check plus one line per queued run.

Reads a plan file (JSON) that lists the queues of a chain in the order they run:
  {"runs_dir": "results/sentiment/runs", "logs_dir": "results/sentiment/logs",
   "rest": {"file": "<file with epoch seconds of the last GPU rest>", "every_hours": 20, "rest_hours": 1},
   "queues": [{"name": "...", "log": "<queue log>", "epochs": 2,
               "runs": [{"run": "<run folder name>", "est_min": 80}, ...]}]}
`est_min` is the expected length of a run (from an earlier seed); it is only used for runs
that have not started. Everything else is read from the logs:
  done     run folder has train_log.json; start / end from the queue log
  running  last "epoch E step S/T ... s/step" line of the run's console log
  A run that is not a training run can name a "done_file" (its existence = done; the queue log line
  "<run>: done" gives the end time) and "progress": {"file": <jsonl>, "total": N} (lines written so far).
  queued   starts when the run before it ends; a GPU rest is inserted where the queue script
           would take one (elapsed time since the last rest >= every_hours at a run start)
Nothing is changed by this script.

Usage:
  python scripts/system/queue_status.py --plan scripts/queues/sentiment/queue_sr01_seeds.plan.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

STEP = re.compile(r"epoch (\d+) step (\d+)/(\d+) loss ([\d.]+) ([\d.]+) s/step")
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (.*)$")
EVAL_SHARE = 0.12   # share of a run spent scoring dev and test after training (no step lines)


def read_lines(path: Path) -> list[str]:
    """Lines of a UTF-8 log file, or an empty list when it does not exist."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().replace("\r", "\n").splitlines()


def log_events(log: Path) -> list[tuple[datetime, str]]:
    """(time, message) for every stamped line of a queue log."""
    out = []
    for line in read_lines(log):
        m = STAMP.match(line)
        if m:
            out.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2)))
    return out


def bar(share: float, width: int = 20) -> str:
    """Text progress bar for a share between 0 and 1."""
    filled = round(max(0.0, min(1.0, share)) * width)
    return "[" + "#" * filled + "." * (width - filled) + f"] {share * 100:3.0f}%"


def hm(t: datetime | None, now: datetime) -> str:
    """Clock time, with the date when it is not today."""
    if t is None:
        return "-"
    return t.strftime("%H:%M") if t.date() == now.date() else t.strftime("%d %b %H:%M")


def dur(minutes: float | None) -> str:
    """Minutes as 'Hh MMm'."""
    if minutes is None:
        return "-"
    minutes = max(0, round(minutes))
    return f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def main() -> None:
    """Print the health check and the run table for one plan file."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=Path, required=True)
    args = p.parse_args()
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)
    now = datetime.now()
    runs_dir, logs_dir = Path(plan["runs_dir"]), Path(plan["logs_dir"])
    problems: list[str] = []
    rows: list[list[str]] = []

    # GPU rest: the queue script rests when a run starts and `every_hours` have passed since the last rest.
    rest = plan.get("rest")
    last_rest = None
    if rest and Path(rest["file"]).exists():
        last_rest = datetime.fromtimestamp(int(Path(rest["file"]).read_text(encoding="utf-8").strip()))
    rest_notes: list[str] = []
    chain_start = last_rest

    cursor = now          # when the next not-yet-started run can start
    running_seen = False
    for q in plan["queues"]:
        events = log_events(Path(q["log"]))
        last_start = max((t for t, m in events if "queue start" in m), default=None)
        for t, m in events:
            if last_start and t >= last_start and re.search(r"FAILED|STOP|failed \(attempt", m):
                problems.append(f"{q['name']}: {t:%H:%M} {m[:110]}")
        for r in q["runs"]:
            run = r["run"]
            started = min((t for t, m in events if m.startswith(run + ":") and
                           ("start" in m or "resuming" in m)), default=None)
            ended = max((t for t, m in events if m.startswith(run + ":") and ("DEV" in m or m.endswith(": done"))), default=None)
            restarted = max((t for t, m in events if m.startswith(run + ":") and
                             ("start" in m or "resuming" in m)), default=None)   # last (re)start
            # A step that is not a training run names its own `done_file` and, optionally, a `progress`
            # file whose line count runs up to `total` (generation steps).
            prog = r.get("progress")
            if (runs_dir / run / "train_log.json").exists() or (r.get("done_file") and Path(r["done_file"]).exists()):
                took = (ended - started).total_seconds() / 60 if started and ended else None
                rows.append([run, "done", bar(1.0), hm(started, now), hm(ended, now), dur(took), "-"])
                continue
            steps = [STEP.search(x) for x in read_lines(logs_dir / f"{run}.console.log")]
            steps = [s for s in steps if s]
            if started and not running_seen and (steps or (runs_dir / run).exists() or prog or
                                                 (now - restarted) < timedelta(minutes=15)):
                running_seen = True
                console = logs_dir / f"{run}.console.log"
                age = (now.timestamp() - console.stat().st_mtime) / 60 if console.exists() else None
                epochs = q.get("epochs", 2)
                if steps:
                    e, s, total, sec = (int(steps[-1].group(1)), int(steps[-1].group(2)),
                                        int(steps[-1].group(3)), float(steps[-1].group(5)))
                    train_share = ((e - 1) * total + s) / (epochs * total)
                    train_left = (epochs * total - (e - 1) * total - s) * sec / 60
                    eval_min = EVAL_SHARE * epochs * total * sec / 60
                    share = train_share * (1 - EVAL_SHARE)
                    left = train_left + eval_min
                    note = f"epoch {e}/{epochs} step {s}/{total}, {sec:.2f} s/step"
                    if e == epochs and s >= total - 4:
                        note = "training done, scoring dev and test"
                    elif age is not None and age > 20:
                        problems.append(f"{run}: console log is {age:.0f} min old")
                elif prog:
                    n_lines = len(read_lines(Path(prog["file"])))
                    share = min(1.0, n_lines / prog["total"])
                    spent = (now - restarted).total_seconds() / 60
                    # Rate-based once a tenth is written; before that the plan's estimate.
                    left = spent * (1 - share) / share if share >= 0.1 else float(r["est_min"]) * (1 - share)
                    note = f"{n_lines}/{prog['total']} texts"
                    page = Path(prog["file"])
                    p_age = (now.timestamp() - page.stat().st_mtime) / 60 if page.exists() else spent
                    if p_age > 20:
                        problems.append(f"{run}: no new text for {p_age:.0f} min")
                else:
                    share, left, note = 0.0, float(r["est_min"]), "loading the model"
                finish = now + timedelta(minutes=left)
                rows.append([run, "RUNNING", bar(share), hm(started, now), hm(finish, now), dur(left) + " left", note])
                cursor = finish
                continue
            # Not started: begins when the previous run ends, after a rest if one is due.
            start = cursor
            if rest and last_rest and (start - last_rest).total_seconds() >= rest["every_hours"] * 3600:
                rest_end = start + timedelta(hours=rest["rest_hours"])
                rest_notes.append(f"{rest['rest_hours']} h GPU rest {hm(start, now)} to {hm(rest_end, now)}, before {run}")
                rows.append([f"({rest['rest_hours']} h GPU rest)", "queued", "", hm(start, now), hm(rest_end, now),
                             dur(rest["rest_hours"] * 60), ""])
                start, last_rest = rest_end, rest_end
            finish = start + timedelta(minutes=r["est_min"])
            rows.append([run, "queued", bar(0.0), hm(start, now), hm(finish, now), dur(r["est_min"]) + " est.", ""])
            cursor = finish

    # Health: GPU, disk, drive mappings, a queue that should be running but has no run in progress.
    gpu = "n/a"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        mem, util, temp = (int(x) for x in out.strip().splitlines()[0].split(","))
        gpu = f"{mem} MiB, {util}% use, {temp} C"
        if temp > 85:
            problems.append(f"GPU temperature {temp} C")
        loading = any(r[1] == "RUNNING" and (r[6] == "loading the model" or r[6].endswith("texts")) for r in rows)
        if running_seen and util < 5 and not loading:
            problems.append(f"GPU use {util}% while a run should be training")
    except Exception as err:  # nvidia-smi missing or unreadable
        problems.append(f"nvidia-smi failed: {err}")
    free_gb = shutil.disk_usage(Path.cwd().anchor).free / 2**30
    if free_gb < 5:
        problems.append(f"only {free_gb:.1f} GB free on {Path.cwd().anchor}")
    for drive in plan.get("drives", []):
        if not Path(drive).exists():
            problems.append(f"drive {drive} is missing (subst mapping lost?)")
    left_runs = [r for r in rows if r[1] != "done" and not r[0].startswith("(")]
    if left_runs and not running_seen:
        problems.append("no run in progress although runs are left: queue dead or waiting")

    done = sum(1 for r in rows if r[1] == "done")
    total_runs = sum(1 for r in rows if not r[0].startswith("("))
    print(f"Queue status {now:%Y-%m-%d %H:%M}   {done}/{total_runs} runs done   "
          f"chain ends about {hm(cursor, now) if left_runs else 'finished'}")
    print(f"Health: {'OK' if not problems else 'PROBLEM'}   GPU {gpu}   disk {free_gb:.0f} GB free")
    for prob in problems:
        print(f"  ! {prob}")
    if rest:
        when = f"clock running since {hm(chain_start, now)}" if chain_start else "rest file not found"
        print(f"GPU rest ({rest['rest_hours']} h after {rest['every_hours']} h): "
              + ("; ".join(rest_notes) if rest_notes else "none due in the remaining queue") + f"   ({when})")
    print()
    head = ["run", "state", "progress", "start", "finish", "time", "now"]
    widths = [max(len(str(x[i])) for x in rows + [head]) for i in range(len(head))]
    for line in [head] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(line, widths)).rstrip())


if __name__ == "__main__":
    main()
