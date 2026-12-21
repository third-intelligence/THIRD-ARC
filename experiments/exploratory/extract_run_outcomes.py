#!/usr/bin/env python3
"""Per-run level attainment for the exploratory intervention comparisons.

Each continuation run resumes from a saved state and takes up to 15 actions.
For every run this script records

  T   first action (1-based, counted after resumption) whose transition record
      shows levels_completed above the value at resumption; T = N + 1 when no
      such transition occurs within N actions (N = 15),
  Z   I[T <= N].

First attainment is checked against every transition record, so runs that
later reset are still counted at their first attainment.

Two run formats are supported, either as an unpacked directory or as the
run.tar.gz archive in logs/exploratory/ (listed in results/exploratory/runs/run_index.csv):

  * steps.jsonl  - one JSON record per action with `observation` (state before
                   the action) and `after` (state after the action);
  * run.jsonl[.gz] - records with record_type == "window_step"; each carries
                   levels_completed_before / levels_completed_after.

Usage (the defaults read logs/ and results/ and write work/exploratory/runs/run_outcomes.csv):
  python experiments/exploratory/extract_run_outcomes.py [--index INDEX] [--root DIR] [--out CSV]

`--root` must contain one entry per run_id, either `<run_id>/` (directory) or
`<run_id>/run.tar.gz`, `<run_id>.tar.gz`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

N_ACTIONS = 15


def _read_member(path: Path, names: tuple[str, ...]) -> tuple[str, bytes] | None:
    """Return (name, bytes) of the first matching file in a directory or tar."""
    if path.is_dir():
        for name in names:
            p = path / name
            if p.is_file():
                return name, p.read_bytes()
        return None
    with tarfile.open(path, "r:*") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for name in names:
            if name in members:
                return name, tar.extractfile(members[name]).read()
    return None


def _first_action_name(action) -> str:
    if isinstance(action, dict):
        return str(action.get("name") or action.get("action") or "")
    if isinstance(action, str):
        try:
            return str(json.loads(action).get("action", ""))
        except (ValueError, AttributeError):
            return action
    return ""


def outcome_from_steps(raw: bytes) -> dict:
    steps = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    steps = steps[:N_ACTIONS]
    start = steps[0]["observation"]["levels_completed"]
    first = None
    for i, s in enumerate(steps, 1):
        if s["after"]["levels_completed"] > start:
            first = i
            break
    return {
        "recorded_actions": len(steps),
        "start_levels_completed": start,
        "resume_observation": steps[0].get("step"),
        "first_action": _first_action_name(steps[0].get("action")),
        "first_attainment_action": first,
    }


def outcome_from_run_jsonl(raw: bytes) -> dict:
    window = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("record_type") == "window_step":
            ws = rec["window_step"]
            if ws.get("executed"):
                window.append(ws)
    window.sort(key=lambda w: w["slot_index"])
    window = window[:N_ACTIONS]
    start = window[0]["levels_completed_before"]
    first = None
    for i, w in enumerate(window, 1):
        if w["levels_completed_after"] > start:
            first = i
            break
    responses = window[0].get("action_responses") or []
    first_action = _first_action_name(responses[-1] if responses else window[0].get("action"))
    return {
        "recorded_actions": len(window),
        "start_levels_completed": start,
        "resume_observation": window[0].get("display_step"),
        "first_action": first_action,
        "first_attainment_action": first,
    }


def run_outcome(path: Path) -> dict:
    hit = _read_member(path, ("steps.jsonl",))
    if hit:
        name, raw = hit
        out = outcome_from_steps(raw)
    else:
        hit = _read_member(path, ("run.jsonl", "run.jsonl.gz"))
        if not hit:
            raise FileNotFoundError(f"no steps.jsonl or run.jsonl in {path}")
        name, raw = hit
        if name.endswith(".gz"):
            raw = gzip.decompress(raw)
        out = outcome_from_run_jsonl(raw)
    t = out["first_attainment_action"]
    out["attained"] = int(t is not None and t <= N_ACTIONS)
    out["T"] = t if t is not None else N_ACTIONS + 1
    out["source_file"] = name
    out["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return out


def locate(root: Path, run_id: str) -> Path:
    d = root / run_id
    if (d / "run.tar.gz").is_file():
        return d / "run.tar.gz"
    if d.is_dir():
        return d
    if (root / f"{run_id}.tar.gz").is_file():
        return root / f"{run_id}.tar.gz"
    raise FileNotFoundError(run_id)


FIELDS = ["condition_id", "arm", "replicate", "run_id", "recorded_actions",
          "start_levels_completed", "resume_observation", "first_action",
          "first_attainment_action", "T", "attained", "source_file", "source_sha256"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    repo = Path(__file__).resolve().parents[2]
    ap.add_argument("--index", type=Path, default=repo / "results/exploratory/runs/run_index.csv")
    ap.add_argument("--root", type=Path, default=repo / "logs/exploratory")
    ap.add_argument("--out", type=Path, default=repo / "work/exploratory/runs/run_outcomes.csv")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = {}
    for r in csv.DictReader(a.index.open()):
        if r["location"] != "exploratory":
            continue
        rid = r["run_id"]
        if rid not in seen:
            seen[rid] = run_outcome(locate(a.root, rid))
        rows.append({**{k: r[k] for k in ("condition_id", "arm", "replicate", "run_id")}, **seen[rid]})
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row[k]) for k in FIELDS})
    print(f"{len(rows)} rows ({len(seen)} distinct runs) -> {a.out}")


if __name__ == "__main__":
    main()
