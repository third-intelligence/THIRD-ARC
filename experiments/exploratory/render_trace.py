#!/usr/bin/env python3
"""Render one continuation run (steps.jsonl or run.jsonl format) as a readable trace
(Appendix J): for every turn, the original observation number, the one-time
notification if any (the intervention message of resume.json, at the observation
the run resumes from), the full Reasoning Log, the selected action, the GT events
of the observation (from results/exploratory/continuation_gt/<run_id>/gt.jsonl when it exists:
observation n is judged against row n - 1),
and the level state after the action.

Usage:
  python render_trace.py <run_dir_or_run.tar.gz> --out trace.md [--images DIR] [--gt GT_JSONL]

With --images, the presented frames and the post-action frame of every turn
are also written as PNG files (steps.jsonl format only; requires Pillow).
"""
from __future__ import annotations

import argparse
import gzip
import json
import tarfile
from pathlib import Path

# the 16 colors of Table 3 (ARC_PALETTE in pipeline/env/gameserver/gamesofts/utils.py)
PALETTE = {
    0: "#FFFFFF", 1: "#CCCCCC", 2: "#999999", 3: "#666666",
    4: "#333333", 5: "#000000", 6: "#E53AA3", 7: "#FF7BCC",
    8: "#F93C31", 9: "#1E93FF", 10: "#88D8F1", 11: "#FFDC00",
    12: "#FF851B", 13: "#921231", 14: "#4FCC30", 15: "#A356D6",
}


def _member(path: Path, names: tuple[str, ...]) -> tuple[str, bytes] | None:
    if path.is_dir():
        for n in names:
            if (path / n).is_file():
                return n, (path / n).read_bytes()
        return None
    with tarfile.open(path, "r:*") as tar:
        ms = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for n in names:
            if n in ms:
                return n, tar.extractfile(ms[n]).read()
    return None


def read_steps(path: Path) -> list[dict]:
    """Return turns in the steps.jsonl layout; run.jsonl window steps are converted."""
    hit = _member(path, ("steps.jsonl",))
    if hit:
        return [json.loads(x) for x in hit[1].decode("utf-8").splitlines() if x.strip()]
    name, raw = _member(path, ("run.jsonl", "run.jsonl.gz"))
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    recs = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    meta = next((r for r in recs if r.get("record_type") == "run_meta"), {})
    ws = sorted((r["window_step"] for r in recs if r.get("record_type") == "window_step"
                 and r["window_step"].get("executed")), key=lambda w: w["slot_index"])
    turns = []
    for w in ws:
        resp = [x for x in (w.get("action_responses") or []) if x]
        turns.append({
            "run_id": meta.get("run_id"), "condition": meta.get("arm"), "step": w["display_step"],
            "report": w.get("observation_response_text"), "action": resp[-1] if resp else w.get("action"),
            "observation": {"levels_completed": w["levels_completed_before"], "frame": []},
            "after": {"levels_completed": w["levels_completed_after"], "state": w.get("state_after"), "frame": []},
        })
    return turns


def read_resume(path: Path) -> dict:
    """resume.json of the run: source run, resumed observation and intervention message (null in the None arm)."""
    hit = _member(path, ("resume.json",))
    if not hit:
        raise FileNotFoundError(f"no resume.json in {path}")
    return json.loads(hit[1].decode("utf-8"))


def save_frame(grid, path: Path, scale: int = 8) -> None:
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (64 * scale, 64 * scale), "white")
    d = ImageDraw.Draw(im)
    for y, row in enumerate(grid):
        for x, v in enumerate(row):
            d.rectangle((x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1), fill=PALETTE.get(v, "#FF00FF"))
    im.save(path)


def action_text(a) -> str:
    return json.dumps(a, ensure_ascii=False) if not isinstance(a, str) else a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--gt", type=Path, help="GT of the continuation (default: results/exploratory/continuation_gt/<run_id>/gt.jsonl)")
    a = ap.parse_args()
    steps = read_steps(a.run)
    resume = read_resume(a.run)
    start = steps[0]["observation"]["levels_completed"]
    first = next((i for i, s in enumerate(steps, 1) if s["after"]["levels_completed"] > start), None)
    run_id = steps[0].get("run_id", a.run.name)
    gt_path = a.gt or Path(__file__).resolve().parents[2] / "results/exploratory/continuation_gt" / run_id / "gt.jsonl"
    gt_rows = ({r["action_idx"]: r for r in map(json.loads, gt_path.read_text(encoding="utf-8").splitlines()) if r}
               if gt_path.is_file() else None)
    lines = [f"# {run_id}", "",
             f"- condition: {steps[0].get('condition', '')}",
             f"- resumed at original observation {steps[0]['step']}",
             f"- actions: {len(steps)}",
             f"- first attainment action T: {first if first else 'not attained within ' + str(len(steps))}", ""]
    for i, s in enumerate(steps, 1):
        lines += [f"## Turn {i} of {len(steps)} (original observation {s['step']})", ""]
        if a.images and s["observation"]["frame"]:
            a.images.mkdir(parents=True, exist_ok=True)
            names = []
            for k, g in enumerate(s["observation"]["frame"]):
                p = a.images / f"turn{i:02d}_presented_{k}.png"
                save_frame(g, p)
                names.append(p.name)
            p = a.images / f"turn{i:02d}_after.png"
            save_frame(s["after"]["frame"][-1], p)
            lines += [f"Presented frames: {', '.join(names)}; after action: {p.name}", ""]
        else:
            lines += [f"Presented frames: {len(s['observation']['frame'])}", ""]
        note = resume["intervention_message"] if s["step"] == resume["source_step"] else None
        lines += ["Notification: " + (note if note else "none"), "", "Reasoning Log:", "", "```text",
                  s.get("report") or "", "```", "", f"Selected action: `{action_text(s.get('action'))}`", ""]
        if gt_rows is not None:
            lines += ["GT events of this observation:", "", "```text"]
            lines += list((gt_rows.get(s["step"] - 1) or {}).get("action_log") or []) or ["(none)"]
            lines += ["```", ""]
        lines += [f"Levels completed after the action: {s['after']['levels_completed']} "
                  f"(at resumption: {start}); state: {s['after'].get('state', '')}", ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
