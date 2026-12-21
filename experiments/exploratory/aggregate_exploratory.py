#!/usr/bin/env python3
"""Aggregate the exploratory intervention comparisons (Appendix I.3-I.9, J).

Inputs (data/ is results/, work/ the output of the earlier steps):
  conditions.csv, conditions/             20 comparisons in paper order (this directory)
  data/exploratory/runs/run_index.csv     every run of every comparison
  work/exploratory/runs/run_outcomes.csv  attainment of the runs of the comparisons (extract_run_outcomes.py)
  work/rq2/aggregate/inputs/run_outcomes.csv attainment of the runs shared with the
                                          RQ2 common-rule conditions (by run key)
  work/exploratory/judgments/*.csv        judgment tables from flatten_judgments.py

Outputs (work/exploratory/out/, or --out):
  attainment.csv                Figure 38 and Appendix I.9 attainment counts
  first_attainment_ls20.csv     Table 63 (first attainment action T, LS20 runs)
  continuation_correctness.csv  Table 62 (fully correct events over the
                                15-action continuation, K = judged observations)
  immediate_rates.csv           fully correct rate over all GT events at the
                                first resumed observation (Appendix I.7)
  r11l_target_events.csv        R11L target events at the first resumed
                                observation (Appendix I.9)
  table60_targets.csv           Table 61 (target GT event and supplied text
                                of each scene)
No model or network access is needed.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "results/exploratory"
WORK = REPO / "work"
OUT = WORK / "exploratory/out"
N = 15


def read(p: Path) -> list[dict]:
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if path.exists():
        path.unlink()
    tmp.rename(path)


def num(x: str):
    return None if x in ("", None) else int(float(x))


def run_outcomes() -> dict[tuple[str, str, int], dict]:
    """(condition_id, arm, replicate) -> {'T': int, 'attained': 0/1}."""
    own = {(r["condition_id"], r["arm"], int(r["replicate"])): r for r in read(WORK / "exploratory/runs/run_outcomes.csv")}
    rq2 = {r["run_key"]: r for r in read(WORK / "rq2/aggregate/inputs/run_outcomes.csv")}
    out = {}
    for r in read(DATA / "runs/run_index.csv"):
        key = (r["condition_id"], r["arm"], int(r["replicate"]))
        if r["location"] == "exploratory":
            o = own[key]
            t = num(o["first_attainment_action"])
            n = int(o["recorded_actions"])
        else:
            o = rq2[r["rq2_run_key"]]
            t = num(o["first_level_gain_action"])
            n = int(o["recorded_actions"])
        attained = int(t is not None and t <= N)
        out[key] = {"T": t if attained else N + 1, "attained": attained, "actions": n}
    return out


def attainment(conds: list[dict], outc: dict) -> None:
    rows = []
    for c in conds:
        line = {k: c[k] for k in ("condition_id", "paper_reference", "model", "game",
                                  "original_trial", "observation", "supplied_change")}
        for arm in ("none", "message"):
            rs = [v for (cid, a, _), v in outc.items() if cid == c["condition_id"] and a == arm]
            line[f"{arm}_runs"] = len(rs)
            line[f"{arm}_attained"] = sum(v["attained"] for v in rs)
            line[f"{arm}_speed_P_sum"] = sum(N + 1 - v["T"] for v in rs)
        rows.append(line)
    write("attainment.csv", rows)


def first_attainment_ls20(outc: dict) -> None:
    cols = [("ls20_opus5_trial2_obs34_rotation", "none", "obs34_none"), ("ls20_opus5_trial2_obs34_rotation", "message", "obs34_target_change"),
            ("ls20_opus5_trial2_obs36_movement", "none", "obs36_none"), ("ls20_opus5_trial2_obs36_movement", "message", "obs36_message")]
    rows = []
    for rep in range(1, 11):
        line = {"replicate": rep}
        for cid, arm, name in cols:
            v = outc[(cid, arm, rep)]
            line[name] = v["T"] if v["attained"] else "-"
        rows.append(line)
    write("first_attainment_ls20.csv", rows)


def fully_correct(e: dict) -> bool:
    return e["reported"] == "1" and e["entity"] == "1" and e["content"] == "1"


def continuation(conds: list[dict]) -> None:
    obs = [r for r in read(WORK / "exploratory/judgments/judged_observations.csv") if r["scope"] == "continuation"]
    ev = read(WORK / "exploratory/judgments/continuation_event_judgments.csv")
    meta = {c["condition_id"]: c for c in conds}
    rows = []
    for cid in ("ls20_opus5_trial2_obs34_rotation", "ls20_opus5_trial2_obs36_movement", "ar25_opus5_trial3_obs15_piece_movement", "ar25_opus5_trial1_obs15_band_change"):
        for arm in ("none", "message"):
            line = {"condition_id": cid, "game": meta[cid]["game"], "original_trial": meta[cid]["original_trial"],
                    "observation": meta[cid]["observation"], "arm": arm}
            for judge in ("GLM", "Sol"):
                e = [x for x in ev if x["condition_id"] == cid and x["arm"] == arm and x["judge"] == judge]
                k = sum(1 for x in obs if x["condition_id"] == cid and x["arm"] == arm and x["judge"] == judge)
                fc = sum(fully_correct(x) for x in e)
                line[f"{judge}_fully_correct"] = fc
                line[f"{judge}_events"] = len(e)
                line[f"{judge}_rate_pct"] = f"{100 * fc / len(e):.1f}"
                line[f"{judge}_K"] = k
            rows.append(line)
    write("continuation_correctness.csv", rows)


def immediate(conds: list[dict]) -> None:
    ev = read(WORK / "exploratory/judgments/immediate_event_judgments.csv")
    rows = []
    for c in conds:
        cid = c["condition_id"]
        if not any(x["condition_id"] == cid for x in ev):
            continue
        for arm in ("none", "message"):
            line = {"condition_id": cid, "model": c["model"], "game": c["game"],
                    "original_trial": c["original_trial"], "observation": c["observation"], "arm": arm}
            for judge in ("GLM", "Sol"):
                e = [x for x in ev if x["condition_id"] == cid and x["arm"] == arm and x["judge"] == judge]
                fc = sum(fully_correct(x) for x in e)
                line[f"{judge}_runs"] = len({x["run_id"] for x in e})
                line[f"{judge}_reported"] = sum(x["reported"] == "1" for x in e)
                line[f"{judge}_fully_correct"] = fc
                line[f"{judge}_events"] = len(e)
                line[f"{judge}_rate_pct"] = f"{100 * fc / len(e):.1f}" if e else ""
            rows.append(line)
    write("immediate_rates.csv", rows)


def r11l() -> None:
    ev = read(WORK / "exploratory/judgments/r11l_target_event_judgments.csv")
    rows = []
    for cid, arm in (("r11l_opus5_trial1_obs29", "none"), ("r11l_opus5_trial1_obs29_upper_arm_turns_off", "message"),
                     ("r11l_opus5_trial1_obs29_lower_arm_turns_on", "message"), ("r11l_opus5_trial1_obs29_both_arm_changes", "message")):
        for judge in ("GLM", "Sol"):
            for eid in ("1", "2"):
                e = [x for x in ev if x["condition_id"] == cid and x["judge"] == judge and x["gt_event_id"] == eid]
                rows.append({"condition_id": cid, "arm": arm, "judge": judge, "gt_event_id": eid,
                             "runs": len(e), "reported": sum(x["reported"] == "1" for x in e),
                             "entity_correct": sum(x["entity"] == "1" for x in e),
                             "content_correct": sum(x["content"] == "1" for x in e),
                             "fully_correct": sum(fully_correct(x) for x in e)})
    write("r11l_target_events.csv", rows)


def targets_table60(conds: list[dict]) -> None:
    """Target GT event and the text supplied once, for the scenes of Table 61."""
    import json
    import sys
    sys.path.insert(0, str(HERE.parent / "rq2/messages"))
    import make_messages
    msgs = make_messages.conditions(HERE.parent)
    meta = {c["condition_id"]: c for c in conds}
    scenes = [("Opus5", "LS20", 2, 34, "ls20_opus5_trial2_obs34_rotation"), ("Opus5", "LS20", 2, 36, "ls20_opus5_trial2_obs36_movement"),
              ("Opus5", "VC33", 1, 27, "vc33_opus5_trial1_obs27_white_region_extends"), ("Opus5", "VC33", 1, 22, "vc33_opus5_trial1_obs22_white_region_shrinks"),
              ("Qwen3.8-Max", "VC33", 2, 19, "vc33_qwen38max_trial2_obs19_yellow_object_moves"), ("Qwen3.8-Max", "LS20", 3, 26, None)]
    key = {"Opus5": "opus5", "Qwen3.8-Max": "qwen38max"}
    rows = []
    for model, game, trial, obs, cid in scenes:
        cj = HERE / f"conditions/{cid}/condition.json" if cid else None
        if cj is not None and cj.exists():
            c = json.loads(cj.read_text())
            gt = c["source_gt"] if isinstance(c["source_gt"], list) else json.loads(c["source_gt"])
            target = " | ".join(gt[i - 1] for i in c["target_event_ids"])
            text = c["cue"]
            where = f"exploratory/conditions/{cid}"
        else:
            m = next(r for r in msgs if r["model"] == key[model] and r["game"] == game.lower()
                     and int(r["source_run"]) == trial and int(r["step"]) == obs)
            target, text = m["gt_event"], m["message"]
            where = f"rq2/messages ({key[model]}/{game.lower()})"
        rows.append({"model": model, "game": game, "original_trial": trial, "observation": obs,
                     "exploratory_condition": cid or "", "target_gt_event": target,
                     "supplied_text": text, "defined_in": where,
                     "figure38": meta[cid]["paper_reference"] if cid else ""})
    write("table60_targets.csv", rows)


def main() -> None:
    conds = read(HERE / "conditions.csv")
    outc = run_outcomes()
    attainment(conds, outc)
    first_attainment_ls20(outc)
    continuation(conds)
    immediate(conds)
    r11l()
    targets_table60(conds)
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default: work/exploratory/out/)")
    OUT = ap.parse_args().out
    main()
