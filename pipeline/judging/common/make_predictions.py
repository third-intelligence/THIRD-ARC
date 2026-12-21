#!/usr/bin/env python3
"""Build the judge input predictions.json of a run from the aligned observations and the GT.

Each record pairs one observation (its Reasoning Log) with the GT lines of
the frame the model actually saw: the aligner output (pipeline/gt/replay/
align_ledger_gt.py) gives the seen frame index, and the GT lines are those of
the GT row whose action_idx equals that index.

Index of the seen frame: the aligner maps hash-identical frames to the
earliest index not before the previous match. The expected index of observation N is
N-1 (observation N describes the result of action N-1):
  - seen_frame_idx == step-1: kept;
  - the recording hash at step-1 equals seen_frame_hash: set to step-1 (same
    frame content at the expected index);
  - the action before the observation was answered without a frame (after
    GAME_OVER): seen_frame_idx is kept (the model was shown the last frame);
  - otherwise: seen_frame_idx is kept (the hashes differ, so the hash match
    is used) and the record is flagged idx_disambiguated=false.

Handling by drop_class (the aligner's classification; rows without a
drop_class are classified here from the row's flags with the same rules):
  null                    emitted for normal judging.
  "partial_output"        emitted for normal judging (the visible part is
                          judged) and flagged partial_output=true.
  "empty_output"          emitted with predicted_action_log="",
                          mechanical_miss=true and judge_skip=true; the GT lines
                          are attached. pipeline/judging/score_rq1.py does not send a
                          record with judge_skip to the judges and writes no
                          judgment for it. The RQ1 aggregation
                          (experiments/rq1/aggregate/build_records.py) takes the GT events
                          from the judgments, so the events of the observation
                          are not in the denominators.
  "measurement_excluded"  not emitted; the steps and per-reason counts are in
                          the summary (drop_steps_by_class,
                          excluded_reason_counts).

With --excluded and --run-id, an observation that the CSV (columns run, step,
reason; results/rq1/inputs/excluded_observations.csv) lists for the run is handled as
"measurement_excluded" with the listed reason.

GT rows (gt.jsonl):
  {action_idx, action{name,x,y}, frame_hash, hash_match, state,
   levels_completed, level, is_level_transition, action_log:[lines], ...}

Level columns: every record carries `level`, the 1-based level of the GT row
(when the row has no level field, the largest level(N) tag in its lines), and
`is_transition_step`, true when the GT row is a level boundary. Over the
records in step order the level must never decrease; a decrease is an error
(level_monotonic_ok=false, exit code 4). On non-transition rows every
level(N) tag in the GT lines must equal the row level (mismatches are counted
as n_level_tag_mismatch); transition rows are exempt because their lines
carry the level before the boundary while the row carries the new level.

Summary counts: n_emitted / n_emitted_normal count the records for normal
judging, n_emitted_total all records. dropped_* count the rows that are not
aligned or do not go to normal judging (the aligner's `scorable` flag),
including the empty rows that are emitted with judge_skip=true;
dropped_empty_obs counts the rows with empty observation text.

Usage:
  python pipeline/judging/common/make_predictions.py --aligned <run>.aligned.jsonl \
      --recording <recording.jsonl> --gt-replay <gt.jsonl> \
      --out predictions.json [--summary <summary.json>] \
      [--excluded results/rq1/inputs/excluded_observations.csv --run-id <run_id>]
"""

import argparse
import csv
import hashlib
import json
import re
import sys


def canon_hash(frame):
    """Canonical sha1 of a frame (list of grids) -- must match align_ledger_gt.py."""
    return hashlib.sha1(
        json.dumps(frame, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------------
# drop classification (same rules as align_ledger_gt.classify_drop)
# ------------------------------------------------------------------
CLASS_EMPTY = "empty_output"
CLASS_PARTIAL = "partial_output"
CLASS_MEASUREMENT = "measurement_excluded"

# level(N) or level(N)_(M) tag inside a GT detail bracket
_LEVEL_TAG_RE = re.compile(r"level\((\d+)\)(?:_\((\d+)\))?")


def drop_info(row):
    """(drop_class | None, reasons list) for an aligned row.

    Uses the aligner's stored drop_class/drop_reasons. A stored
    drop_class=None row whose reasoning is empty is treated as empty_output.
    A row without drop_class is classified from its flags with the aligner's
    rules (priority: measurement not evaluable > empty output > partial
    output).
    """
    sanity = row.get("sanity") or {}
    empty_obs = bool(sanity.get("empty_observation")) \
        or not (row.get("reasoning") or "").strip()
    if "drop_class" in row:
        cls = row["drop_class"]
        reasons = list(row.get("drop_reasons") or [])
        if cls is None and empty_obs:
            return CLASS_EMPTY, ["empty_observation"]
        return cls, reasons
    measurement_reasons = []
    if not row.get("aligned"):
        measurement_reasons.append("not_aligned")
    if not sanity.get("prev_frame_present"):
        measurement_reasons.append("no_prev_frame")
    if sanity.get("overflow_flag"):
        measurement_reasons.append("frame_omitted_overflow")
    if row.get("frame_not_shown"):
        measurement_reasons.append("frame_not_shown")
    other_reasons = []
    if empty_obs:
        other_reasons.append("empty_observation")
    if sanity.get("finish_reason") == "length" and not empty_obs:
        other_reasons.append("finish_reason_length")
    if measurement_reasons:
        return CLASS_MEASUREMENT, measurement_reasons + other_reasons
    if empty_obs:
        return CLASS_EMPTY, other_reasons
    if other_reasons:
        return CLASS_PARTIAL, other_reasons
    return None, []


def gt_level_fields(gt_row):
    """(level, is_transition_step) for a GT row.

    Uses the row's `level` / `is_level_transition` fields. A row without a
    level field falls back to the level(N) tags in its action_log lines (max
    of tag values; transition tags level(a)_(b) contribute b) and the
    presence of a [level_transition] line. (None, None) when undecidable.
    """
    if gt_row is None:
        return None, None
    if "level" in gt_row:
        return gt_row.get("level"), bool(gt_row.get("is_level_transition"))
    levels = []
    has_trans = False
    for line in gt_row.get("action_log") or []:
        if not isinstance(line, str):
            continue
        if line.startswith("[level_transition]"):
            has_trans = True
        for m in _LEVEL_TAG_RE.finditer(line):
            levels.append(int(m.group(2) or m.group(1)))
    if levels:
        return max(levels), has_trans
    return None, (has_trans or None)


def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_action_id(action_taken):
    """ACTION6 -> 6, RESET -> 0. Tolerates dict / str / None / parse_error rows."""
    name = None
    if isinstance(action_taken, dict):
        name = action_taken.get("action") or action_taken.get("name") \
            or action_taken.get("raw")
    elif isinstance(action_taken, str):
        name = action_taken
    if not name or not isinstance(name, str):
        return 0
    if "RESET" in name.upper():
        return 0
    m = re.search(r"ACTION\s*(\d+)", name, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"\d+", name)
    return int(m.group()) if m else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aligned", required=True, help="aligner output (.aligned.jsonl)")
    ap.add_argument("--recording", required=True, help="official recording jsonl")
    ap.add_argument("--gt-replay", required=True, help="GT file of the run, gt.jsonl")
    ap.add_argument("--out", required=True, help="output predictions.json")
    ap.add_argument("--summary", default=None, help="sidecar summary json")
    ap.add_argument("--excluded", default=None,
                    help="CSV (run, step, reason) of observations left out of the judge input; needs --run-id")
    ap.add_argument("--run-id", default=None, help="run ID looked up in --excluded")
    args = ap.parse_args()
    if args.excluded and not args.run_id:
        ap.error("--excluded needs --run-id")
    excluded = {}
    if args.excluded:
        with open(args.excluded, newline="") as f:
            for r in csv.DictReader(f):
                if r["run"] == args.run_id:
                    excluded[int(r["step"])] = r["reason"]

    aligned_rows = load_jsonl(args.aligned)
    recording = load_jsonl(args.recording)

    # --- recording frame hashes, positional order (frame K = result of action K).
    frame_events = [
        line["data"]
        for line in recording
        if isinstance(line.get("data"), dict) and "frame" in line["data"]
    ]
    rec_hashes = [canon_hash(ev["frame"]) for ev in frame_events]

    # --- GT rows: action_idx -> row
    gt_by_idx = {}
    for row in load_jsonl(args.gt_replay):
        gt_by_idx[row["action_idx"]] = row

    predictions = []
    warnings = []
    counts = {
        "n_obs": len(aligned_rows),
        "n_aligned": 0,
        "n_scorable": 0,
        "n_emitted": 0,
        "dropped_total": 0,
        "dropped_not_aligned": 0,
        "dropped_not_scorable": 0,
        "dropped_not_aligned_and_not_scorable": 0,
        "dropped_empty_obs": 0,
        "idx_repinned_to_expected": 0,
        "idx_kept_seen_consistent": 0,
        "idx_kept_no_frame": 0,
        "idx_disambiguated_false": 0,
        "gt_rows_found": 0,
        "gt_rows_missing_for_idx": 0,
        "gt_hash_mismatch": 0,
        # n_emitted counts the records for normal judging; dropped_* count
        # rows that are not aligned or do not go to normal judging (see module
        # docstring).
        # The idx_* and gt_* counters cover every emitted record.
        "n_emitted_total": 0,
        "n_emitted_normal": 0,
        "n_emitted_partial_output": 0,
        "n_emitted_mech_miss": 0,
        "n_excluded_measurement": 0,
        "n_transition_steps_emitted": 0,
        "n_level_from_gt": 0,
        "n_level_missing": 0,
        "n_level_tag_mismatch": 0,
    }
    drop_steps = {"not_aligned": [], "not_scorable": [], "empty_obs": []}
    class_steps = {CLASS_EMPTY: [], CLASS_PARTIAL: [], CLASS_MEASUREMENT: []}
    excluded_reason_counts = {}
    transition_steps = []

    for row in aligned_rows:
        step = row.get("step")
        is_aligned = bool(row.get("aligned"))
        is_scorable = bool(row.get("scorable"))
        # Empty observation text is never scorable.
        # Uses the aligner's flag and also checks the reasoning text.
        is_empty_obs = bool((row.get("sanity") or {}).get("empty_observation")) \
            or not (row.get("reasoning") or "").strip()
        if is_empty_obs:
            is_scorable = False
        if is_aligned:
            counts["n_aligned"] += 1
        if is_scorable:
            counts["n_scorable"] += 1

        # drop class of this row
        drop_class, drop_reasons = drop_info(row)
        if step in excluded and drop_class != CLASS_MEASUREMENT:
            drop_class, drop_reasons = CLASS_MEASUREMENT, [excluded[step]]

        if not is_aligned or not is_scorable:
            # rows that are not aligned or do not go to normal judging (empty
            # rows are counted here although they are emitted below)
            counts["dropped_total"] += 1
            if not is_aligned:
                counts["dropped_not_aligned"] += 1
                drop_steps["not_aligned"].append(step)
            if not is_scorable:
                counts["dropped_not_scorable"] += 1
                drop_steps["not_scorable"].append(step)
            if is_empty_obs:
                counts["dropped_empty_obs"] += 1
                drop_steps["empty_obs"].append(step)
            if not is_aligned and not is_scorable:
                counts["dropped_not_aligned_and_not_scorable"] += 1

        if drop_class is not None:
            class_steps[drop_class].append(step)
        if drop_class == CLASS_MEASUREMENT:
            # (iii) the observation cannot be measured -> excluded and counted
            counts["n_excluded_measurement"] += 1
            for rr in drop_reasons:
                excluded_reason_counts[rr] = excluded_reason_counts.get(rr, 0) + 1
            continue
        if drop_class in (CLASS_EMPTY, CLASS_PARTIAL) and not is_aligned:
            # defensive: cannot attach GT without alignment (the aligner's
            # priority makes this unreachable -- not_aligned is class iii)
            counts["n_excluded_measurement"] += 1
            excluded_reason_counts["not_aligned"] = \
                excluded_reason_counts.get("not_aligned", 0) + 1
            warnings.append(
                f"step {step}: {drop_class} but not aligned; excluded")
            continue

        # --- index disambiguation: expected index = step-1
        seen_idx = row["seen_frame_idx"]
        seen_hash = row.get("seen_frame_hash")
        expected_idx = step - 1
        idx_flag_false = False
        if seen_idx == expected_idx:
            final_idx = seen_idx
            counts["idx_kept_seen_consistent"] += 1
        elif (
            0 <= expected_idx < len(rec_hashes)
            and rec_hashes[expected_idx] == seen_hash
        ):
            # same frame content at the causally expected index -> prefer it
            final_idx = expected_idx
            counts["idx_repinned_to_expected"] += 1
        elif 0 <= expected_idx < len(frame_events) and frame_events[expected_idx]["frame"] == []:
            # the action was answered without a frame (after GAME_OVER): the model saw the last frame
            final_idx = seen_idx
            counts["idx_kept_no_frame"] += 1
        else:
            # the hashes differ; keep the hash-verified index and mark it
            final_idx = seen_idx
            idx_flag_false = True
            counts["idx_disambiguated_false"] += 1
            warnings.append(
                f"step {step}: seen_frame_idx={seen_idx} != expected {expected_idx} "
                f"and hashes differ; kept seen_frame_idx (idx_disambiguated=false)"
            )

        # sanity: emitted index must still hash-match the recording
        if not (0 <= final_idx < len(rec_hashes)) or rec_hashes[final_idx] != seen_hash:
            warnings.append(
                f"step {step}: final_idx {final_idx} hash does not match seen_frame_hash"
            )

        # --- GT lines for the frame the model actually saw
        actual_log = []
        gt_row = gt_by_idx.get(final_idx)
        if gt_row is None:
            counts["gt_rows_missing_for_idx"] += 1
            warnings.append(f"step {step}: no GT row for action_idx {final_idx}")
        else:
            counts["gt_rows_found"] += 1
            actual_log = list(gt_row.get("action_log") or [])
            gt_hash = gt_row.get("frame_hash")
            if gt_hash and seen_hash and gt_hash != seen_hash:
                counts["gt_hash_mismatch"] += 1
                warnings.append(
                    f"step {step}: GT frame_hash != seen_frame_hash "
                    f"at action_idx {final_idx}"
                )

        # --- level columns from the GT row
        level, is_transition_step = gt_level_fields(gt_row)
        if level is not None:
            counts["n_level_from_gt"] += 1
        else:
            counts["n_level_missing"] += 1
        if is_transition_step:
            counts["n_transition_steps_emitted"] += 1
            transition_steps.append(step)
        # cross-check: on non-transition rows every level(N) tag in the GT
        # lines must equal the row level (transition rows exempt: their lines
        # carry the level before the boundary)
        if level is not None and not is_transition_step:
            for line in actual_log:
                for m in _LEVEL_TAG_RE.finditer(line):
                    tag_level = int(m.group(2) or m.group(1))
                    if tag_level != level:
                        counts["n_level_tag_mismatch"] += 1
                        warnings.append(
                            f"step {step}: level tag {tag_level} != row "
                            f"level {level} on non-transition step")

        reasoning = row.get("reasoning") or ""
        pred = {
            "step": step,
            "action_id": parse_action_id(row.get("action_taken")),
            "actual_action_log": actual_log,
            "predicted_action_log": reasoning,
            "raw_response": reasoning,
            # diagnostics (extra keys, ignored by the judge)
            "seen_frame_idx": final_idx,
            "seen_frame_hash": seen_hash,
            # level columns (extra keys, ignored by the judge)
            "level": level,
            "is_transition_step": bool(is_transition_step),
        }
        if idx_flag_false:
            pred["idx_disambiguated"] = False

        if drop_class == CLASS_EMPTY:
            # (i) empty output: emitted with the GT lines and judge_skip; the
            # judges are not called and no judgment is written for it.
            pred["predicted_action_log"] = ""
            pred["mechanical_miss"] = True
            pred["judge_skip"] = True
            pred["drop_class"] = CLASS_EMPTY
            counts["n_emitted_mech_miss"] += 1
        elif drop_class == CLASS_PARTIAL:
            # (ii) the visible part is judged as usual and the observation is marked
            pred["partial_output"] = True
            pred["drop_class"] = CLASS_PARTIAL
            counts["n_emitted_partial_output"] += 1
        else:
            counts["n_emitted"] += 1  # records for normal judging
            counts["n_emitted_normal"] += 1
        predictions.append(pred)
        counts["n_emitted_total"] += 1

    # --- level monotonicity check over emitted records in step order.
    # A level DECREASE is an error (levels only ever advance within a run).
    level_errors = []
    last_level, last_step = None, None
    for pred in predictions:
        lv = pred.get("level")
        if lv is None:
            continue
        if last_level is not None and lv < last_level:
            level_errors.append(
                f"level monotonicity VIOLATED: step {pred['step']} has level "
                f"{lv} < level {last_level} at step {last_step}")
        last_level, last_step = lv, pred["step"]
    warnings.extend(level_errors)

    with open(args.out, "w") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=1)

    summary = {
        "aligned": args.aligned,
        "recording": args.recording,
        "gt_replay": args.gt_replay,
        "out": args.out,
        "counts": counts,
        "drop_steps": drop_steps,
        "drop_steps_by_class": class_steps,
        "excluded_reason_counts": excluded_reason_counts,
        "transition_steps_emitted": transition_steps,
        "level_monotonic_ok": not level_errors,
        "level_errors": level_errors,
        "warnings": warnings,
    }
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)

    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if level_errors:
        print("ERROR: level monotonicity violated (see level_errors)",
              file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
