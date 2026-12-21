#!/usr/bin/env python3
"""Pair each observation of a run with the frame the model saw, and classify it for judging.

For every observation row of the ledger, the aligner identifies the frame the
model was shown, finds that frame in the official recording, and decides how
the observation is handled by the judge.

Canonical frame hash (both sides): sha1(json.dumps(frame, separators=(',',':')))
where frame is a list of grids (list[list[list[int]]]). The grids are parsed
back out of the newest rendered frame message in the observation request and
hashed, and the hash is matched against the canonical hash of each frame
event in the recording. The ledger's `frame_msg_hashes` are SHA-1 over the
full rendered message text (including the "# State:" / "# Score:" headers),
so they cannot be matched against the recording and are not used.

Duplicate hashes (unchanged frames) are resolved by order: each observation
takes the smallest recording index with the same hash that is >= the index
matched by the previous observation. Rows that cannot be matched are written
with aligned=false and a reason; no index is guessed.

Frame-omission notice: when the frame message was replaced in the request by
the notice "[FRAME OMITTED: ... frame_text_sha1=<hex> ...]", the frame is
identified by the SHA-1 of the rendered frame message, which is rebuilt here
from the recording. The notice must match exactly one frame of the recording.
Such rows are aligned and marked frame_not_shown.

A ledger with more than one run guid, or whose guid does not match the recording, is refused (exit code 3).

Classification of each row (drop_class, with the reasons in drop_reasons):
  null                    judged normally.
  "partial_output"        the output was cut off (finish_reason == "length",
                          text not empty); the visible part is judged
                          normally and the row is flagged.
  "empty_output"          the model's output text is empty. The row is not
                          judged: pipeline/judging/common/make_predictions.py writes it
                          with judge_skip=true, pipeline/judging/score_rq1.py does not
                          send it to the judges, and the RQ1 aggregation takes
                          the GT events from the judgments, so the events of
                          this row are not in the denominators.
  "measurement_excluded"  the measurement is not evaluable: not aligned, no
                          previous frame in context (the first observation),
                          frame omitted by context overflow, or frame not
                          shown. The row is excluded and counted.
Priority when several conditions hold: measurement_excluded > empty_output >
partial_output. When the measurement is not evaluable, an empty or cut-off
output cannot be attributed to the model.

`scorable` is true when the row goes to normal judging: aligned, with
drop_class null or "partial_output".

Usage:
  python pipeline/gt/replay/align_ledger_gt.py --ledger <ledger.jsonl> --recording <recording.jsonl> --out <run.aligned.jsonl>

The inputs are uncompressed .jsonl files; decompress the ledger.jsonl.gz and
recording.jsonl.gz of a run in logs/ first (gunzip -c).

Exit codes: 0 when every observation is aligned; 2 when some observations
could not be aligned: the output is still written in full (those rows with
aligned=false and a reason) and is used as it is:
pipeline/judging/common/make_predictions.py builds predictions.json from it; 3 when
the ledger holds more than one run guid or its guid does not match the
recording (nothing is written).
"""

import argparse
import hashlib
import json
import re
import sys
import textwrap

GRID_HEADER_RE = re.compile(r"^Grid (\d+):\s*$")
GRID_ROW_RE = re.compile(r"^\s*\[")
# Notice of the text harnesses that replaces an oversized rendered frame
# message. The value is the SHA-1 (normally its first 16 hex characters) of
# exactly the string returned by build_func_resp_prompt(), not canon_hash(frame).
# A full 40-character SHA-1 is also accepted.
FRAME_OMITTED_PROSE_RE = re.compile(
    r"^\[FRAME OMITTED: [^\n]*?\bframe_text_sha1=([0-9a-f]{16}(?:[0-9a-f]{24})?)[^\n]*\]$"
)

# Classification tokens (stable machine strings).
CLASS_EMPTY = "empty_output"                # not judged (judge_skip in predictions.json)
CLASS_PARTIAL = "partial_output"            # judged normally, flagged
CLASS_MEASUREMENT = "measurement_excluded"  # excluded, counted


def classify_drop(aligned, prev_frame_present, overflow_flag, finish_reason,
                  empty_obs, frame_not_shown=False):
    """Return (drop_class | None, reasons list) for one observation row.

    None means the row is judged normally.
    Priority: measurement not evaluable > empty output > partial output.
    """
    measurement_reasons = []
    if not aligned:
        measurement_reasons.append("not_aligned")
    if not prev_frame_present:
        measurement_reasons.append("no_prev_frame")
    if overflow_flag:
        measurement_reasons.append("frame_omitted_overflow")
    if frame_not_shown:
        measurement_reasons.append("frame_not_shown")

    other_reasons = []
    if empty_obs:
        other_reasons.append("empty_observation")
    if finish_reason == "length" and not empty_obs:
        other_reasons.append("finish_reason_length")

    if measurement_reasons:
        return CLASS_MEASUREMENT, measurement_reasons + other_reasons
    if empty_obs:
        return CLASS_EMPTY, other_reasons
    if other_reasons:  # finish_reason_length, non-empty
        return CLASS_PARTIAL, other_reasons
    return None, []


def canon_hash(frame):
    """Canonical sha1 of a frame (list of grids)."""
    return hashlib.sha1(
        json.dumps(frame, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def render_frame_message(frame_event):
    """Rebuild the rendered frame message whose SHA-1 the frame-omission notice carries.

    This is the build_func_resp_prompt template of the text harnesses. The
    grid printer leaves a blank line between grids and a trailing newline;
    both details change the hash. The recording carries every value that
    goes into the template.
    """
    frame = frame_event.get("frame")
    if not isinstance(frame, list):
        raise ValueError("recording frame is not a list")
    grids = []
    for grid_idx, grid in enumerate(frame):
        if not isinstance(grid, list):
            raise ValueError(f"recording grid {grid_idx} is not a list")
        rows = []
        for row in grid:
            if not (isinstance(row, list) and all(isinstance(v, int) for v in row)):
                raise ValueError(f"recording grid {grid_idx} has a non-integer row")
            # Python's list rendering is the row form of the harness printer.
            rows.append("  " + str(row))
        grids.append(f"Grid {grid_idx}:\n" + "\n".join(rows))
    if not grids:
        raise ValueError("recording frame has no grids")
    latest_frame = "\n\n".join(grids) + "\n"
    base = textwrap.dedent(
        """
# State:
{state}

# Score:
{score}

# Frame:
{latest_frame}

# TURN:
Reply with a few sentences of plain-text strategy observation about the frame to inform your next action.
        """.format(
            latest_frame=latest_frame,
            score=frame_event.get("levels_completed"),
            state=frame_event.get("state"),
        )
    )
    return base


def parse_frame_from_message(text):
    """Parse the list of grids back out of a rendered frame message.

    Tolerates the surrounding "# State:/# Score:/# Frame:/# TURN:" template:
    only "Grid i:" headers and rows that look like "  [5, 5, ...]" are read.
    Rows are collected only inside a Grid section (after a header), so
    bracketed lines elsewhere in the template are ignored.
    """
    grids = []
    current = None
    for line in text.split("\n"):
        m = GRID_HEADER_RE.match(line)
        if m:
            current = []
            grids.append(current)
            continue
        if current is not None:
            if GRID_ROW_RE.match(line):
                row = json.loads(line.strip())
                if not (isinstance(row, list) and all(isinstance(v, int) for v in row)):
                    raise ValueError(f"non-integer grid row: {line[:80]!r}")
                current.append(row)
            elif line.strip() == "":
                continue  # blank line inside/after grid block
            else:
                current = None  # non-grid content ends the grid section
    if not grids or any(len(g) == 0 for g in grids):
        raise ValueError("no parsable grids in frame message")
    return grids


def newest_frame_or_stub_message(messages):
    """Return the newest rendered frame message (a message containing "Grid 0:")
    or frame-omission notice, or None.
    """
    for msg in reversed(messages):
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue
        if "Grid 0:" in content or FRAME_OMITTED_PROSE_RE.fullmatch(content):
            return content
    return None


def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


class GuidMismatch(ValueError):
    """The ledger holds several run guids, or its run guid does not match the recording."""


def align(ledger, recording):
    """Align the observation rows of a ledger with the frames of the recording.

    Returns (rows, summary): one output row per observation row of the ledger,
    in ledger order, and the counts printed by main(). Raises GuidMismatch when
    the ledger holds several run guids or its run guid does not match the
    recording.
    """
    # --- recording side: frame events in positional order.
    # The K-th frame event (0-indexed) is the result of action K (RESET=0).
    # action_input.id is not used; positions are.
    frame_events = [
        line["data"]
        for line in recording
        if isinstance(line.get("data"), dict) and "frame" in line["data"]
    ]
    rec_hashes = [canon_hash(ev["frame"]) for ev in frame_events]
    # SHA-1 of the rendered frame message of each recording frame, for the
    # frame-omission notice. Matches must be unique over the whole recording
    # before the order rule is applied.
    rec_text_hashes = []
    for i, ev in enumerate(frame_events):
        if ev.get("frame") == []:
            continue  # an action answered without a frame (after GAME_OVER) has no frame message
        try:
            rec_text_hashes.append(
                (i, hashlib.sha1(render_frame_message(ev).encode("utf-8")).hexdigest())
            )
        except ValueError as e:
            print(
                f"WARNING: cannot reconstruct rendered text for recording frame {i}: {e}",
                file=sys.stderr,
            )

    ledger_guids = {r.get("guid") for r in ledger if r.get("guid")}
    rec_guids = {ev.get("guid") for ev in frame_events if ev.get("guid")}
    if len(ledger_guids) > 1:
        raise GuidMismatch(f"the ledger holds rows of several runs: {sorted(ledger_guids)}")
    if ledger_guids and rec_guids and not (ledger_guids & rec_guids):
        raise GuidMismatch(
            f"ledger guid(s) {ledger_guids} do not match recording guid(s) {rec_guids}"
        )

    # --- ledger side: observation rows in order; action rows keyed by step.
    obs_rows = [r for r in ledger if r.get("call_kind") == "observation"]
    action_by_step = {}
    for r in ledger:
        if r.get("call_kind") == "action":
            action_by_step.setdefault(r["step"], r)

    out_rows = []
    n_aligned = n_unmatched = n_scorable = 0
    seen_seq = []
    prev_idx = 0  # next match must be at index >= prev_idx
    class_steps = {}    # drop_class -> [steps]
    reason_counts = {}  # drop reason -> count

    for row in obs_rows:
        step = row["step"]
        reason = None
        seen_idx = None
        seen_hash = None

        content = newest_frame_or_stub_message(row.get("actual_messages", []))
        frame_not_shown = False
        if content is None:
            reason = "no_frame_message_in_actual_messages"
        else:
            prose_stub = FRAME_OMITTED_PROSE_RE.fullmatch(content)
            if prose_stub:
                text_sha = prose_stub.group(1)
                candidates = sorted({
                    i for i, h in rec_text_hashes if h.startswith(text_sha)
                })
                if len(candidates) == 1:
                    candidate = candidates[0]
                    if candidate >= prev_idx:
                        seen_idx = candidate
                        seen_hash = rec_hashes[candidate]
                        frame_not_shown = True
                        prev_idx = seen_idx
                    else:
                        reason = (
                            "prose_stub_unique_match_before_previous_matched_index "
                            f"(candidate={candidate}, floor={prev_idx})"
                        )
                elif not candidates:
                    reason = "prose_stub_frame_text_sha1_not_found_in_recording"
                else:
                    reason = (
                        "prose_stub_frame_text_sha1_not_unique_in_recording "
                        f"(candidates={candidates})"
                    )
            else:
                try:
                    grids = parse_frame_from_message(content)
                    seen_hash = canon_hash(grids)
                except ValueError as e:
                    reason = f"frame_parse_failed: {e}"

        if seen_hash is not None and seen_idx is None:
            candidates = [i for i, h in enumerate(rec_hashes) if h == seen_hash]
            monotonic = [i for i in candidates if i >= prev_idx]
            if monotonic:
                seen_idx = monotonic[0]
                prev_idx = seen_idx
            elif candidates:
                reason = (
                    "hash_matches_only_before_previous_matched_index "
                    f"(candidates={candidates}, floor={prev_idx})"
                )
            else:
                reason = "hash_not_found_in_recording"

        aligned = seen_idx is not None
        finish_reason = row.get("finish_reason")
        act_row = action_by_step.get(step)
        # previous frame in context, no overflow, output complete and not
        # empty, frame shown
        empty_obs = not (row.get("response_text") or "").strip()
        clean = bool(
            row.get("prev_frame_present")
            and not row.get("overflow_flag")
            and finish_reason != "length"
            and not empty_obs
            and not frame_not_shown
        )

        # action taken at the SAME step (the action chosen after this observation)
        action_taken = None
        if act_row and act_row.get("response_text"):
            try:
                action_taken = json.loads(act_row["response_text"])
            except (json.JSONDecodeError, TypeError):
                action_taken = {"raw": act_row["response_text"], "parse_error": True}

        drop_class, drop_reasons = classify_drop(
            aligned=aligned,
            prev_frame_present=bool(row.get("prev_frame_present")),
            overflow_flag=bool(row.get("overflow_flag")),
            finish_reason=finish_reason,
            empty_obs=empty_obs,
            frame_not_shown=frame_not_shown,
        )
        # goes to normal judging: clean, or partial output
        scorable = bool(aligned and (clean or drop_class == CLASS_PARTIAL))

        ev = frame_events[seen_idx] if aligned else None
        out = {
            "step": step,
            "seen_frame_idx": seen_idx,
            "seen_frame_hash": seen_hash,
            "reasoning": row.get("response_text"),
            "action_taken": action_taken,
            "state": ev.get("state") if ev else None,
            "levels_completed": ev.get("levels_completed") if ev else None,
            "sanity": {
                "prev_frame_present": row.get("prev_frame_present"),
                "prev_frame_changed": row.get("prev_frame_changed"),
                "overflow_flag": row.get("overflow_flag"),
                "empty_observation": empty_obs,
                "finish_reason": finish_reason,
            },
            "scorable": scorable,
            "aligned": aligned,
            "drop_class": drop_class,
            "drop_reasons": drop_reasons,
        }
        if frame_not_shown:
            out["frame_not_shown"] = True
        if not aligned:
            out["unaligned_reason"] = reason
        out_rows.append(out)
        if drop_class is not None:
            class_steps.setdefault(drop_class, []).append(step)
            for rr in drop_reasons:
                reason_counts[rr] = reason_counts.get(rr, 0) + 1

        if aligned:
            n_aligned += 1
            seen_seq.append(seen_idx)
        else:
            n_unmatched += 1
            seen_seq.append(None)
        if scorable:
            n_scorable += 1

    summary = dict(
        n_frame_events=len(frame_events), n_obs=len(obs_rows), n_aligned=n_aligned,
        n_unmatched=n_unmatched, n_scorable=n_scorable, class_steps=class_steps,
        reason_counts=reason_counts, seen_seq=seen_seq,
    )
    return out_rows, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--recording", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        out_rows, s = align(load_jsonl(args.ledger), load_jsonl(args.recording))
    except GuidMismatch as e:
        print(f"ERROR: {e}. Refusing to align.", file=sys.stderr)
        return 3

    with open(args.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"ledger:    {args.ledger}")
    print(f"recording: {args.recording} ({s['n_frame_events']} frame events)")
    print(f"out:       {args.out}")
    print(
        f"n_obs={s['n_obs']} n_aligned={s['n_aligned']} "
        f"n_unmatched={s['n_unmatched']} n_scorable={s['n_scorable']}"
    )
    print(
        "drop_class counts: "
        + json.dumps({c: len(v) for c, v in sorted(s['class_steps'].items())})
    )
    for c in sorted(s['class_steps']):
        print(f"  {c}: steps {s['class_steps'][c]}")
    print(f"drop reason counts: {json.dumps(dict(sorted(s['reason_counts'].items())))}")
    print(f"seen_frame_idx sequence: {s['seen_seq']}")
    for r in out_rows:
        if not r["aligned"]:
            print(f"  UNMATCHED step {r['step']}: {r['unaligned_reason']}")
    return 0 if s['n_unmatched'] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
