# gt

Code and game files that build the ground truth (GT) of visible changes (Section 3.2, Appendices C and E.5), stored per RQ1 run in `results/rq1/inputs/<run_id>/gt.jsonl`. [`REGENERATE.md`](REGENERATE.md) rebuilds it.

Terms are defined in [experiments/FORMATS.md](../../experiments/FORMATS.md#terms).

## Files

Paths are relative to `pipeline/gt/`.

- `source/rev_<revision>/gamesofts/` contains the instrumented game files (`modify/<game>/<game>.py`) of revisions 42ff8fa and d02ecff, and `_action_log.py`, which writes the transition records. `source/rev_d02ecff/ka59_push_timing.patch` gives the d02ecff KA59 game file the push timing of revision d29c55b ([`REGENERATE.md`](REGENERATE.md#revision-builder-and-row-layout)).
- `replay/build_gt.py` and `replay/build_gt_with_reason_codes.py` are the GT builders. `replay/align_ledger_gt.py` matches each Reasoning Log to the frames the model saw before writing it.
- `regenerate.py` rebuilds the GT of saved runs and compares it with the released files.
- `run_builders.csv` gives the game-server revision, GT builder and row layout of each RQ1 run.
- `codebooks/mappings/` contains the codebook mappings of ten games. `pipeline/judging/game_config.json` names each game's file under `mapping`.

The evaluation scope (99 game–mechanic pairs) is in `experiments/rq1/scope/`.

## Source of the games

The 20 games are those of the ARC-AGI-3 Public Demo Set by the ARC Prize Foundation. The game files in `source/` and `pipeline/env/gameserver/` are modified versions that write transition records and carry comments describing each game. `pipeline/env/gameserver/gamesofts/modify/<game>/metadata.json` gives the ID of the original game, for example `ar25-e3c63847`. The frames in `logs/` and `results/` are frames of these games. The license of the game files is in `source/LICENSE` and `pipeline/env/gameserver/gamesofts/modify/LICENSE`.

## Rows of `gt.jsonl`

One row per action; row 0 is the reset. An action sent after GAME_OVER that returns no frame still has its row, with an empty `action_log` and the `levels_completed` of the row before it.

| Field | Content |
|---|---|
| `action_idx`, `action` | Index of the action, and the action with `name`, `x` and `y` |
| `frame_hash`, `hash_match` | Hash of the replayed frames, and whether it matches the recording |
| `state`, `levels_completed`, `level` | Game state, completed levels and level (from 1) after the action |
| `is_level_transition` | Whether the number of completed levels changed |
| `action_log` | GT lines of the action |
| `injected_lines` | Level-transition lines added at a level boundary (also in `action_log`) |
| `suppressed_lines` | Counter lines of the ending level replaced by the level-transition lines (not in `action_log`) |
| `transient_verified`, `transient_rule` | Check of a row with GT lines but no net screen change ([`REGENERATE.md`](REGENERATE.md#rows-with-gt-lines-but-no-net-screen-change)) |

## Codebook mappings

A GT line matches the row whose `verb` and `raw_target` equal its first two tags and whose `param_rule` (`ANY`, `HAS_EDGES`, `NO_EDGES` or `SNAME=<name>`) holds for its details.

- `source_category`: entity category of the target.
- `canonical_codebook`: game mechanic under which the line is scored.
- `status_codebook`: `active`, `not_scored` (game status and initial layout) or `excluded` (outside the evaluation scope).
- `scope_codebook`: `MAIN`, `AUX`, `EXCLUDED`, `HUD` (budget bar) or `METADATA` (`not_scored` lines).

A GT event is scored when its row is `active` with scope `MAIN`, `AUX` or `HUD`.
