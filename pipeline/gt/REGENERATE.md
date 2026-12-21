# Regenerating the RQ1 ground truth

The GT of each RQ1 run (`results/rq1/inputs/<run_id>/gt.jsonl`) is determined by the run's ledger, its recording and the game files of one game-server revision. `regenerate.py` rebuilds it on the game server and compares it byte for byte with the released file. It calls no model or judge API.

Terms are defined in [experiments/FORMATS.md](../../experiments/FORMATS.md#terms). The fields of a row are in [`README.md`](README.md#rows-of-gtjsonl). File names below are relative to `pipeline/gt/`.

## Procedure

1. A GT builder reads the run's actions from the action calls in the ledger.
2. It resets the game on a game server with the game files of the run's revision and sends the actions in order.
3. It compares the frames of each action with the recorded frames by hash (`hash_match`).
4. It takes the GT lines of each action from the transition record, adds a level tag to each line and adds level-transition lines at level boundaries.

## Revision, builder and row layout

| Games | Runs | Game-server revision | GT builder | Row layout |
|---|---|---|---|---|
| AR25 CD82 FT09 LP85 LS20 M0R0 TR87 TU93 VC33 WA30 | 160 | `42ff8fac7e657730d0196d6ca5615cb80b0aa1bc` | `replay/build_gt.py` | `no_reason_code` |
| same 10 games | 34 | `42ff8fac7e657730d0196d6ca5615cb80b0aa1bc` | `replay/build_gt_with_reason_codes.py` | `full` |
| same 10 games | 6: `{ft09,lp85,m0r0,tr87,vc33,wa30}_qwen38max_plain_s1` | `4327c113bd23b08dea864f9a702683f7c798ca56` | `replay/build_gt_with_reason_codes.py` | `basic` |
| DC22 KA59 R11L RE86 S5I5 SB26 SC25 SK48 SU15 TN36 | 195 | `d02ecff5c3270dd1198f1b6a6db4d47e6c2e0e2c` | `replay/build_gt.py` | `no_reason_code` |
| KA59 | 5: `ka59_opus5_plain_s{1..5}` | `d02ecff5c3270dd1198f1b6a6db4d47e6c2e0e2c` with `source/rev_d02ecff/ka59_push_timing.patch` | `replay/build_gt.py` | `no_reason_code` |

`run_builders.csv` gives these per run for the default `--layout auto`. The layouts differ in the fields after `injected_lines`:
- `full`: `transient_verified` and `transient_rule` on every row.
- `no_reason_code`: `transient_verified` on every row, and `transient_rule` only on SC25 rows verified by an SC25 rule.
- `basic`: neither field.

The five KA59 Opus5 runs used the KA59 game file of revision `d29c55b55da5ba349b3eada103a21ce9d1d5f291` (`pipeline/env/gameserver/variants/ka59.py`). The patch gives the d02ecff game file the push timing of this revision.

## Rows with GT lines but no net screen change

Such a row is verified (`transient_verified`) when one of these rules holds, and `transient_rule` names it.

- `TRANSIENT_FLASH`: the lines describe a flash.
- `TRANSIENT_RECIPROCAL_PAIR`: the lines describe a move there and back (layout `full` only).
- `TRANSIENT_SC25_INTRO_COLOR_CYCLE` (first action) and `TRANSIENT_SC25_RESIZE_ROUNDTRIP` (resize cycle of 22 frames): an SC25 row with a single `[change]:[spell_slot_grid]` line. The intermediate frames must change exactly the 3×3 cells of the listed spell slots (top, left, right, bottom), and the last frame must equal the screen before the action.

## Running the regeneration

`regenerate.py` needs the run folders `logs/rq1/<run_id>/` and the game server `pipeline/env/gameserver/` with its `.venv` ([setup](../env/README.md#installing)). The GT builders use only the Python standard library.

To rebuild the GT of all 400 runs and compare it with `results/rq1/inputs/`, run:
```bash
python pipeline/gt/regenerate.py --runs-dir logs/rq1 --runs all \
  --gameserver pipeline/env/gameserver --server-python pipeline/env/gameserver/.venv/bin/python \
  --compare-dir results/rq1/inputs --out-dir work/gt_regen
```
For each revision, `regenerate.py` copies the game server to `work/gt_regen/gameserver_<revision>/`, adds the game files of `source/rev_<revision>/gamesofts/` (and the patch for the five KA59 Opus5 runs), serves it on `127.0.0.1:8461`, replays the runs and stops the server. It then deletes the copy and its replay sessions.
- `--keep-sessions` keeps the copies and the sessions under their `recordings/`.
- `--port` sets another port.
- `--revision <commit>` limits the runs to one revision, for example `42ff8fa` or `d02ecff+ka59_push_timing`.
- `--server-url http://127.0.0.1:<port>` with `--revision` uses a running server. That server keeps the replay sessions in its own recordings folder.

The game server holds every replay session in memory until it stops, so a call for all 400 runs needs much memory. To keep it small, run one call per game, each with its own `--out-dir`, and then run again the runs that did not match:
```bash
for g in $(tail -n +2 pipeline/gt/run_builders.csv | cut -d_ -f1 | sort -u); do
  python pipeline/gt/regenerate.py --runs-dir logs/rq1 --runs $(grep "^${g}_" pipeline/gt/run_builders.csv | cut -d, -f1) \
    --gameserver pipeline/env/gameserver --server-python pipeline/env/gameserver/.venv/bin/python \
    --compare-dir results/rq1/inputs --out-dir work/gt_regen/$g
done
awk -F'\t' 'FNR > 1 && $12 != "True" {print $1}' work/gt_regen/*/regenerate_summary.tsv
```
The last command lists the runs whose `match` is not `True`. Run `regenerate.py` again with these run IDs after `--runs` and a new `--out-dir`.

## Output

`regenerate.py` writes `work/gt_regen/<run_id>/gt.jsonl` and `work/gt_regen/regenerate_summary.tsv` (one row per run, with `builder_rc`, `frame_hash_match`, `identity_ok`, `sha256`, `reference_sha256` and `match`).

- `match` is `True` when the rebuilt file is byte-identical to the released one. The exit code is 0 when every compared run matches.
- `builder_rc` and `identity_ok` report the builder's consistency check and do not decide `match`. The check requires GT lines exactly when the screen changes, and level-transition lines exactly when the level changes. It skips RESET rows and actions that return no frame after GAME_OVER. Such an action keeps the `levels_completed` of the row before it, so it is not a level change. In layout `no_reason_code`, it accepts a move there and back without marking the row. Exit code 3 means that the check flagged some rows; the file is still written and compared.

## Checking the frames on the game server

Replaying the actions of 395 RQ1 runs on `pipeline/env/gameserver/` returns their recorded frames. The five KA59 Opus5 runs need the copy with `variants/ka59.py` ([`pipeline/env/README.md`](../env/README.md#game-server-revisions)). To check one run on a running server, run:
```bash
(cd pipeline/env/gameserver && .venv/bin/python server.py -p 8471 --host 127.0.0.1) &
until curl -s http://127.0.0.1:8471/api/healthcheck > /dev/null; do sleep 1; done
python pipeline/gt/regenerate.py --runs-dir logs/rq1 --runs ls20_opus5_plain_s2 \
    --out-dir work/frames --server-url http://127.0.0.1:8471 --revision 4327c11 --any-revision
```
- `--runs all` replays every run in `run_builders.csv`.
- `--any-revision` also replays runs whose GT comes from another revision.
- Without `--compare-dir`, only the frames are compared.

In `work/frames/regenerate_summary.tsv`, `frame_hash_match` gives the actions with matching frame hashes out of all actions that return frames, including the reset (for example `51/51`). A `builder_rc` of 2 means that some replayed frames differ from the recording.
