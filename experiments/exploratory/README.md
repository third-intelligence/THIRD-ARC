# exploratory

`exploratory/` contains the code and conditions of the exploratory comparisons of Appendices I.3 to I.9 and the traces of Appendix J. The run lists (`results/exploratory/runs/`), judgment tables (`results/exploratory/judgments/`), GT of the continuations (`results/exploratory/continuation_gt/`) and outputs (`results/exploratory/out/`) are in `results/exploratory/`; the extraction scripts read these files and write to `work/exploratory/`. `aggregate_exploratory.py` reads the run outcomes and judgment tables produced in `work/` by `extract_run_outcomes.py` and `flatten_judgments.py`.

Terms are defined in [experiments/FORMATS.md](../FORMATS.md#terms), which also describes the run archives and maps column names such as `cue` to the [words of the paper](../FORMATS.md#column-names-and-the-words-of-the-paper).

## Comparisons

The two message conditions are None (`none`) and one-time change message (`message`, displayed as Message). Shared RQ2 runs retain their RQ2 run IDs and `rq2_run_key`; their message condition in these comparison tables is `message`.

`conditions.csv` lists the 20 comparisons in paper order (Figure 38, then Appendix I.9), with model, game, original trial, observation, target event (`supplied_change`) and intervention message (`cue`).

`conditions/<condition_id>/condition.json` gives the source run, observation, GT row, target event IDs, intervention message, number of continuations per arm and number of attaining runs. `cue.txt` contains the intervention message.

The three comparisons with `defined_in` = `rq2` use RQ2 continuations, and `experiments/rq2/continuation/conditions.json` gives their set-up.

## Level attainment

- `results/exploratory/runs/run_index.csv` lists every continuation of every comparison with the path of its archive.
- `results/exploratory/runs/run_outcomes.csv` gives the level attainment of each continuation in `logs/exploratory/`. For continuations shared with RQ2, `aggregate_exploratory.py` reads the `run_outcomes.csv` of RQ2.

To compute `results/exploratory/runs/run_outcomes.csv` from the archives in `logs/exploratory/` (`location` = `exploratory` in `run_index.csv`), run:
```bash
python experiments/exploratory/extract_run_outcomes.py
```

## Judgments

`results/exploratory/judgments/judged_observations.csv` indexes the saved judgments in three tables.

| Table | Observations |
|---|---|
| `results/exploratory/judgments/immediate_event_judgments.csv` | The first resumed observation in the 15 comparisons of Figure 38 |
| `results/exploratory/judgments/continuation_event_judgments.csv` | Every observation of the 15-action continuation in the LS20 and AR25 comparisons of Table 62 |
| `results/exploratory/judgments/r11l_target_event_judgments.csv` | The R11L target events at the first resumed observation (Appendix I.9) |

An empty Reasoning Log is judged at the first resumed observation, with every GT event unreported, and is not judged later in a continuation.

The GT of the Table 62 continuations is in `results/exploratory/continuation_gt/` ([how it is built](#gt-of-the-continuations)).

`flatten_judgments.py` rebuilds the tables and their index from the judgment files in `results/exploratory/judging/` ([format](../FORMATS.md#exploratory-judgments-resultsexploratoryjudging)) and from the RQ2 judgments (`results/rq2/judgments/raw/`). To rebuild the tables in `work/exploratory/judgments/` for comparison with `results/exploratory/judgments/`, run:
```bash
python experiments/exploratory/flatten_judgments.py
```

## GT of the continuations

`results/exploratory/continuation_gt/<run_id>/gt.jsonl` is the GT of each of the 80 continuations in the LS20 and AR25 comparisons of Table 62, with one row per action and the reset in row 0. Observation `n` is judged against the GT lines of row `n - 1`. As for the RQ1 runs, the game server replays the actions of the source run and then of the continuation, and checks every frame by hash. The build uses game-server revision 42ff8fa, `pipeline/gt/replay/build_gt.py` and row layout `no_reason_code`. To rebuild these files and compare them byte for byte, run (with the game server of `pipeline/gt/REGENERATE.md`):
```bash
python experiments/exploratory/build_continuation_gt.py --out-dir work/continuation_gt \
    --server-python pipeline/env/gameserver/.venv/bin/python
```

## Aggregation

`aggregate_exploratory.py` writes the data of Figure 38, Tables 61 to 63 and the immediate fully correct rates to `work/exploratory/out/` (saved in `results/exploratory/out/`). The immediate fully correct rate (fully correct GT events at the first resumed observation) and the rates of Table 62 count the GT events of every game mechanic that the judge evaluated.

## Traces (Appendix J)

`render_trace.py` renders a run archive as a readable trace. `results/exploratory/out/appendix_j/` contains the four traces of Appendix J, from Opus5 on LS20, original trial 2.

| Appendix | Trace in `results/exploratory/out/appendix_j/` | Run ID |
|---|---|---|
| J.2 | `ls20_obs34_none_r05.md` | `ls20_opus5_trial2_obs34_none_r05` |
| J.3 | `ls20_obs34_target_change_r10.md` | `ls20_opus5_trial2_obs34_target_change_r10` |
| J.5 | `ls20_obs36_none_r02.md` | `ls20_opus5_trial2_obs36_movement_none_r02` |
| J.6 | `ls20_obs36_message_r02.md` | `ls20_opus5_trial2_obs36_movement_message_r02` |

The run archives are `logs/rq2/<run_id>/run.tar.gz` (J.2, J.3) and `logs/exploratory/<run_id>/run.tar.gz` (J.5, J.6).

To render the first trace, run:
```bash
python experiments/exploratory/render_trace.py logs/rq2/ls20_opus5_trial2_obs34_none_r05/run.tar.gz \
    --out work/ls20_obs34_none_r05.md
```

The AR25 comparisons at observation 15 (Figure 38 rows 5 to 7) resume both arms with the same shortened history. [FORMATS](../FORMATS.md#ar25-opus5-continuations-at-observation-15) describes their archives.
