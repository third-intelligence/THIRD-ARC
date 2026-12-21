# explain

The explain condition uses the same procedure as the RQ1 runs, with one sentence added to the observation instruction asking the agent to describe what changed from the previous frame.

> Compare this frame to the previous frame and explicitly describe what changed (any movement direction, color change, or state toggle).

`runs.csv` pairs each of the 80 explain runs (20 games, four models, original trial 1) with its RQ1 run of the same model, game and original trial (`rq1_run_id`).

| Column | Meaning |
|---|---|
| `run_id` | ID of the explain run |
| `game`, `model`, `replicate` | Game, model and original trial |
| `rq1_run_id` | The paired RQ1 run in `logs/rq1/` |
| `gt_layout`, `gt_revision` | GT row layout and game-server revision of the paired RQ1 run (`pipeline/gt/run_builders.csv`) |

| Path | Content |
|---|---|
| `logs/explain/<run_id>/` | `ledger.jsonl.gz` and `recording.jsonl.gz`, in the format of `logs/rq1/` |
| `results/explain/inputs/<run_id>/` | `gt.jsonl` and `predictions.json`, in the format of `results/rq1/inputs/` |
| `results/explain/judgments/<run_id>/` | `sol.json` and `glm.json`, in the format of `results/rq1/judgments/` |
| `results/explain/judgments/judgments_manifest.csv` | SHA-256 and counts of the 160 judgment files for the 80 explain runs |
| `results/explain/aggregate/{rq1,explain}/` | `derived/` and `outputs/`, with the point estimates of `results/rq1/aggregate/` |
| `results/explain/aggregate/` | `table_rq1_format.csv`, `points.csv` and `denominators.csv` |
| `experiments/explain/build_inputs.sh` | Builds the judge inputs from the logs |
| `experiments/explain/score.sh` | Scores the explain runs with the RQ1 judging code |
| `experiments/explain/aggregate.sh` | Applies the RQ1 aggregation to the explain runs and paired RQ1 runs |
| `experiments/explain/compare.py` | Writes the comparison table and per-game data |
| `experiments/explain/check_package.sh` | Checks the files without model or network calls |

Run from the repository root with the packages of the Quick Start.

```bash
# Judge inputs (GT needs the local game server)
bash experiments/explain/build_inputs.sh
# Judgments (written to work/explain/judgments/)
EXPLAIN_INPUTS=work/explain/inputs bash experiments/explain/score.sh smoke
EXPLAIN_INPUTS=work/explain/inputs bash experiments/explain/score.sh all
# Explain condition comparison (no model or network calls)
bash experiments/explain/aggregate.sh
# Aggregate judgments written by score.sh
bash experiments/explain/aggregate.sh --judgments work/explain/judgments
# Check the saved logs, inputs and judgments (no model or network calls)
bash experiments/explain/check_package.sh
```

The aggregation scripts write to `work/explain/aggregate/`. Each output equals the file with the same path in `results/explain/aggregate/`. To check, run:

```bash
(cd work/explain/aggregate && find . -type f | while read f; do cmp "$f" "../../../results/explain/aggregate/$f" || exit 1; done)
```
