# judging

Scoring code of the RQ1 runs (Section 3.3, Appendices D.1 and E). GPT-5.6 Sol (primary judge) and GLM-5.2 (second judge) score each Reasoning Log against the GT events of its observation.

Terms are defined in [experiments/FORMATS.md](../../experiments/FORMATS.md#terms).

## Files

- `score_rq1.py` scores the RQ1 runs of one game with both judges (settings of Table 13), reading `results/rq1/inputs/`.
- `build_manifest.py` builds the default scoring manifest of the 400 runs.
- `collect_judgments.py` writes the judgments of `score_rq1.py` in the layout of `results/rq1/judgments/`. `--base results/rq1/judgments` adds the saved judgments of the other runs for `experiments/rq1/aggregate/`.
- `judge_adapter.py` builds the user message of an observation and checks the judge output. `openrouter_stream.py` receives the streamed responses.
- `game_config.json` gives each game's mechanics and codebook mapping or validator.
- `validators/` checks the ID ranges, duplicates, label values and null conditions of the judge outputs of the ten games without a codebook mapping.
- `common/` contains helpers shared by the scorers: `make_predictions.py` builds a run's judge input `predictions.json`, `judge_common.py` has shared functions, and `sol_schema_check.py` checks a Sol output against `sol_schema_template.json`.

On the ten games with a codebook mapping (DC22, KA59, R11L, RE86, S5I5, SB26, SC25, SK48, SU15, TN36), the user message also lists the mapping rows of the evaluated GT events. The Sol request also carries the output schema. `experiments/rq2/judging/` uses this code to score the first resumed reports.

## Scoring one game

To score the runs of one game, run:
```bash
export OPENROUTER_API_KEY=<key>
python pipeline/judging/score_rq1.py --game ar25 --out work/ar25 --phase smoke
python pipeline/judging/score_rq1.py --game ar25 --out work/ar25 --phase all
```
- `--cells` and `--steps` restrict the runs and observations.
- `--manifest` scores runs outside this repository (see `--help`).
- A rerun with the same `--out` sends only the missing judgments.

For both RQ1 and RQ2, `JUDGE_SOL_MAX_TOKENS` and `JUDGE_GLM_MAX_TOKENS` optionally set a positive output token limit. If unset, the request omits that limit. The other judge settings follow Table 13.

## Judge output

For each GT event, the judge assigns four labels (0 or 1):
- `reported`: the Reasoning Log mentions the change.
- `entity`: it attributes the change to the entity that changed.
- `content`: it states the type of change and its required attributes correctly.
- `hedge`: it qualifies the change, as with "probably".

When `reported` is 0, the other three are null. A GT event is fully correct when `reported`, `entity` and `content` are 1. `evidence` quotes the text behind the labels. `gimmick` is the game mechanic of the event ([column names](../../experiments/FORMATS.md#column-names-and-the-words-of-the-paper)).

Each claim of the Reasoning Log gets one class:

| Class | Meaning |
|---|---|
| `linked` | It corresponds to a GT event; attribute errors are scored on that event. |
| `unsupported` | It belongs to a game mechanic, but has no corresponding GT evidence. |
| `out_of_scope` | It belongs to none of the game mechanics of the evaluation prompt. |
| `indeterminate` | Its game mechanic or object cannot be determined. |

For analysis, the RQ1 and RQ2 aggregation scripts apply the [reported-event evidence rule](../../experiments/FORMATS.md#scoring).

`reasoning` is a free-text note. `generic_report` marks changes asserted only in general terms and is unused in the analysis. `gimmicks_mentioned` lists the game mechanics that the Reasoning Log mentions. It feeds only the prior-mention variable of `experiments/rq1/aggregate/build_records.py`.

The saved judgments in `results/rq1/judgments/` leave out `reasoning`, and on games with a codebook mapping also the Sol schema constants `n_mapped`, `expected_mapping` and `mapping_audit`. To check one with `judge_adapter.validate`, add these from `judge_adapter.schema_for_step` and a `reasoning` string.

## Building the judge input of a run

To build the `predictions.json` of one run from its ledger, recording and GT, run:
```bash
R=logs/rq1/ls20_opus5_plain_s2; mkdir -p work/pred
gunzip -c $R/ledger.jsonl.gz > work/pred/ledger.jsonl
gunzip -c $R/recording.jsonl.gz > work/pred/recording.jsonl
python pipeline/gt/replay/align_ledger_gt.py --ledger work/pred/ledger.jsonl --recording work/pred/recording.jsonl \
    --out work/pred/run.aligned.jsonl
python pipeline/judging/common/make_predictions.py --aligned work/pred/run.aligned.jsonl --recording work/pred/recording.jsonl \
    --gt-replay results/rq1/inputs/ls20_opus5_plain_s2/gt.jsonl --out work/pred/predictions.json \
    --excluded results/rq1/inputs/excluded_observations.csv --run-id ls20_opus5_plain_s2
```
- `align_ledger_gt.py` exits with code 2 when an observation matches no recorded frame. It still writes every row (`aligned=false` for such observations), so run `make_predictions.py` without `&&`.
- `--excluded` leaves out the observations listed in `results/rq1/inputs/excluded_observations.csv`.

The result equals the `predictions.json` in `results/rq1/inputs/ls20_opus5_plain_s2/`.
