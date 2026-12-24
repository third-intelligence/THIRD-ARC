<div align="center">
  <h1>THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules</h1>
  <p>
    Jin Nakamura<sup>1,2</sup>, Naoki Takahashi<sup>1,3</sup>, Yoshihide Sawada<sup>1,4</sup>, Fumiya Uchiyama<sup>1,5</sup>,<br>
    Shota Takashiro<sup>1,6</sup>, Masanori Koyama<sup>1,6</sup>, Kohei Hayashi<sup>1,6</sup>
  </p>
  <p>
    <sup>1</sup> <a href="https://third-intelligence.com/en">Third Intelligence, Inc.</a> &nbsp; <sup>2</sup> The University of Osaka &nbsp; <sup>3</sup> Hokkaido University<br>
    <sup>4</sup> Aichi Sangyo University &nbsp; <sup>5</sup> SOKENDAI &nbsp; <sup>6</sup> The University of Tokyo
  </p>
</div>

<p align="center">
  <a href="https://arxiv.org/abs/2612.30616"><img src="https://img.shields.io/badge/arXiv-2612.30616-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/third-intelligence/THIRD-ARC"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-yellow.svg" alt="Dataset: Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-blue.svg" alt="Code: MIT"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg" alt="Data: CC BY 4.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-blue.svg" alt="Python 3.12+">
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#evaluate-your-own-agent">Evaluate Your Own Agent</a> · <a href="#reproduce-the-papers-numbers">Reproduce the Paper's Numbers</a>
</p>

<p align="center">
  <img src="assets/overview.png" alt="Overview" width="800">
</p>

---

* **Background**: LLM agents play 20 of the 25 games in the ARC-AGI-3 Public Demo Set. The rules, controls and goals are not given.
* **Problem**: Success or failure alone does not show whether an agent misperceived the screen or planned badly.
* **Diagnosis**: After each action, the agent writes a report (its Reasoning Log). Two LLM judges compare it with the ground truth (GT) of the visible changes.
* **Intervention**: We resume execution from the same state and history, with and without a single message describing an unreported or misreported change.
* **RQ1**: How accurately do LLM agents report screen changes after their actions?
  * The reports of all four models omit some changes. Agents also misdescribe changes they mention, so mention alone does not establish report accuracy.
* **RQ2**: Does a message describing an unreported or misreported change improve target-report accuracy and level attainment?
  * The intervention improves reporting accuracy for the selected change in the first resumed report and increases aggregate level attainment in both Qwen3.8-Max and Opus5, consistent with the diagnosed errors having limited progress at some of the tested points.

## News

* **2026-12-24** — [Dataset on Hugging Face](https://huggingface.co/datasets/third-intelligence/THIRD-ARC).
* **2026-12-18** — [Code and data release](#contents).
* **2026-12-18** — [Paper on arXiv](https://arxiv.org/abs/2612.30616).

## Contents

This repository holds the code, the evaluation prompts, the game files and the data. The terms are defined in [`experiments/FORMATS.md`](experiments/FORMATS.md#terms).

The results for the Target-only and `explain` conditions come from additional experiments not reported in the paper.

<details>
<summary>Repository structure</summary>

```
├── pipeline/
│   ├── harness/            <- code that runs the agents and records each run
│   ├── prompts/judge/      <- prompt given to the judges for each game
│   ├── gt/                 <- code that builds the GT, and the modified game files
│   ├── judging/            <- code that scores the RQ1 runs with the judges
│   └── env/                <- local server that runs the 20 games
├── experiments/
│   ├── rq1/                <- RQ1 aggregation
│   ├── explain/            <- explain condition comparison
│   ├── rq2/                <- RQ2 target selection, messages, resumed runs and aggregation
│   ├── exploratory/        <- exploratory comparisons (appendix)
│   ├── human_validation/   <- comparison of the judges with human labels
│   └── FORMATS.md          <- terms and file formats
├── logs/
│   ├── rq1/                <- 400 RQ1 runs
│   ├── explain/            <- 80 explain runs
│   ├── rq2/                <- 1,000 RQ2 runs resumed from the RQ1 runs
│   └── exploratory/        <- resumed runs of the exploratory comparisons (appendix)
└── results/
    ├── rq1/                <- GT, judgments and outputs of RQ1
    ├── explain/            <- GT, judge inputs, judgments and outputs of the explain runs
    ├── rq2/                <- judgments and outputs of RQ2
    ├── exploratory/        <- judgments and outputs of the exploratory comparisons
    └── human_validation/   <- human labels and agreement with the judges
```

</details>

[`pipeline/README.md`](pipeline/README.md), [`experiments/README.md`](experiments/README.md), [`logs/README.md`](logs/README.md) and [`results/README.md`](results/README.md) list the files of each folder.

For questions about the code or data, contact Jin Nakamura at <jin.nakamura@ist.osaka-u.ac.jp>.

## Quick Start

Clone or download the repository (about 180 MB with the data). Run the commands below in its folder. The harness needs `uv`. The commands install the packages, run one agent on LS20 through OpenRouter and evaluate its log.
```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r pipeline/env/requirements.txt
python3.12 -m venv pipeline/env/gameserver/.venv
pipeline/env/gameserver/.venv/bin/pip install -r pipeline/env/requirements-gameserver.txt
(cd pipeline/env/gameserver && .venv/bin/python server.py -p 8001 --host 127.0.0.1) &
(cd pipeline/harness && uv sync)
export OPENAI_API_KEY=<OpenRouter key> OPENROUTER_API_KEY=<OpenRouter key>
# 1. Run the agent
(cd pipeline/harness && uv run python run_rq1.py --model opus5 --game ls20 --replicate 1 --port 8001 \
    --out ../../work/my_runs/ls20_myagent_s1)
# 2. GT: replay the actions on the game server
python pipeline/gt/regenerate.py --runs-dir work/my_runs --runs ls20_myagent_s1 --out-dir work/my_gt \
    --server-python pipeline/env/gameserver/.venv/bin/python
# 3. Judge input
R=work/my_runs/ls20_myagent_s1; D=work/new_runs/ls20_myagent_s1; mkdir -p $D && cp work/my_gt/ls20_myagent_s1/gt.jsonl $D/
python pipeline/gt/replay/align_ledger_gt.py --ledger $R/ledger.jsonl --recording $R/recording.jsonl --out $D/run.aligned.jsonl
python pipeline/judging/common/make_predictions.py --aligned $D/run.aligned.jsonl --recording $R/recording.jsonl \
    --gt-replay $D/gt.jsonl --out $D/predictions.json
# 4. Score with both judges
cat > work/new_runs/manifest.json <<'EOF'
{"cells": [{"cell_id": "ls20_myagent_s1", "game": "ls20", "model": "myagent", "seed": 1,
            "predictions": "ls20_myagent_s1/predictions.json", "gt": "ls20_myagent_s1/gt.jsonl"}]}
EOF
python pipeline/judging/score_rq1.py --game ls20 --manifest work/new_runs/manifest.json --out work/new_runs/scores_ls20 --phase smoke
python pipeline/judging/score_rq1.py --game ls20 --manifest work/new_runs/manifest.json --out work/new_runs/scores_ls20 --phase all
# 5. Compute the RQ1 numbers of your run
python pipeline/judging/collect_judgments.py --scores work/new_runs/scores_* --manifest work/new_runs/manifest.json --out work/my_judgments
python experiments/rq1/aggregate/build_records.py --own-runs --judgments work/my_judgments --out work/my_derived
python experiments/rq1/aggregate/rq1_statistics.py --own-runs --data work/my_derived --out work/my_outputs
```

## Run the Experiments

### Game server
The game server in `pipeline/env/gameserver/` serves the 20 games on a local port through the ARC-AGI-3 agent API. Its instrumented game files also return a transition record of each visible change, which the agent does not see. The official online server returns no such record, so the GT is built with this server ([`pipeline/gt/REGENERATE.md`](pipeline/gt/REGENERATE.md)). Running agents, building GT and evaluating your own runs need it; the aggregation does not.

### Run an agent (RQ1)
`run_rq1.py` takes `--model` (`gemma`, `qwen27b`, `qwen38max` or `opus5`) and `--replicate` (the original trial, 1 to 5). `gemma` and `qwen27b` are self-hosted (set `OPENAI_BASE_URL`). See [`pipeline/harness/README.md`](pipeline/harness/README.md).

Gemma4 31B and Qwen3.8-27B ran on NVIDIA RTX PRO 6000 GPUs. Each of these two models runs on a single GPU.
The other four models (Qwen3.8-Max, Opus5, GPT-5.6 Sol and GLM-5.2) are accessed through APIs. Running them requires no local GPU.
The aggregation commands in [Reproduce the Paper's Numbers](#reproduce-the-papers-numbers) require only a CPU.

### Score with the judges (RQ1)
```bash
python pipeline/judging/score_rq1.py --game ar25 --out work/ar25 --phase smoke
python pipeline/judging/score_rq1.py --game ar25 --out work/ar25 --phase all
```
`smoke` scores one observation per model as a first check; `all` scores the rest.

### Resume runs and score the first reports (RQ2)

The Target+Change arm gets one message that describes the change; the None arm gets none. Each arm has ten resumed runs of 15 actions.

Target-only identifies the target object by its size and position without describing the change. It is available for Qwen3.8-Max.

```bash
python experiments/rq2/continuation/make_campaign.py --source-root logs/rq1 --out work/rq2_continuation --prepare-only
python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase smoke
python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase all
python experiments/rq2/judging/tables.py --scores work/rq2_judging --compare
```
For Target-only, pass `--arm target_only` to `make_campaign.py`; it reads `conditions_target_only.json`. Use a separate `--out` for each message condition.

Replace `--prepare-only` with `--run` to run the continuations. `score_rq2.py` scores the saved first reports after resumption of the 1,000 runs; `--reports` takes a CSV of other reports with the same columns. See [`experiments/rq2/README.md`](experiments/rq2/README.md).

## Evaluate Your Own Agent

Steps 2 to 5 of the Quick Start apply to any run of the 20 games made with this harness. The judges score the Reasoning Logs, not the model's reasoning tokens. Each run ID must start with the game ID. One manifest lists the runs of all games, with paths relative to it and `model` set to your agent's name. Score each game with its own `--out` folder. `work/my_outputs/primary_summary.csv` gives the main rates, for example `full`, the fully correct rate. They cover the game–mechanic pairs of Figure 2 that occur in your runs. `work/my_outputs/run_scores.csv` gives the counts of each run.

## How the Scores Are Computed

RQ1 rates first pool the GT events of each model, game and game mechanic. They then average with equal weights over game mechanics, and then over games (`agg()` in [`rq1_statistics.py`](experiments/rq1/aggregate/rq1_statistics.py)). The main RQ1 results use the 50 game–mechanic pairs that all four models encounter. RQ2 rates pool the 200 resumed runs of each model and arm ([`aggregate_rq2.py`](experiments/rq2/aggregate/aggregate_rq2.py)).

## Reproduce the Paper's Numbers

### Run the aggregation
These commands compute the table and figure data listed below from `logs/` and `results/`. They make no model or network calls. The shared-item human-validation commands regenerate `results/human_validation/`; the other commands write to `work/`. Install the packages in the first two lines of the Quick Start, plus matplotlib for the human-validation figures (`pip install matplotlib`).

<details>
<summary>Run the aggregation and verify the results</summary>

```bash
# RQ1 (Tables 1, 38, 39, 43 to 48, 51, 52; Figures 2, 20, 21, 25 to 35)
python experiments/rq1/aggregate/build_records.py
python experiments/rq1/aggregate/rq1_statistics.py
python experiments/rq1/aggregate/list_unscored.py
# RQ2 (Tables 2, 53 to 55, 56 to 60; Figure 3; Qwen3.8-Max three-condition results; attainment_baseline_error_points.csv; attainment_by_selection_error.csv; nontarget_changes_after_message.csv)
python experiments/rq2/catalog/build_table52.py
python experiments/rq2/selection/select_targets.py
python experiments/rq2/judgments/flatten_judgments.py
python experiments/rq2/aggregate/extract_run_outcomes.py
python experiments/rq2/aggregate/aggregate_rq2.py
# Human validation (Tables 40, 41; Figures 22 and 23)
python experiments/human_validation/analysis/human_statistics.py
# Shared-item human validation (Table 42; Figure 24)
python experiments/human_validation/analysis/agreement_abc.py
python experiments/human_validation/analysis/alignment_analysis.py
python experiments/human_validation/analysis/plot_alignment.py
# Exploratory comparisons (Tables 61 to 63; Figure 38)
python experiments/exploratory/extract_run_outcomes.py
python experiments/exploratory/flatten_judgments.py
python experiments/exploratory/aggregate_exploratory.py
```
Each output equals the file with the same path in `results/`, or in `experiments/` for `selected_conditions.csv`. Check the `work/` outputs immediately after the aggregation block above, before running the explain commands below:
```bash
(cd work && find . -type f | while read f; do cmp -s "$f" "../results/$f" || cmp -s "$f" "../experiments/$f" || echo "differs: $f"; done)
```

</details>

<details>
<summary>Table and figure outputs</summary>

| Paper | Output (relative to `work/` or `results/`) |
|---|---|
| Table 1 | `rq1/aggregate/outputs/change_type_rates.csv` |
| Table 2 | `rq2/aggregate/out/table2.csv` |
| Figure 2 (left) | `rq1/aggregate/outputs/figure2_left_sol_percent.csv` |
| Figure 3 | `rq2/aggregate/out/figure3_points.csv` |
| Agreement of the judges | `rq1/aggregate/outputs/judge_agreement.json` |
| Agreement with the human labels (Tables 40, 41) | `human_validation/analysis/out/statistics.json` |
| Table 42 | `human_validation/alignment/pairs.csv` |
| Figure 24 | `human_validation/alignment/fig_alignment.pdf` |
| Table 5 | `rq1/examples/table5_denied_changes.csv` |
| Table 39 | `rq1/aggregate/outputs/primary_summary.csv` |
| Table 43 | `rq1/aggregate/outputs/event_levels.csv` |
| Table 44 | `rq1/aggregate/outputs/analysis_set.csv` |
| Table 45 | `rq1/aggregate/outputs/claim_classification.csv` |
| Table 46 | `rq1/aggregate/outputs/event_counts.csv` |
| Table 47 | `rq1/aggregate/outputs/primary_summary.csv` |
| Table 48 | `rq1/aggregate/outputs/change_type_rates.csv` |
| Table 49 | `rq1/examples/figure2_examples.csv` |
| Table 50 | `experiments/rq1/scope/rq1_scope_pairs.csv` (definition) |
| Table 51 | `rq1/aggregate/outputs/hedge_events.csv` |
| Table 52 | `rq1/aggregate/outputs/hedge_claims.csv` |
| Table 53 | `rq2/catalog/table52_eligible_pairs.csv` |
| Table 54 | `rq2/aggregate/out/table53a_target_reports.csv`, `rq2/aggregate/out/table53b_attainment.csv` |
| Table 55 | `rq2/aggregate/out/table54_directions.csv` |
| Table 56 | `rq2/aggregate/out/table55_selected_mechanics.csv` |
| Table 57 | `rq2/aggregate/out/table56_qwen38max.csv` |
| Table 58 | `rq2/aggregate/out/table57_opus5.csv` |
| Table 59 | `rq2/aggregate/out/table58_claims.csv` |
| Table 60 | `rq2/aggregate/out/table59_attaining_runs.csv` |
| Table 61 | `exploratory/out/table60_targets.csv` |
| Table 62 | `exploratory/out/continuation_correctness.csv` |
| Table 63 | `exploratory/out/first_attainment_ls20.csv` |
| Figure 20 | `rq1/aggregate/outputs/judge_scatter.csv` |
| Figure 21 | `rq1/aggregate/outputs/aggregation_sensitivity.csv` |
| Figure 22 | `human_validation/analysis/out/statistics.json`, `human_validation/analysis/out/per_game.csv` |
| Figure 23 | `human_validation/analysis/out/statistics.json`, `human_validation/analysis/out/per_game.csv` |
| Figure 25 | `rq1/aggregate/outputs/game_mechanic_scores.csv` |
| Figure 26 | `rq1/aggregate/outputs/game_mechanic_scores.csv` |
| Figure 27 | `rq1/aggregate/outputs/game_mechanic_scores.csv` |
| Figure 28 | `rq1/aggregate/outputs/game_mechanic_scores.csv` |
| Figure 29 | `rq1/aggregate/outputs/game_mechanic_scores.csv` |
| Figure 30 | `rq1/aggregate/outputs/unsupported_claim_turn_rates.csv` |
| Figure 31 | `rq1/aggregate/outputs/unsupported_claim_turn_rates.csv` |
| Figure 32 | `rq1/aggregate/outputs/unsupported_claim_turn_rates.csv` |
| Figure 33 | `rq1/aggregate/outputs/unsupported_claim_turn_rates.csv` |
| Figure 34 | `rq1/aggregate/outputs/unsupported_claim_turn_rates.csv` |
| Figure 35 | `rq1/aggregate/outputs/selective_summary.csv` |
| Figure 36 | `exploratory/out/table60_targets.csv` |
| Figure 37 | `experiments/rq2/continuation/conditions.json` (definition), `experiments/exploratory/conditions.csv` (definition) |
| Figure 38 | `exploratory/out/attainment.csv` |

</details>

Qwen3.8-Max three-condition results are in `rq2/aggregate/out/qwen38max_three_conditions.csv`, `qwen38max_pairwise_inference.json` and `qwen38max_points_target_{only,change}.csv`.

For the explain condition comparison, run `bash experiments/explain/check_package.sh` and `bash experiments/explain/aggregate.sh` (see [`experiments/explain/README.md`](experiments/explain/README.md)).

## Acknowledgments

We thank Chihiro Arata and Kazuki Tachikawa of Third Intelligence, Inc. for their help setting up the inference servers used in our experiments.

## License

See [`LICENSE`](LICENSE). The code is under the MIT License. The data and model outputs are under CC BY 4.0. The game files and screens are under the MIT License of the ARC Prize Foundation. The official ARC-AGI-3 agent implementation in `pipeline/harness/` is under its own MIT License.

## Citation

If you use the code or data in this repository, please cite our paper.

```bibtex
@article{nakamura2026diagnosing,
  title   = {{THIRD-ARC}: Diagnosing Perceptual Bottlenecks of {LLM} Agents in Interactive Games with Unknown Rules},
  author  = {Nakamura, Jin and Takahashi, Naoki and Sawada, Yoshihide and
             Uchiyama, Fumiya and Takashiro, Shota and Koyama, Masanori and
             Hayashi, Kohei},
  journal = {arXiv preprint arXiv:2612.30616},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.30616}
}
```
