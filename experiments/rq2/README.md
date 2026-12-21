# rq2

`rq2/` contains the code of the target selection, intervention messages, continuations, judging and aggregation of the 40 RQ2 conditions (Section 4.3, Appendices I.1 and I.2), with the tables that the code reads. The judgments, the inputs of the selection and aggregation, and the outputs are in `results/rq2/`; the scripts read them from there and write to `work/rq2/`.

Terms are defined in [experiments/FORMATS.md](../FORMATS.md#terms).

The conditions pair Qwen3.8-Max and Opus5 with the 20 games (1,000 continuations). Qwen3.8-Max has None, Target-only and Target+Change; Opus5 has None and Target+Change. The arms are compared on the scores of the first resumed report and on level attainment. Files here name a continuation by its run key `<model>_<game>_<arm>_r<NN>`, where `NN` is the replicate. `results/rq2/aggregate/inputs/rq2_runs.csv` maps run keys to run IDs. For column names such as `cue` and `seed`, see [FORMATS](../FORMATS.md#column-names-and-the-words-of-the-paper).

## Target selection

`catalog/build_table52.py` builds the 78 eligible game–mechanic pairs of Table 53 from `catalog/rq1_scope_pairs_with_rq2_eligibility.csv`: the RQ1 evaluation scope without the resource and counter displays.

`selection/select_targets.py` applies the common rule to the Sol RQ1 event judgments in `results/rq2/selection/inputs/`. For each model and game, it picks the game mechanic with the lowest mean fully correct event rate under GPT-5.6 Sol (primary judge), and then the earliest observation at which a GT event of that mechanic was unreported or misreported. It writes the 40 conditions to `selected_conditions.csv` (Tables 56 to 58) and the mean rate and rank of every encountered eligible game mechanic to `work/rq2/selection/mechanic_means.csv` (saved in `results/rq2/selection/mechanic_means.csv`).

## Intervention messages (`messages/`)

`make_messages.py --arm target_only` uses the `cue` text in `conditions_target_only.json` unchanged. For Target+Change, `make_messages.py` fills a fixed template (`TEMPLATE_OF`) with values from the GT line of each target event (function g of Section 3.4). `frame_values.json` contains the grid values that two templates read from the saved frames.

## Continuations (`continuation/`)

`make_campaign.py` and `campaign.py` restore an RQ1 run at its checkpoint and play 15 actions in each arm. The agent code is in `harness/`. For Opus5, when no recognized action is obtained, ACTION5 is used and the continuation proceeds through all 15 actions.

- `checkpoints.csv` lists the 40 checkpoints.
- `conditions.json` gives the set-up of each condition: condition ID (`case`, `<game>_<model>_s<k>_step<n>`, as taken by `make_campaign.py --cases`), source run (`source_cell`) and intervention message (`cue`).
- `conditions_target_only.json` has the same fields for the 20 Qwen3.8-Max conditions, with the Target-only text in `cue`. Select it with `make_campaign.py --arm target_only`; use a separate output directory. `make_messages.py --arm target_only --compare` checks these messages against the run archives.

## Judgments (`results/rq2/judgments/`)

- `results/rq2/judgments/first_resumed_reports.csv` contains the 1,000 first resumed reports.
- `results/rq2/judgments/raw/<model>/<game>/<arm>/rNN.{Sol,GLM}.json` contain their 2,000 judgments by Sol and GLM-5.2 (second judge).
- `results/rq2/judgments/run_judgments.csv` indexes them by run key and run ID (`source_run_id`).
- `judgments/flatten_judgments.py` writes the target-event, event and claim tables.

`judging/score_rq2.py` scores first resumed reports with both judges, and `judging/tables.py` builds the RQ2 tables from its output ([commands](judging/USAGE.md)).

## Aggregation (`aggregate/`)

`aggregate_rq2.py` writes Table 2, Tables 54, 55 and 56 to 60, the data of Figure 3 and the attainment tests to `work/rq2/aggregate/out/` (saved in `results/rq2/aggregate/out/`). It reads the flattened judgments and the level attainment (`run_outcomes.csv`) written by the two scripts before it. `table56_qwen38max.csv` and `table57_opus5.csv` list None → Target+Change. `qwen38max_three_conditions.csv` lists None / Target-only / Target+Change in each outcome cell; `qwen38max_pairwise_inference.json` gives the nine pairwise tests, and `qwen38max_points_target_{only,change}.csv` gives the Qwen3.8-Max comparison points. The claim counts of Table 59 include claims on every game mechanic that the judge evaluated.

- `attainment_baseline_error_points.csv`
- `attainment_by_selection_error.csv`
- `nontarget_changes_after_message.csv`

`extract_run_outcomes.py` computes `run_outcomes.csv` (saved in `results/rq2/aggregate/inputs/`) from the `steps.jsonl` of each continuation in `logs/rq2/` (Section 3.4, Appendix I.5). It finds the continuations through `results/rq2/aggregate/inputs/rq2_runs.csv`.

`flatten_judgments.py` applies the [reported-event evidence rule](../FORMATS.md#scoring) to classify claims for aggregation.
