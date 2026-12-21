# rq1

`rq1/` contains the evaluation scope and the aggregation code of the 400 RQ1 runs (Section 4.2, Appendices F.1, F.2, G and H). The judge inputs (`results/rq1/inputs/`), judgments (`results/rq1/judgments/`), derived tables (`results/rq1/aggregate/derived/`), outputs (`results/rq1/aggregate/outputs/`) and examples (`results/rq1/examples/`) are in `results/rq1/`; the scripts read them from there and write to `work/rq1/`.

Terms are defined in [experiments/FORMATS.md](../FORMATS.md#terms).

## Evaluation scope (`scope/`)

`rq1_scope_pairs.csv` lists the 99 game–mechanic pairs in scope (Appendix G.2). Its flags mark the routine displays of Table 50 (`resource_counter_display`), the RQ2-eligible pairs (`rq2_candidate`) and the pairs in the RQ1 statistics (`rq1_aggregated`). SK48 `match_indicator` is judged but, as a confirmation display, has `rq1_aggregated` = 0.

`codebook_mechanics.csv` marks the codebook mechanics in scope (`rq1_scope`). GT events of 65 pairs occur in the 400 runs, and 50 of these pairs occur for all four models (Table 44).

## Judge inputs (`results/rq1/inputs/`)

`results/rq1/inputs/<run_id>/gt.jsonl` is the GT of the run, with one row per action ([fields](../../pipeline/gt/README.md)). `results/rq1/inputs/<run_id>/predictions.json` is the judge input, with one record per observation paired with GT. A record holds the Reasoning Log (`predicted_action_log`, `raw_response`) and the GT lines (`actual_action_log`) of the frame shown (`seen_frame_idx`, `seen_frame_hash`).

- An empty Reasoning Log has `judge_skip`, `mechanical_miss` and `drop_class` = `empty_output`. Its observation is not judged and enters no denominator.
- A Reasoning Log cut at the output limit has `partial_output` and `drop_class` = `partial_output`. It is judged on its visible text.

## Unscored observations

`results/rq1/aggregate/outputs/unscored_observations.csv` lists every observation that is not judged, with the first reason that applies (Appendix E.4). `aggregate/list_unscored.py` defines the reasons. Two of them, `unmatched_gt` and `request_check`, are read from `results/rq1/inputs/excluded_observations.csv`.

To rebuild the list from the logs, run:
```bash
python experiments/rq1/aggregate/list_unscored.py
```

## Judgments (`results/rq1/judgments/`)

`results/rq1/judgments/<run_id>/sol.json` and `glm.json` contain one record per judged observation. A record has `step`, `gt`, `n_gt`, `generic_report`, `gimmicks_mentioned`, `events` and `claims`.

An event has `gt_event_id`, `gimmick` ([game mechanic](../FORMATS.md#column-names-and-the-words-of-the-paper)), `reported`, `entity`, `content`, `hedge` and `evidence`. A claim has `claim`, `gimmick`, `classification` and `gt_event_id`. [`pipeline/judging/README.md`](../../pipeline/judging/README.md) explains these fields. `results/rq1/judgments/judgments_manifest.csv` lists the SHA-256 and counts of each file.

## Aggregation (`aggregate/`)

- `build_records.py` flattens the in-scope judgments into `work/rq1/aggregate/derived/` (saved in `results/rq1/aggregate/derived/`). It applies the [reported-event evidence rule](../FORMATS.md#scoring) to classify claims.
- `rq1_statistics.py` writes the statistics of Tables 1, 38, 39, 43 to 48, 51 and 52 and Figures 2, 20, 21 and 25 to 35 to `work/rq1/aggregate/outputs/` (saved in `results/rq1/aggregate/outputs/`).
- `change_types.csv` gives the type of change of each of the 65 encountered game mechanics (Tables 1 and 48).
- `mechanic_descriptions.csv` contains the illustrated guide of Appendix E.8: one row per game mechanic, with the observed change (`observed_change`), the run and the frames it is taken from, and the crop of the frames (`crop_*`).
- `assign_change_types.py` rebuilds `change_types.csv` for the encountered pairs in `results/rq1/aggregate/derived/events.csv` from `observed_change` with the keywords of Appendix G.5 and checks it row by row.

## Examples (`results/rq1/examples/`)

- `results/rq1/examples/table5_denied_changes.csv` lists the observations of Table 5 (Appendix B.3), in which a Reasoning Log describes an entity but denies its change. One row per observation, with `run_id`, `observation`, the example shown in the paper (`representative` = 1) and its change (`entity_change`). The table counts 14 observations in eight games.
- `results/rq1/examples/figure2_examples.csv` gives the source of the six examples of Figure 2 and Table 49: one row per example, with its category, `run_id`, `observation`, game mechanic and the report excerpt shown (`excerpt`, `highlight`).
