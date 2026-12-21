# Results

The GT, the judge inputs, the judgments and the aggregation outputs of the paper, in the folder layout of
[`experiments/`](../experiments/README.md). The code that reads them is described in the [top-level README](../README.md);
the terms and file formats are defined in [`experiments/FORMATS.md`](../experiments/FORMATS.md).

## Contents

```
├── rq1/inputs/<run_id>/            <- GT (gt.jsonl) and judge input (predictions.json) of each RQ1 run
├── rq1/judgments/<run_id>/         <- judgments of both judges (sol.json, glm.json)
├── explain/inputs/<run_id>/        <- GT and judge input of each explain run
├── explain/judgments/<run_id>/     <- judgments of the explain runs
├── rq1/aggregate/                  <- derived tables and outputs of RQ1 (Table 1, Figure 2, App. E to H)
├── rq1/examples/                   <- sources of the examples of Table 5 and Figure 2
├── rq2/catalog/, rq2/selection/    <- eligible pairs and target selection of RQ2 (App. I.1)
├── rq2/judgments/                  <- judgments of the first report after resumption, and flat tables
├── rq2/aggregate/                  <- run list, level attainment and outputs of RQ2 (Table 2, Figure 3, App. I.2)
├── human_validation/               <- sample, human labels and agreement with the judges (App. F.3)
├── exploratory/                    <- run list, judgment tables, GT of the continuations, outputs (App. I.3 to I.9, J)
└── exploratory/judging/<comparison>/<arm>/ <- judge outputs of the exploratory comparisons
```
