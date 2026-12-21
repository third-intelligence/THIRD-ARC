# experiments

`experiments/` contains the code of each study of the paper and the small tables that it reads. The data of each study (judge inputs, judgments, aggregation outputs) is in the folder of the same name under `results/`; the scripts read it from there and write to `work/`.

| Folder | Contents | Paper |
|---|---|---|
| [`rq1/`](rq1/README.md) | Evaluation scope, judge inputs and judgments of the 400 RQ1 runs, RQ1 aggregation | Sec. 4.2; App. F.1, F.2, G, H |
| [`explain/`](explain/README.md) | Explain condition comparison | – |
| [`rq2/`](rq2/README.md) | Target selection, intervention messages, continuations, judgments and aggregation of the 40 RQ2 conditions | Sec. 4.3; App. I.1, I.2 |
| [`exploratory/`](exploratory/README.md) | Exploratory comparisons and traces | App. I.3 to I.9, J |
| [`human_validation/`](human_validation/README.md) | Sample, human labels and agreement analysis of 200 GT events | Sec. 4.2; App. F.3 |
| [`FORMATS.md`](FORMATS.md) | Terms, identifiers and file formats | – |
