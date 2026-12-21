# Logs

The logs of the agent runs of the paper. The code that reads them is described in the
[top-level README](../README.md); the terms and file formats are defined in [`experiments/FORMATS.md`](../experiments/FORMATS.md).

## Contents

```
├── rq1/<run_id>/                   <- the 400 RQ1 runs (Sec. 4.2): ledger.jsonl.gz (model calls),
│                                      recording.jsonl.gz (game states)
├── explain/<run_id>/               <- the 80 explain runs: ledger.jsonl.gz, recording.jsonl.gz
├── rq2/<run_id>/run.tar.gz         <- the 800 RQ2 continuations of Sec. 4.3 (None and Target+Change) and 200 Target-only continuations: resume.json, steps.jsonl,
│                                      responses.jsonl
└── exploratory/<run_id>/run.tar.gz <- continuations of the exploratory comparisons (App. I.3 to I.9, J)
```
