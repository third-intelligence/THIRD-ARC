# prompts

The evaluation prompts of the judges (Section 3.3, Appendix E.6). The texts sent to the agents (Appendix D.2) are in the agent code of `pipeline/harness/agents/`.

Terms are defined in [experiments/FORMATS.md](../../experiments/FORMATS.md#terms).

## Evaluation prompts (`judge/`)

The evaluation prompt is the system message of both judges. Its game-specific sections take precedence over the common judging procedure. Some clauses refer to the RQ2 arms and intervention message, because the same prompts score the first resumed reports.

For the ten games with a [codebook mapping](../../experiments/FORMATS.md#ground-truth), the user message also lists the mapping rows of the GT events.

- A file is named `<game>_<first 16 hex digits of its SHA-256>.txt`.
- `judge/rq1_prompts.csv` gives the evaluation prompt of each game for the RQ1 and RQ2 scorers.
