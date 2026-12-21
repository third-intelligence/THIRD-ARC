# Scoring the first resumed report (RQ2)

`score_rq2.py` scores the first resumed report of each RQ2 continuation against its target event with both judges (settings of Table 13).

Terms are defined in [experiments/FORMATS.md](../../FORMATS.md#terms).

`pipeline/judging/judge_adapter.py` builds each request as for RQ1. On the ten games with a codebook mapping, `score_rq2.py` appends the output JSON schema to the Sol request after `SCHEMA_NOTE`. A judgment is accepted when it passes the output check of `judge_adapter.py` and contains the target event.

## Scoring

To score all continuations and build the RQ2 tables, run:
```bash
pip install -r pipeline/env/requirements.txt
export OPENROUTER_API_KEY=<key>
python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase plan
python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase smoke
python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase all
python experiments/rq2/judging/tables.py --scores work/rq2_judging
```
- `plan` writes the job list, `smoke` scores the first planned continuation of each model, and `all` scores every planned continuation with both judges.
- `--models`, `--games`, `--arms`, `--runs` (run keys such as `opus5_ar25_none_r01`) and `--judges` restrict the plan.
- `--workers` sets the number of parallel requests (24 by default).
- Judgments go to `work/rq2_judging/judgments/` in the layout of `results/rq2/judgments/`.
- `tables.py` writes Table 2, Tables 54, 55 and 56 to 60, the data of Figure 3 and the Qwen3.8-Max three-condition results. `--compare` lists the outputs that differ from those of the saved judgments (`results/rq2/`).
