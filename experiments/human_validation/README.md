# human_validation

`human_validation/` contains the code of the blinded human validation of the judges' event labels (Section 4.2, Appendix F.3). The sampling frame and sample (`results/human_validation/sampling/`), the labels (`results/human_validation/labels/`) and the saved analysis outputs are in `results/human_validation/`. Output locations depend on the script, as listed below.

Terms are defined in [experiments/FORMATS.md](../FORMATS.md#terms).

Evaluator A, who did not write the evaluation rules, labeled 200 GT events (10 per game) without seeing the judges' labels or the model names. For each item, evaluator A read all GT lines of the observation, the GT event and the Reasoning Log, and assigned `reported`, `entity` and `content` ([fields](../../pipeline/judging/README.md)) under the evaluation rules.

- `results/human_validation/sampling/sampling_frame.tsv.gz` lists the 22,379 GT events from which the 200 items were drawn, each with its game mechanic. `results/human_validation/sampling/sampling_manifest.tsv` lists them.
- `results/human_validation/labels/joined_rater_A_rq1.json` contains the human labels of each item, with its GT, Reasoning Log and both judges' labels.
- `analysis/human_statistics.py` writes agreement, chance-corrected κ and bootstrap intervals (Tables 40 and 41; Figures 22 and 23) to `work/human_validation/analysis/out/` (saved in `results/human_validation/analysis/out/`).

Two additional evaluators, B and C, each labeled 50 shared RQ1 items and 50 shared RQ2 items. The RQ1 subset is shared with A, while the RQ2 subset is shared by B and C. The five label files therefore contain 400 human labels in total: A's 200 RQ1 labels plus 100 labels each from B and C. The shared-item comparisons (Table 42 and Figure 24) are separate from A's full 200-item analysis.

- `results/human_validation/labels/joined_rater_{B,C}_rq{1,2}.json` contains the additional labels.
- `analysis/agreement_abc.py` writes the pairwise agreement tables, including Table 42, to `results/human_validation/` by default (`--out` overrides the destination).
- `analysis/alignment_analysis.py` writes the matched-item analyses to `results/human_validation/alignment/` by default (`--out` overrides the destination). `analysis/plot_alignment.py` reads that directory and writes `fig_alignment.pdf` and `fig_alignment.png` there (Figure 24).
- `analysis/plot_abc.py` reads the agreement tables and writes the alternative `fig_human_abc.pdf` and `fig_human_abc.png` display to `results/human_validation/` by default (`--out` overrides the destination).
