# Human and judge agreement

`alignment.json` contains the agreement results, also provided in the following files:

- `pairs.csv`: pairwise agreement and Cohen κ.
- `groups.csv`: mean agreement across rater pairs.
- `differences.csv`: differences between judge–human and human–human agreement.
- `panels.csv`: human and judge panel agreement.
- `consensus.csv`: agreement with human consensus.
- `by_game.csv`: agreement by game.
- `fig_alignment.pdf` / `.png`: shared-item agreement and differences.

Run from the repository root (Python with numpy and matplotlib):

```bash
python3 experiments/human_validation/analysis/alignment_analysis.py
python3 experiments/human_validation/analysis/plot_alignment.py
```
