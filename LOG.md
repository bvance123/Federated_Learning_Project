# Log

Problems, failed attempts and decisions, newest at the bottom. The milestone rubric rewards documented failures.

Format: `- YYYY-MM-DD (name): what happened, what we tried, what we decided`

- 2026-10-07 (Bennett): Week 1 slipped; nothing was merged by Oct 4. Repo created with model/server code and stubs for client/data. Plan compressed: 3 seeds instead of 5; label-noise run and per-hospital mu moved to after the milestone.
- 2026-10-07 (Bennett): Model is FLamby's baseline (logistic regression, 13 -> 1). Small MLP available via `Model(hidden=...)` if needed later.
- 2026-12-06 (Bennett): Setup failure: FLamby's Fed-Heart-Disease loader calls `np.NaN`, which NumPy 2 removed, so data loading crashed on a fresh install. Fixed by changing that line to `np.nan` in the local FLamby clone (`flamby/datasets/fed_heart_disease/dataset.py`). FLamby is not in this repo, so anyone reinstalling it needs the same one-line fix.
- 2026-12-06 (Bennett): Ran Nick's 30-seed sweep (`fl.sweep`) and log-loss adaptive mu (`fl.run_personal_loss`) on Bennett's laptop. Local-only rows match JJ's `baseline_metrics.csv` exactly, so runs reproduce across machines. Results saved to `permanent_results/` (PR #7).
- 2026-12-06 (Bennett): Negative result: each hospital picking its own mu by validation loss never beat one shared mu. Validation sets are only 6 to 40 patients (Long Beach: 17, 4 healthy), and Long Beach's picks scatter over all four mu values. Adaptive mu ends at 0.01 in most seeds, so those personal models behave like local-only. The proposal's thesis is not supported; the final thesis is narrowed to the trade-off below.
- 2026-12-06 (Bennett): At Long Beach (78% sick), tightening mu raises AUROC (0.57 to 0.73) and lowers sensitivity (0.75 to 0.58); at mu = 10 vs local-only, AUROC is higher in 30/30 seeds and sensitivity lower in 26/30. Hungary (38% sick) moves the other way on sensitivity (0.75 to 0.82, higher in 22/30). Switzerland is left out of AUROC claims: every training and validation patient is sick and its test set has one healthy patient.
