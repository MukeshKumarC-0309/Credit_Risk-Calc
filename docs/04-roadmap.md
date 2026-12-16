# 04. Roadmap (15 working days, plus Day 0)

If Day 0 is Tuesday 8 December 2026, Day 15 is Wednesday 23 December. Shift all dates if you start later. Days 13-15 are **buffer and travel: nothing is planned there.**

| Day | Part | Work | Output |
|---|---|---|---|
| 0 | Setup | Run `scripts/setup_windows.ps1` (venv, install, download; see `07-windows-setup.md`), back up the data. Decide XGBoost vs fallback | Dataset verified |
| 1 | Core | Load UCI, explore (class balance, distributions, value codes), baseline | Baseline AUC and accuracy |
| 2 | Core | Logistic Regression in a Pipeline | AUC |
| 3 | Core | Clean up loader and evaluation code in `src/` | Shared `data.py` and `evaluate.py` |
| 4 | Core | XGBoost (or HistGradientBoosting) with early stopping | AUC |
| 5 | Core | Comparison table and chart | `reports/core_results.csv` |
| 6 | Core | Core README section. **CHECKPOINT** | Core done, or extension and upgrades cut |
| 7 | Extension E | LightGBM, then grid search on training-data CV (AUC) | `reports/extension_results.csv` |
| 8 | Upgrade A | Calibration for the models | `reports/calibration.csv` and chart |
| 9 | Upgrade B | Approval vs default table | `reports/approval_table.csv` |
| 10 | Upgrade C | Group-error check | `reports/group_errors.csv` |
| 11 | Upgrade D + write-up | Coefficient and importance notes; failure analysis; start README: what was done, results from `reports/`, limits | Draft README |
| 12 | Write-up | Polish, rerun from a clean clone | Reproducible repo |
| 13-15 | Buffer | Nothing planned | Travel, slack, fixes |

## Checkpoint rule (end of day 6)

- **Core done:** continue to Extension E and the upgrades as planned.
- **Core not done:** drop work from the cut order below, tell the seniors, and change the abstract so it matches what you deliver.

## What to cut, in this order, if time runs short

1. Extension E (LightGBM and grid search)
2. Group-error check (Upgrade C)
3. XGBoost feature importance (keep the Logistic Regression coefficients)
4. Approval table (Upgrade B)
5. Calibration (Upgrade A)

The two-line abstract promises only the model comparison, so even the shortest delivery still matches it.

## Sync points (short calls, 15 minutes)

- Day 1: agree on the shared loader, evaluation function and seed
- Day 6: checkpoint decision
- Day 10: before write-up, agree what the headline is

## Possible v2 (only after day 12, only if this becomes a resume project)

- CatBoost and a properly stacked ensemble. Use out-of-fold predictions so nothing leaks, and compare against the simple models honestly.
- Time-based test on a dated dataset such as the cleaned LendingClub file (see `02-data-guide.md`): train on older loans, test on newer ones
- A fairness follow-up: what changes if sex is added back in, as an explicit audit

None of these are needed for the club version.
