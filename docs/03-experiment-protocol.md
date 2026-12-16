# 03. Experiment protocol

The rules both people follow so the numbers are comparable.

## Shared rules

- Seed 42 and paths from `src/config.py`.
- All preprocessing (scaling, encoding, filling blanks) lives inside an sklearn `Pipeline` and is fit on training data only.
- The test set is touched once per experiment. Tuning and threshold choices use a validation split or cross-validation inside the training data.
- One shared evaluation function (`src/evaluate.py`). Nobody writes their own metric code.
- Results are written to `reports/` by code. Never type a result into a doc by hand.

## Metrics, in plain terms

| Metric | What it answers | Part |
|---|---|---|
| Baseline "no one defaults" | The score to beat. Shows why accuracy is useless here | Core |
| **AUC** | If I pick one customer who defaulted and one who did not, how often does the model give the defaulter the higher risk score? 0.5 is a coin flip, 1.0 is perfect | Core |
| **Calibration** | Average predicted risk vs actual default rate per risk bin. If the model says 20% but 30% default, it is miscalibrated | A |
| **Default rate among approved** | If a lender approves the safest X% of applicants, what share of those default? | B |
| **Flag rate, false-positive rate, miss rate by group** | Does the model flag, wrongly flag or miss defaulters at different rates for different groups? | C |

## Core: baseline and two models

1. Load and print columns, shape, default rate. Confirm 30,000 rows. Check the value codes of the sensitive columns.
2. Stratified 80/20 train/test split (seed 42). Stratified keeps the default rate the same in both halves. Carve a validation slice out of the training part for tuning and thresholds.
3. Baseline: predict "no default" for everyone. Record accuracy and AUC.
4. Logistic Regression in a Pipeline (scale, then fit). Record AUC.
5. XGBoost with sensible defaults (or `HistGradientBoostingClassifier`). Early stopping on the validation slice. Record AUC.
6. Compare in one table: baseline, Logistic Regression, XGBoost. One chart: ROC curves or a bar of AUC.
7. Save to `reports/core_results.csv` and the chart.

**Checkpoint (end of day 6):** steps 1-7 are done, or upgrades are cut in the order in `04-roadmap.md`.

## Extension E: LightGBM and grid search (senior's suggestion)

Done once, after the day-6 checkpoint. It is the first thing cut if time runs short.

- Add LightGBM as a third model, with sensible defaults and early stopping on the validation slice. If it will not install, skip it and log that.
- Run a small `GridSearchCV` (or `RandomizedSearchCV`) over a handful of settings (tree depth, learning rate, number of trees) for XGBoost and LightGBM. Score on **AUC**, with cross-validation **inside the training data only**. Never choose settings by looking at test AUC, and never use accuracy as the tuning score.
- Report untuned and tuned versions as separate rows in the comparison table. A small or zero gain is a valid result: report it as it comes out.
- Optional: a weighted average of the models' predicted probabilities, with the weights chosen on the validation slice only. Report it as one more row.
- Not planned: CatBoost, and full stacking (it needs out-of-fold predictions and is easy to leak).
- Save `reports/extension_results.csv`.

## Upgrade A: calibration

- For each model, bin test customers by predicted risk (10 equal-count bins). For each bin report mean predicted risk and actual default rate.
- Plot predicted vs actual with the diagonal as the "perfect" line.
- Optional: recalibrate with `CalibratedClassifierCV` fit on training data only, and show before and after.
- Save `reports/calibration.csv` and a chart.

## Upgrade B: approval vs default

- Sort test customers by predicted risk, safest first.
- For approval rates of 50, 60, 70, 80, 90 and 100 percent, report the default rate among approved customers and the share of all defaulters that were approved.
- 100% approval equals the overall default rate, so it is the reference row.
- This is rank-based, so it needs no threshold. Save `reports/approval_table.csv`.

## Upgrade C: group-error check

- Threshold rule: on the validation slice, pick the score cutoff that flags a share of customers equal to the overall default rate. Apply that same cutoff to the test set. Do not pick it on the test set.
- Groups: sex, education, marital status, age band (for example under 30, 30-39, 40-49, 50+). `SEX` is audited even though it is not a model feature.
- For each group report: group size, actual default rate, flag rate, false-positive rate (flagged but did not default) and miss rate (defaulted but not flagged).
- Mark groups with fewer than about 200 test customers as unreliable.
- Write the result as an audit. Do not say the model "is" or "is not" fair, and do not claim a cause for any gap. Other columns can act as proxies for sex.
- Save `reports/group_errors.csv`.

## Upgrade D: explanations

- Logistic Regression: list the five largest standardized coefficients and say in plain language what each means.
- XGBoost: top feature importances (gain). Say whether the two models agree on what matters.
- Feature importance is not cause and effect. Say so in the notes.

## Failure analysis (partner task)

Pull about 30 test customers the best model got confidently wrong (high risk but did not default, or low risk but did default). Group them into patterns by hand. Notes only, no code needed.

## Decision log (append new entries at the bottom)

| Date | Decision | Why |
|---|---|---|
| 2026-12-08 | Scope narrowed to the UCI dataset only; no time-based test | UCI has no dates; a second dataset adds large scope and risk for a duo with limited time |
| 2026-12-08 | Exclude `SEX` from the model features but audit by it in Upgrade C | Using sex in a credit model is a fairness problem, and excluding it from the audit would hide any gap |
| 2026-12-08 | AUC is the primary metric | Accuracy misleads at about 22% default |
| 2026-12-08 | Group-error threshold is set on validation data to flag a share equal to the default rate | Avoids picking a threshold on the test set |
| 2026-12-08 | Cut order if time runs short is in `04-roadmap.md` | Keeps the abstract honest |
| 2026-12-08 | Add LightGBM and cross-validated grid search as Extension E after the checkpoint; no CatBoost or full stacking | A senior suggested them. LightGBM and grid search are cheap and explainable; stacking needs out-of-fold predictions and is an easy way to leak; a beginner partner must be able to explain every model |
| 2026-12-14 | Undocumented codes: merge `EDUCATION` 0, 5, 6 into 4 ("others") and `MARRIAGE` 0 into 3 ("others"). Keep the `PAY_*` codes -2 and 0 as numbers. Applied in `src/data.py` (`RECODE`); `load_uci(recode=False)` still shows the raw codes | The dataset page does not explain these codes, and they are rare. "Others" is the only documented group they fit. Keeping `PAY_*` numeric means -2, -1 and 0 still sort before "months late", so no information is thrown away. Upgrade C's education and marital-status groups therefore include these merged customers |
| 2026-12-16 | Validation slice = 20% of the training part (`VAL_SIZE` in `src/config.py`). All models learn from the remaining training rows; the slice is used only for early stopping, choosing the Upgrade C model and its cutoff. Grid search cross-validates inside the same training rows | Keeps the slice clean for choices, and keeps every model trained on identical rows so the comparison is fair |
| 2026-12-16 | Logistic Regression gets `EDUCATION` and `MARRIAGE` one-hot encoded (reference = code 1) and scaled numbers, all inside its Pipeline. Tree models get the raw columns | The codes are labels, not amounts; trees can split on raw codes directly |
| 2026-12-16 | Upgrade C audits the model with the highest validation AUC (picked by code, named in `reports/run_info.json`). Upgrades A and B use the three untuned models (Logistic Regression, XGBoost, LightGBM); grid-tuned models appear in the comparison table only | Choosing on test AUC would break the protocol; three models keep the charts readable |
| 2026-12-16 | Extension E's optional weighted average was not built | Boosted models are already close to each other; it adds a model the partner would have to explain for little expected gain |
| 2026-12-16 | Added a static results page (`site/index.html`), built by `scripts/build_site.py` from `reports/` only, at the user's request | The brief's non-goal is a live system or app; this page has no live scoring and cannot show a number the code did not produce |
