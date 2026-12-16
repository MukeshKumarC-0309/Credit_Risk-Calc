# Past Due: Predicting Loan Default, and Who the Model Gets Wrong

We build credit-risk models that score how likely each credit card customer is to **miss next month's payment**, then check how far those scores can be trusted: how well they rank customers, whether the percentages mean what they say, what a lender would see when approving people, and whether errors fall unevenly across groups.

**Data:** UCI Default of Credit Card Clients. 30,000 customers, Taiwan, April to September 2005, of whom 22.1% defaulted.
**Models:** a "nobody defaults" baseline, Logistic Regression, XGBoost, and LightGBM (untuned and grid-tuned).
**Results page:** run the two commands below, then open `site/index.html` in a browser. It is one self-contained file, and every number on it is read from `reports/`.

> Every number in this README was produced by `scripts/run_all.py` and is copied from the files in `reports/`. Rerunning the pipeline reproduces them (seed 42).

## Quickstart (Windows, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1   # venv, packages, dataset download + checks
.\.venv\Scripts\python.exe scripts\run_all.py                         # trains all models, writes reports/ (about 1-2 minutes)
.\.venv\Scripts\python.exe scripts\build_site.py                      # builds site\index.html from reports/
start site\index.html
```

Use Python 3.10 to 3.12. If your default `python` is newer, create the venv first with `py -3.12 -m venv .venv`. Troubleshooting help is in [docs/07-windows-setup.md](docs/07-windows-setup.md).

## How it works, in plain words

1. **Split once.** 20% of customers form the **test set**, kept hidden until the end. The other 80% is split again: 19,200 customers to learn from and a 4,800-customer **validation slice**. All splits are stratified, so each part has the same 22.1% default rate.
2. **Train.** Each model learns only from the 19,200 training customers. Scaling and encoding happen inside an sklearn `Pipeline`, so no information leaks in from the other parts. XGBoost and LightGBM stop adding trees when the validation score stops improving. The grid search scores each setting with 5-fold cross-validation inside the training rows, measured by AUC.
3. **Choose without peeking.** The model used for the group audit, and its flagging cutoff, are both picked on the validation slice. The test set is only used to score models that are already finished.
4. **Score with AUC, not accuracy.** **AUC** is how often a model gives a random defaulter a higher risk score than a random non-defaulter: 0.5 is a coin flip, 1.0 is perfect. Accuracy misleads here, because saying "nobody defaults" is already 77.9% accurate.
5. **Leave sex out.** `SEX` is not a model input, but it is kept so the audit can check errors by it.

## Results (test set, 6,000 customers)

| Model | CV AUC | Validation AUC | **Test AUC** | Accuracy at 0.5 |
|---|---|---|---|---|
| Baseline (nobody defaults) | – | 0.500 | **0.500** | 77.9% |
| Logistic Regression | – | 0.722 | **0.709** | 81.1% |
| XGBoost | – | 0.780 | **0.781** | 81.8% |
| LightGBM | – | 0.780 | **0.778** | 81.8% |
| XGBoost (grid-tuned) | 0.785 | 0.780 | **0.781** | 81.8% |
| LightGBM (grid-tuned) | 0.785 | 0.780 | **0.782** | 82.0% |

Source: `reports/all_results.csv`; ROC chart: `reports/roc_core.png`.

- **Core.** The boosted tree models rank risk clearly better than Logistic Regression: about 0.78 test AUC against 0.71. Accuracy barely separates them (81-82% against 77.9% for the useless baseline), which is the accuracy trap.
- **Extension E.** Grid search changed test AUC by less than 0.004 in either direction. The winning settings sit at the edge of the small grid (lowest learning rate, fewest trees). The untuned models with early stopping were already close to as good as these models get on this data.
- **A. Calibration** (`reports/calibration.csv`, `calibration.png`). XGBoost and LightGBM scores can roughly be taken at face value. The average gap between predicted and actual default rate across the 10 risk bins is 1.5 and 1.3 points. Logistic Regression is off by 5.1 points on average. Its "safest" tenth is predicted at 4.1% risk, but 11.8% of them defaulted.
- **B. Approval vs default** (`reports/approval_table.csv`). Approving the safest 50% leaves a 9.1% default rate with XGBoost, against 13.4% with Logistic Regression. Approving everyone gives 22.1%. At 80% approval the models are closer: 13.5%, 13.7% and 14.4%.
- **C. Group-error audit** (`reports/group_errors.csv`). This uses XGBoost, which had the highest validation AUC. The cutoff was set on validation data to flag 22.1% of customers. Some of the gaps:

  | Group | False-positive rate | Actual default rate |
  |---|---|---|
  | Men | 15.0% | 23.4% |
  | Women | 11.9% | 21.3% |
  | Age 50+ | 17.4% | – |
  | Age 30-39 | 11.6% | – |

  The miss rate is highest for graduate-school customers, at 50.4%. The education "others" group (82 test customers) and the marital "others" group (75) are too small to read. **This is an audit, not proof of fairness or unfairness, and it does not explain the gaps.**
- **D. What drives the scores** (`reports/explanation_notes.md`, `explanations.png`). Both models lean hardest on **September repayment status**. For XGBoost the six repayment-status columns take 75% of the total gain, with September and August alone at 58%. In Logistic Regression one more standard deviation of September lateness roughly doubles the odds of default (×1.99). Its single largest coefficient is the small education "others" group, which is uncertain. Importance is not cause and effect.

## Project structure

```
IEEE-MLProj/
├── README.md                  this file
├── requirements.txt           package lower bounds
├── requirements.lock.txt      exact versions used (pip freeze)
├── docs/
│   ├── 01-project-brief.md    goal, scope, deliverables
│   ├── 02-data-guide.md       dataset, columns, pitfalls
│   ├── 03-experiment-protocol.md   rules, metrics, decision log
│   ├── 04-roadmap.md, roadmap.html  plan and cut order
│   ├── 05-duo-task-split.md   who does what
│   ├── 06-glossary.md         plain-language definitions
│   └── 07-windows-setup.md    setup help
├── scripts/
│   ├── setup_windows.ps1      one-step setup (venv, install, download)
│   ├── download_data.py       downloads and verifies the UCI file
│   ├── run_all.py             the whole pipeline: core, Extension E, Upgrades A-D
│   ├── build_site.py          builds site/index.html from reports/
│   └── site_template.html     layout of the results page
├── src/
│   ├── config.py              seed, split sizes, paths
│   ├── data.py                loader (readable names, code merges) and the fixed split
│   ├── evaluate.py            the one shared metric function (AUC + accuracy lines)
│   ├── models.py              Logistic Regression, XGBoost, LightGBM, grid search
│   ├── upgrades.py            calibration, approval table, group audit, explanations
│   └── plots.py               charts
├── reports/                   every result, written by run_all.py
│   ├── core_results.csv, extension_results.csv, all_results.csv
│   ├── grid_xgboost.csv, grid_lightgbm.csv
│   ├── calibration.csv, approval_table.csv, approval_curve.csv
│   ├── group_errors.csv, lr_coefficients.csv, xgb_importance.csv
│   ├── explanation_notes.md, run_info.json
│   └── roc_core.png, calibration.png, explanations.png
├── site/index.html            the results web page (generated)
├── notebooks/                 exploration
└── data/                      gitignored: raw/ download, processed/ test predictions
```

## Limits

- Taiwanese credit card data from 2005. Nothing here claims how a model would do at a real bank today, or in India. This project is about the method.
- One six-month window with no per-customer dates, so we cannot test how a model ages over time.
- One random split (seed 42). Numbers would move a little with another seed.
- The data contains sex, education, marital status and age. `SEX` is excluded from the models. Other columns can still act as stand-ins for it, and the group check is an audit only.
- Undocumented education and marital codes were merged into "others" (logged in [docs/03-experiment-protocol.md](docs/03-experiment-protocol.md)). Those groups are small.

## Data and credit

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. License CC BY 4.0. Original study: Yeh and Lien (2009), *Expert Systems with Applications* 36(2), 2473-2480. Raw data is not stored in this repo; run the download script.
