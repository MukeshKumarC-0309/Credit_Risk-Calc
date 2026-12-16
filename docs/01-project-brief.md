# 01. Project brief

## Title

**Past Due: Predicting Loan Default, and Who the Model Gets Wrong**

## Abstract (short, for seniors)

Project based on credit-risk scoring, using the UCI Credit Card Default dataset (30,000 customers) and machine learning models like Logistic Regression and XGBoost to predict which customers are likely to miss their next loan repayment. We will compare the two models using AUC, check how reliable the predicted risk scores are, and show how the default rate changes as a lender approves more or fewer applicants.

## Abstract (2 lines)

Project based on credit-risk scoring, using the UCI Credit Card Default dataset (30,000 customers) and models like Logistic Regression and XGBoost to predict which customers are likely to miss their next repayment and compare how well each model scores risk.

## Abstract (full)

We build a model that looks at a customer's details and gives a score for how likely they are to miss their next repayment. We compare Logistic Regression, which is simple and explainable, with XGBoost, which is more powerful, and judge them on AUC because accuracy misleads when defaults are rare. Beyond the comparison, we check how reliable the predicted risk scores are, show how the default rate changes as a lender approves more or fewer applicants, and test whether error rates differ across customer groups.

## In plain words

The model reads a customer's details (credit limit, age, six months of repayment history, bill amounts, payments) and outputs a risk score, for example "30% chance of missing next month's payment". It learns from 30,000 past customers whose outcomes are known. We test it on customers it has not seen.

The comparison of two models is the core. The upgrades are what separate this from a plain classifier: are the scores trustworthy, what would a lender actually do with them, and who does the model get wrong?

## Deliverables

**Core**
- Reproducible script or notebook, results table, one chart
- README section in plain language

**Upgrades**
- A: calibration chart (predicted vs actual default rate per risk bin)
- B: approval-vs-default table
- C: group-error table by sex, education, marital status and age band, with group sizes
- D: short notes on what drives the scores
- E (optional): LightGBM as a third model and cross-validated grid search, shown as extra rows in the comparison table

## Success criteria

- Core finished by the end of day 6 (checkpoint)
- Anyone can clone the repo and rerun it from the README
- Every number in the README comes from code, and the limits are stated

## Non-goals

- No live or real-time system, dashboards or apps
- No second dataset and no time-based test (UCI has no dates)
- No claim that results transfer to real banks or to India
- No tuning for leaderboard-style scores

## Risks

| Risk | Why it matters | What we do |
|---|---|---|
| A plain default classifier is a very common project | Looks like every other student project | The upgrades are the contribution; do them carefully rather than adding more models |
| Group-error check is easy to overclaim | Small groups give noisy numbers, and a gap is not proof of a cause | Show group sizes, flag small groups, call it an audit |
| Not Indian data, and old | A senior may ask why | We found no open loan-level Indian credit dataset; frame it as method |
| Sensitive features | UCI has sex, education and marital status | `SEX` is excluded from the model but audited; log any change |
| Partner availability is low | Work can stall on one person | Partner tasks are independent and small (see `05-duo-task-split.md`) |
| Scope creep | The old plan had a second dataset | Out of scope until the core and upgrades are done |

## Open questions

- What exactly does the club require? (Ask the seniors.)
- XGBoost or scikit-learn `HistGradientBoostingClassifier`? Decide on day 0 after install. Change the wording everywhere if it changes.
- Will this go on a resume? If so, a time-based test on a dated dataset (LendingClub) is the natural v2, after day 12.
