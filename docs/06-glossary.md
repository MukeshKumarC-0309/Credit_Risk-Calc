# 06. Glossary (plain language)

**Default:** the customer misses their payment. Here, it means not paying next month. This is what we predict.

**Feature:** one detail about a customer (credit limit, age, repayment history) that the model reads.

**Target:** the thing we predict. Here, 1 if the customer defaulted, 0 if not.

**Train / test split:** hide part of the data from the model while it learns, then check how well it does on the hidden part.

**Validation slice:** a piece of the training data set aside for tuning and for choosing cutoffs, so the test set stays untouched.

**Class imbalance:** far more customers do not default than do. In the UCI data about 22% default.

**Accuracy trap:** if 78% of customers do not default, a model that says "nobody defaults" scores 78% accuracy and is useless. That is why we use AUC.

**AUC:** if I pick one customer who defaulted and one who did not, how often does the model give the defaulter the higher risk score? 0.5 is a coin flip, 1.0 is perfect.

**Calibration:** whether the numbers mean what they say. If the model says "20% risk" for a group, about 20% of them should actually default.

**Approval rate:** the share of applicants a lender says yes to. Approving only the safest customers lowers the default rate among those approved, but turns away many good customers too.

**Threshold / cutoff:** the risk score above which the model flags a customer as likely to default.

**False positive:** flagged as likely to default, but did not. A good customer wrongly turned away.

**Miss (false negative):** not flagged, but defaulted. A bad outcome the model failed to catch.

**Group-error check:** comparing flag rates, false positives and misses across groups, such as by age band. It shows whether errors fall unevenly. It does not prove why.

**Proxy:** a column that stands in for a sensitive one. Even without `SEX` in the model, other columns can carry some of the same information.

**Logistic Regression:** gives each feature a weight, adds them up, and turns the total into a probability. You can read the weights to see why someone scored as risky.

**XGBoost:** builds many small decision trees, each correcting the mistakes of the last. Usually more accurate than Logistic Regression, but harder to explain.

**LightGBM:** another tree-boosting library, close to XGBoost in how it works and how it is used.

**Feature importance:** a score for how much the model leaned on each feature. It is not cause and effect.

**Hyperparameter tuning (grid search):** trying several settings of a model (for example tree depth) and keeping the best one. It must be scored on training-data cross-validation, never on the test set.

**Overfitting:** the model memorizes the training data and does badly on new data.

**Leakage:** information from the test set sneaking into training, which makes results look better than they are.

**Baseline:** the simple thing you must beat, such as "predict no default for everyone".
