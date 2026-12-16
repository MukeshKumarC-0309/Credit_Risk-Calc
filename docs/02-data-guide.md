# 02. Data guide

One public dataset. Download with `python scripts/download_data.py`. Nothing in `data/` is committed.

## UCI: Default of Credit Card Clients

| Item | Detail |
|---|---|
| Rows / features | 30,000 customers, 23 features plus a default flag |
| Period | Taiwan, April-September 2005 (a single window, no per-customer dates) |
| Target | Default payment next month (1 = default, 0 = no). Roughly 22% default (6,636 of 30,000) |
| License | CC BY 4.0 (credit the source) |
| Access | `fetch_ucirepo(id=350)` from the `ucimlrepo` package. Also mirrored on OpenML, fairlearn and Hugging Face |
| Cite | Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H |
| Original study | Yeh and Lien (2009), *Expert Systems with Applications* 36(2), 2473-2480 |

**Contents:** credit limit, sex, education, marital status, age, six months of repayment status, six months of bill amounts, six months of payment amounts.

**Pitfalls**
- **Accuracy misleads.** About 78% of customers do not default, so "predict no default for everyone" scores about 78% accuracy while being useless. Use AUC.
- **Sensitive columns.** Sex, education and marital status are in the data. `SEX` is excluded from the model features but kept for the group-error audit. Log any change.
- **Check value codes.** On first load, list the distinct values of education and marital status. The documentation may not describe every code that appears; decide how to handle unexpected codes and log it.
- **Verify column names** after loading. Do not assume them (the repayment-status columns may not be numbered the way you expect).
- **No dates.** Every customer comes from the same six months, so a time split is not possible.

## Not used: LendingClub (possible v2 only)

A cleaned LendingClub file exists on Zenodo (record 11295916, CC BY 4.0) with loan issue dates, which would allow a train-on-older, test-on-newer experiment. It is out of scope for the club version: it is large, has its own pitfalls (resolved-loans-only filter), and has different columns from UCI. Revisit only after day 12 and only if this becomes a resume project.

## Download notes

- If the UCI download fails, retry later or use a mirror (OpenML, Hugging Face), then check the row count and default count.
- Keep a second copy of `data/raw/uci_default_credit.csv` somewhere outside the repo (a drive or an external disk).
