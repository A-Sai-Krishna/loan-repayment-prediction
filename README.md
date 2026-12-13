# Loan Repayment Prediction

Predicting which loans will **not** be repaid, using Python, Pandas, NumPy and scikit-learn.

**At a glance**

- 34,655 finished loans analysed (about 22% were not repaid)
- Found and removed a **data leakage** problem that inflated the score from about 0.72 to about 0.995 ROC AUC
- Final models reach about **0.72 ROC AUC**, and about 0.71 without the lender's own risk score
- Shows how changing the decision cutoff trades off missed risky loans against wrongly flagged good ones

## Problem

When a borrower does not repay, the lender loses money. Using historical loan data, this project
predicts from the loan terms and the borrower's profile whether a loan will be repaid, and examines
what a model like this can and cannot do.

## Dataset

- **File:** `loans50k.csv`, 50,000 loans and 32 columns (loan amount, term, interest rate, grade,
  income, debt-to-income ratio, credit history, state and more). It looks like LendingClub-style data.
- **Not included in this repository.** Place your copy at `data/raw/loans50k.csv`.
- **Target:** `not_repaid` (1 = Charged Off or Default, 0 = Fully Paid).
- **Only finished loans are used.** Loans that are still *Current*, *Late* or *In Grace Period* have
  no final outcome yet, so they are excluded. That leaves 34,655 loans, of which **21.9%** were not repaid.

## Project structure

```
loan-repayment-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/raw/               # put loans50k.csv here (not tracked by Git)
├── notebooks/
│   └── project_walkthrough.ipynb   # step-by-step walkthrough with explanations
├── src/
│   └── train.py            # full pipeline as a script
└── images/                 # charts and metrics.csv created by train.py
```

## Approach

1. **Define the target.** Keep finished loans only and label them repaid (0) or not repaid (1).
2. **Explore.** Compare the share of loans not repaid across grades, terms and other features.
3. **Clean the data.** Convert `term` ("36 months") and `length` ("10+ years") to numbers, fill missing
   numeric values with the median and missing categories with the most frequent value, scale numeric
   features and one-hot encode categories.
4. **Remove data leakage.** `totalPaid` (the money paid back over the loan's life) is only known after
   the outcome, so it is removed. Including it gave an unrealistic ROC AUC of about 0.995. `loanID`
   (an identifier) and `employment` (about 20,000 different values) are also dropped.
5. **Split.** Stratified 80/20 train/test split, so both parts have the same share of not-repaid loans.
   The preprocessing is learned from the training data only.
6. **Model.** Logistic regression (a simple baseline) and gradient boosting.
7. **Evaluate.** ROC AUC, precision and recall, confusion matrix, different decision cutoffs and
   permutation feature importance.

## Results

| Model | ROC AUC (all features) | ROC AUC (without grade, rate, payment) |
|-------|-----------------------|----------------------------------------|
| Logistic regression | 0.720 | 0.708 |
| Gradient boosting | 0.718 | 0.708 |

`grade`, `rate` and `payment` come from the lender's own risk assessment. Removing them lowers the
score only slightly, so the borrower's own profile carries real signal. A simple model using grade alone
reaches about 0.69, so the extra features add some value beyond it.

**At the default cutoff (0.5), for loans that were not repaid** (test set: 1,516 not repaid out of 6,931 loans):

| Model | Features | Precision | Recall | Caught | Missed |
|-------|----------|-----------|--------|--------|--------|
| Logistic regression | all | 0.56 | 0.13 | 194 | 1,322 |
| Gradient boosting | all | 0.62 | 0.12 | 189 | 1,327 |
| Logistic regression | without grade, rate, payment | 0.58 | 0.11 | 172 | 1,344 |
| Gradient boosting | without grade, rate, payment | 0.58 | 0.12 | 188 | 1,328 |

![Share of loans not repaid by grade](images/not_repaid_by_grade.png)

The share of loans not repaid rises steadily from about 6.7% for grade A to about 55.1% for grade G.

![ROC curve](images/roc_curve.png)

![Feature importance](images/feature_importance.png)

With all features, the strongest predictors are the interest rate (`rate`) and the loan term, followed by
the number of recently opened accounts (`accOpen24`) and the debt-to-income ratio (`debtIncRat`).
Without the lender's score (`grade`, `rate`, `payment`), the loan term becomes the strongest predictor,
followed by `accOpen24` and `debtIncRat`.

### The cutoff matters

At the default cutoff of 0.5, the models are very cautious: they flag few loans, so they miss most of the
risky ones. Lowering the cutoff catches more risky loans but also flags more good ones
(gradient boosting, test set):

| Cutoff | Precision | Recall | Share of loans flagged |
|--------|-----------|--------|------------------------|
| 0.50 | 0.62 | 0.12 | 4% |
| 0.40 | 0.51 | 0.28 | 12% |
| 0.30 | 0.41 | 0.48 | 26% |
| 0.25 | 0.37 | 0.58 | 35% |
| 0.20 | 0.33 | 0.69 | 46% |

*Recall:* of all loans not repaid, the share the model caught. *Precision:* of all loans the model
flagged, the share that really were not repaid. Which cutoff is right depends on how costly a missed
default is compared with turning away a good borrower.

Accuracy (about 0.79) is not a useful score here: predicting "repaid" for every loan would already be
right about 78% of the time.

## How to run

```bash
git clone https://github.com/A-Sai-Krishna/loan-repayment-prediction.git
cd loan-repayment-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place `loans50k.csv` in `data/raw/`, then run:

```bash
python src/train.py --data data/raw/loans50k.csv
python src/train.py --data data/raw/loans50k.csv --drop-lender-score   # without grade, rate, payment
```

Charts and `metrics.csv` are saved to `images/`. For a step-by-step version with explanations,
open `notebooks/Code_Walkthrough.ipynb` and run the cells in order.

## Limitations and ethical considerations

- **Selection bias.** The data only contains loans that were *approved*. Rejected applicants are missing,
  so the model may not work well on the full pool of applicants.
- **Possible bias.** Past lending decisions can reflect past bias. Features such as `state` can act as
  proxies for other characteristics, so a fairness check across groups is needed before any real use.
- **Weak recall.** At the default cutoff the models catch only 11 to 13% of the loans that are not repaid.
- **Human oversight.** A wrong "not repaid" prediction can deny someone credit, so predictions should
  support human decisions, not replace them.
- **Changing conditions.** The data covers past loans, and results may not hold in a different economy.

## Next steps

- Choose the cutoff using the estimated cost of a missed default versus a rejected good borrower.
- Compare error rates across groups (for example home ownership and state).
- Add cross-validation and hyperparameter tuning.
- Explain individual predictions (for example with SHAP).

## Tech stack

Python, Pandas, NumPy, scikit-learn, Matplotlib, Jupyter

## Author

SAI KRISHNA · MSc AI in Society, TU Munich · www.linkedin.com/in/saikrishnaaa

