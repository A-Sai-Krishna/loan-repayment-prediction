import pandas as pd
import numpy as np

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


## Removing the rows of unfinished loans like the status is in 'Current', 'Late', 'Grace Period' and nan

finished={"Fully Paid":0,
          "Charged Off":1,
          "Default":1}


def load_data(path):
    df=pd.read_csv(path)
    df=df[df["status"].isin(finished)].copy()
    df["not_repaid"]=df["status"].map(finished)     # 1--> Not repaid & 0--> Repaid

    return df


##   **Data Cleaning & removing Leakage**

def clean(df, drop_lender_score=False):
    df = df.copy()

    # Text to numbers: " 36 months" -> 36, "10+ years" -> 10, "< 1 year" -> 0

    df["term"] = df["term"].str.extract(r"(\d+)").astype(float)
    df["length"] = (
        df["length"].str.replace("< 1 year", "0", regex=False)
        .str.extract(r"(\d+)")[0].astype(float)
    )

    # Leakage: totalPaid is only known after the loan ends, so the model
    # would be "cheating" if it saw it. loanID is just an identifier, and
    # employment has ~20,000 different values, so we drop it too.

    drop_cols = ["status", "loanID", "employment", "totalPaid"]
    if drop_lender_score:
        drop_cols = drop_cols + ["grade", "rate", "payment"]
    return df.drop(columns=drop_cols)


## Filling empty Cells using Scikit-learn class "SimpleImputer"

def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    num_pipe = Pipeline([("fill", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                  sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, numeric),
                              ("cat", cat_pipe, categorical)])


def plot_default_by_grade(df, out):
    rates = df.groupby("grade")["not_repaid"].mean().mul(100)
    ax = rates.plot(kind="bar", color="#4C72B0", figsize=(6, 4))
    ax.set_ylabel("Loans not repaid (%)")
    ax.set_xlabel("Lender grade (A = safest)")
    ax.set_title("Share of loans not repaid, by grade")
    plt.tight_layout()
    plt.savefig(out / "not_repaid_by_grade.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="images")
    parser.add_argument("--drop-lender-score", action="store_true",
                        help="remove grade, rate and payment")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_data(args.data)
    plot_default_by_grade(raw, out)

    data = clean(raw, args.drop_lender_score)
    X = data.drop(columns="not_repaid")
    y = data["not_repaid"]

    # Hold back 20% of loans that the model never sees while learning.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y)

    models = {
        "Logistic regression": LogisticRegression(max_iter=3000),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=args.seed),
    }

    results, fitted = [], {}
    plt.figure(figsize=(5, 5))
    for name, model in models.items():
        pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", model)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        print(f"\n=== {name} | ROC AUC = {auc:.3f} ===")
        print(classification_report(y_test, (proba >= 0.5).astype(int),
                                    target_names=["repaid", "not repaid"]))
        print("Confusion matrix [rows: actual, cols: predicted]")
        print(confusion_matrix(y_test, (proba >= 0.5).astype(int)))
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC {auc:.2f})")
        results.append({"model": name, "roc_auc": round(auc, 4)})
        fitted[name] = pipe

    plt.plot([0, 1], [0, 1], "k--", label="Random guessing")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "roc_curve.png", dpi=150)
    plt.close()

    pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)

    # Which borrower details matter most? Shuffle one column at a time and
    # see how much the score drops (permutation importance).
    best = fitted["Gradient boosting"]
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=3, random_state=args.seed, n_jobs=-1)
    top = (pd.Series(imp.importances_mean, index=X_test.columns)
           .sort_values(ascending=False).head(10))
    print("\nTop 10 features (drop in AUC when shuffled):")
    print(top.round(4))
    ax = top[::-1].plot(kind="barh", figsize=(6, 4), color="#55A868")
    ax.set_xlabel("Drop in ROC AUC when shuffled")
    ax.set_title("Most important features")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=150)
    plt.close()
    print(f"\nSaved results and charts to {out}/")


if __name__ == "__main__":
    main()