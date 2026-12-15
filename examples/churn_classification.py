"""Intermediate project: customer churn on imbalanced synthetic data.

Lesson: accuracy lies on imbalanced data (predict-all-retained = ~85%).
We optimise/report PR-AUC + recall at the churn class and use class_weight='balanced'.
Run: PYTHONPATH=src:. python examples/churn_classification.py  (module name starts with digit — use runpy/run file directly)
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def make_churn(n=4000, seed=42):
    X, y = make_classification(n_samples=n, n_features=12, weights=[0.85, 0.15],
                               flip_y=0.02, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(12)])
    df.loc[df.sample(frac=0.05, random_state=seed).index, "f0"] = np.nan  # missing values happen
    return df, pd.Series(y, name="churn")


def train_churn(n=4000, seed=42):
    X, y = make_churn(n, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    model = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("clf", HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"))])
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    return {"pr_auc": round(float(average_precision_score(yte, proba)), 4),
            "recall_churn": round(float(recall_score(yte, model.predict(Xte))), 4),
            "accuracy": round(float(model.score(Xte, yte)), 4),
            "churn_rate": round(float(y.mean()), 4)}


if __name__ == "__main__":
    print(train_churn())
