"""Advanced project: house-price regression with CV, residual diagnostics and a leakage-safe target-free pipeline.

Lesson: report CV spread (not one lucky split), inspect residuals, and keep
all preprocessing inside the Pipeline so CV estimates stay honest.
Run: PYTHONPATH=src:. python examples/house_price_regression.py
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline


def train_regression(n=3000, seed=42):
    X, y = make_regression(n_samples=n, n_features=13, noise=15.0, random_state=seed)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(13)])
    df.loc[df.sample(frac=0.03, random_state=seed).index, "x0"] = np.nan
    model = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("reg", HistGradientBoostingRegressor(random_state=seed))])
    cv = KFold(5, shuffle=True, random_state=seed)
    scores = cross_val_score(model, df, y, cv=cv, scoring="neg_root_mean_squared_error")
    oof = cross_val_predict(model, df, y, cv=cv)
    residuals = y - oof
    return {"cv_rmse_mean": round(float(-scores.mean()), 3),
            "cv_rmse_std": round(float(scores.std()), 3),
            "residual_mean": round(float(residuals.mean()), 4),
            "residual_std": round(float(residuals.std()), 3)}


if __name__ == "__main__":
    print(train_regression())
