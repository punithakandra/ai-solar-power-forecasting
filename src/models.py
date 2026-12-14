"""STEP 3 - Train and fairly evaluate the AI models.

Fair testing matters: hourly data is shuffled-and-split in many tutorials,
which lets the model "peek" at the hours right next to each test hour and
inflates the score. Here we test on WHOLE MONTHS the model has never seen
(6-fold month-blocked cross-validation).
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

N_FOLDS = 6


def get_models() -> dict:
    return {
        "Baseline (always the average)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=20, random_state=42
        ),
    }


def score(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, None)  # power can never be negative
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def cross_validate_all(X, y, months):
    """Return (table of scores per model, out-of-fold predictions per model)."""
    rows, oof_all = [], {}
    for name, model in get_models().items():
        oof = np.zeros(len(y))
        fold_r2 = []
        for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, groups=months):
            m = get_models()[name].fit(X.iloc[tr], y.iloc[tr])
            oof[te] = np.clip(m.predict(X.iloc[te]), 0, None)
            fold_r2.append(r2_score(y.iloc[te], oof[te]))
        s = score(y, oof)
        s["R2 spread (+/-)"] = float(np.std(fold_r2))
        rows.append({"Model": name, **s})
        oof_all[name] = oof
    return pd.DataFrame(rows).set_index("Model"), oof_all


def train_final(X, y, name="Random Forest"):
    return get_models()[name].fit(X, y)
