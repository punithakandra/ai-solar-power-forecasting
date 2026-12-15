"""STEP 3 - Train and fairly evaluate the AI models.

Fair testing matters: hourly data is shuffled-and-split in many tutorials,
which lets the model "peek" at the hours right next to each test hour and
inflates the score. Here we test on WHOLE MONTHS the model has never seen.

Three safeguards against fooling ourselves:

1. Month-blocked cross-validation on the "development" months. All model
   choices (which model is best, which features to keep) are made here.
2. A locked holdout: March and October are not used to choose the model.
   After the choice is made, the best model is trained on the other ten
   months and tested once on these two. (In this project's history the
   holdout was also consulted once to reject some extra features, so treat
   it as a sanity check, not a perfectly untouched test.)
3. Daytime scoring and real baselines. 63% of hours are night, where
   predicting zero is trivial, so scores are also reported for daylight hours
   only, next to simple baselines that any model has to beat.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from src.data_loader import TARGET

N_FOLDS = 5                  # development cross-validation (10 months, 2 per fold)
N_FOLDS_FULL_YEAR = 6        # used only to draw the charts over the whole year
HOLDOUT_MONTHS = (3, 10)     # locked: March and October

MEAN_BASELINE = "Baseline (always the average)"
PERSISTENCE = "Baseline (same hour yesterday)"
RADIATION_ONLY = "Baseline (sunlight only, linear)"
ML_MODELS = ["Linear Regression", "Random Forest", "Gradient Boosting"]
ORDER = [MEAN_BASELINE, PERSISTENCE, RADIATION_ONLY, *ML_MODELS]


def get_models() -> dict:
    return {
        MEAN_BASELINE: DummyRegressor(strategy="mean"),
        # One input only: how much sunlight there was in the previous hour
        RADIATION_ONLY: make_pipeline(
            ColumnTransformer([("sun", "passthrough", ["radiation_prev_hour"])]),
            LinearRegression(),
        ),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=20, random_state=42
        ),
    }


def persistence_forecast(df: pd.DataFrame, outage) -> pd.Series:
    """Naive baseline: predict the output of the same hour yesterday.

    Outage hours are treated as unknown, so the baseline is not punished for
    copying a "zero" that was really a broken plant. Uses past data only.
    """
    known = df[TARGET].where(~np.asarray(outage))
    same_hour_yesterday = known.shift(24)
    return same_hour_yesterday.groupby(df["time"].dt.hour).ffill().fillna(0)


def score(y_true, y_pred, daylight) -> dict:
    """All-hours and daylight-only scores.

    nMAE is the average error as a share of the average output, which is
    easier to judge than a raw number.
    """
    y_true, daylight = np.asarray(y_true, float), np.asarray(daylight, bool)
    y_pred = np.clip(np.asarray(y_pred, float), 0, None)  # power can never be negative
    yt, yp = y_true[daylight], y_pred[daylight]
    day_mae = mean_absolute_error(yt, yp)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "Day R2": r2_score(yt, yp),
        "Day MAE": day_mae,
        "Day nMAE": day_mae / yt.mean(),
    }


def _ordered(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[[n for n in ORDER if n in table.index]]


def split_holdout(months, holdout_months=HOLDOUT_MONTHS):
    """Boolean mask: True for development rows, False for locked holdout rows."""
    return ~pd.Series(months).isin(holdout_months).to_numpy()


def cross_validate_all(X, y, groups, daylight, extra=None, n_splits=N_FOLDS):
    """Month-blocked CV. Returns (score table, out-of-fold predictions per model).

    `extra` holds baselines that need no training (e.g. persistence), as
    arrays aligned with the rows of X.
    """
    y_arr, day_arr = np.asarray(y, float), np.asarray(daylight, bool)
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups=groups))
    oof_all = {}
    for name in get_models():
        oof = np.zeros(len(y_arr))
        for tr, te in splits:
            m = get_models()[name].fit(X.iloc[tr], y.iloc[tr])
            oof[te] = np.clip(m.predict(X.iloc[te]), 0, None)
        oof_all[name] = oof
    for name, pred in (extra or {}).items():
        oof_all[name] = np.clip(np.asarray(pred, float), 0, None)

    rows = []
    for name, oof in oof_all.items():
        s = score(y_arr, oof, day_arr)
        fold = [r2_score(y_arr[te][day_arr[te]], oof[te][day_arr[te]]) for _, te in splits]
        s["Day R2 spread (+/-)"] = float(np.std(fold))
        rows.append({"Model": name, **s})
    return _ordered(pd.DataFrame(rows).set_index("Model")), oof_all


def holdout_evaluate(X, y, months, daylight, extra=None, holdout_months=HOLDOUT_MONTHS):
    """Train on the development months, test once on the locked holdout months."""
    dev = split_holdout(months, holdout_months)
    te = ~dev
    y_arr, day_arr = np.asarray(y, float), np.asarray(daylight, bool)
    preds = {}
    for name in get_models():
        m = get_models()[name].fit(X[dev], y[dev])
        preds[name] = np.clip(m.predict(X[te]), 0, None)
    for name, pred in (extra or {}).items():
        preds[name] = np.clip(np.asarray(pred, float)[te], 0, None)
    rows = [{"Model": n, **score(y_arr[te], p, day_arr[te])} for n, p in preds.items()]
    return _ordered(pd.DataFrame(rows).set_index("Model"))


def oof_predictions(X, y, groups, name, n_splits=N_FOLDS_FULL_YEAR):
    """Out-of-fold predictions for one model over every month (for the charts)."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=groups):
        m = get_models()[name].fit(X.iloc[tr], y.iloc[tr])
        oof[te] = np.clip(m.predict(X.iloc[te]), 0, None)
    return oof


def train_final(X, y, name="Random Forest"):
    return get_models()[name].fit(X, y)
