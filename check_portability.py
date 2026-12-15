"""Does the model lean on clock features (hour, season) tied to the 2017 site?

Usage:  python check_portability.py

Hour of day and time of year encode where the sun is at THIS plant. They cannot
transfer to another location, so if scores collapse without them, the model
will probably do worse elsewhere (for example in live.py at another latitude).
Compares the Gradient Boosting model with and without them, plus the simple
"sunlight only" baseline, on the development months and the locked holdout.
"""
import numpy as np
from sklearn.model_selection import GroupKFold

from src.data_loader import TARGET, daylight_mask, flag_outage_days, load_data
from src.features import build_features
from src.models import HOLDOUT_MONTHS, RADIATION_ONLY, get_models, score

CLOCK = ["hour", "day_of_year", "hour_sin", "hour_cos", "season_sin", "season_cos"]

df = load_data()
outage = flag_outage_days(df)
keep = ~outage.to_numpy()
X_all = build_features(df)[keep].reset_index(drop=True)
y = df[TARGET][keep].reset_index(drop=True)
months = df["time"].dt.month[keep].reset_index(drop=True)
day = daylight_mask(df)[keep].reset_index(drop=True).to_numpy()
hold = months.isin(HOLDOUT_MONTHS).to_numpy()

runs = [
    ("Gradient Boosting, all features", "Gradient Boosting", list(X_all.columns)),
    ("Gradient Boosting, no clock features", "Gradient Boosting", [c for c in X_all.columns if c not in CLOCK]),
    ("Sunlight-only linear baseline", RADIATION_ONLY, list(X_all.columns)),
]

print(f"{'Model':40s} {'Dev daytime R2':>15s} {'Holdout daytime R2':>19s}")
for label, name, cols in runs:
    X = X_all[cols]
    Xd, yd = X[~hold].reset_index(drop=True), y[~hold].reset_index(drop=True)
    oof = np.zeros(len(yd))
    for tr, te in GroupKFold(5).split(Xd, yd, groups=months[~hold].reset_index(drop=True)):
        oof[te] = get_models()[name].fit(Xd.iloc[tr], yd.iloc[tr]).predict(Xd.iloc[te])
    dev_r2 = score(yd, oof, day[~hold])["Day R2"]
    pred = get_models()[name].fit(X[~hold], y[~hold]).predict(X[hold])
    hold_r2 = score(y[hold], pred, day[hold])["Day R2"]
    print(f"{label:40s} {dev_r2:15.3f} {hold_r2:19.3f}")
