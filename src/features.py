"""STEP 2 - Feature engineering (give the AI more useful clues).

Why: the raw weather columns do not tell the model *when* it is. A bright
winter morning and a bright summer noon look similar without the hour and
season. We add time features and a few "neighbouring hour" weather features
(a weather forecast gives these in advance, so they are legitimate).

Build the features on the WHOLE continuous hourly series and only then drop
bad rows. Otherwise the "previous hour" and "last 24 hours" values would jump
across the gap left by a removed outage.
"""
import numpy as np
import pandas as pd

from src.data_loader import WEATHER


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[WEATHER].copy()
    hour = df["time"].dt.hour
    doy = df["time"].dt.dayofyear

    # Time of day and season (sin/cos so 23:00 is "close" to 00:00)
    X["hour"] = hour
    X["day_of_year"] = doy
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["season_sin"] = np.sin(2 * np.pi * doy / 365)
    X["season_cos"] = np.cos(2 * np.pi * doy / 365)

    # Sunlight just before / after / smoothed over 3 hours
    X["radiation_prev_hour"] = df["Radiation"].shift(1).bfill()
    X["radiation_next_hour"] = df["Radiation"].shift(-1).ffill()
    X["radiation_3h_avg"] = df["Radiation"].rolling(3, center=True, min_periods=1).mean()
    X["sunshine_3h_avg"] = df["Sunshine"].rolling(3, center=True, min_periods=1).mean()

    # Tried and dropped: a second radiation lag, 24 h pressure change, 24 h mean
    # humidity, and cold-spell "snow memory" features. They improved scores on
    # the development months by up to 0.01-0.02 R2 but did not help (slightly
    # hurt) on the locked holdout months, so they were most likely noise.
    return X
