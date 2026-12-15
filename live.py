"""Live solar forecast: fetches fresh weather from Open-Meteo on every run.

Usage:  python live.py [latitude longitude]
"""
import json
import sys
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen

import joblib
import pandas as pd

from src.features import build_features

COLUMNS = {  # Open-Meteo name -> name used in training
    "wind_speed_10m": "WindSpeed",
    "sunshine_duration": "Sunshine",
    "pressure_msl": "AirPressure",
    "shortwave_radiation": "Radiation",
    "temperature_2m": "AirTemperature",
    "relative_humidity_2m": "RelativeAirHumidity",
}


def fetch_weather(lat, lon):
    query = urlencode({
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(COLUMNS),
        "wind_speed_unit": "ms",
        "timezone": "auto",
        "past_days": 1,
        "forecast_days": 3,
    })
    with urlopen(f"https://api.open-meteo.com/v1/forecast?{query}", timeout=30) as r:
        hourly = json.load(r)["hourly"]
    df = pd.DataFrame(hourly).rename(columns=COLUMNS)
    df["time"] = pd.to_datetime(df.pop("time"))
    df["Sunshine"] /= 60  # seconds -> minutes, as in the training data
    return df.dropna().reset_index(drop=True)


def predict(df):
    saved = joblib.load("models/solar_model.joblib")
    X = build_features(df)[saved["features"]]
    out = df[["time", "Radiation", "AirTemperature"]].copy()
    out["predicted_output"] = saved["model"].predict(X).clip(0)
    # no sunlight in this hour or the one before -> no power
    dark = (df["Radiation"] == 0) & (df["Radiation"].shift(1).fillna(0) == 0)
    out.loc[dark, "predicted_output"] = 0
    return out


def main():
    lat, lon = (float(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (17.385, 78.487)
    try:
        weather = fetch_weather(lat, lon)
    except OSError as e:
        sys.exit(f"Could not download live weather: {e}")

    result = predict(weather)
    today = result["time"].min().normalize() + pd.Timedelta(days=1)
    result = result[result["time"] >= today]

    name = f"forecast_{datetime.now():%Y%m%d_%H%M}.csv"
    result.to_csv(name, index=False, float_format="%.2f")
    print(result.groupby(result["time"].dt.date)["predicted_output"].sum().round(0).to_string())
    print(f"\nHourly forecast saved to {name}")
    if weather["AirTemperature"].max() > 27.1:
        print("Warning: hotter than anything in the training data, so treat results as a demo.")


if __name__ == "__main__":
    main()