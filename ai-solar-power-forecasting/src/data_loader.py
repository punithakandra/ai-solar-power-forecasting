"""STEP 1 - Load and clean the data.

The dataset has one row per hour for a full year (2017) with weather
measurements and the real output of a solar plant ("SystemProduction").
"""
import pandas as pd

DATA_PATH = "data/solar_data.csv"
TARGET = "SystemProduction"
WEATHER = [
    "WindSpeed",
    "Sunshine",
    "AirPressure",
    "Radiation",
    "AirTemperature",
    "RelativeAirHumidity",
]


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["Date-Hour(NMT)"], format="%d.%m.%Y-%H:%M")
    df = df.drop(columns=["Date-Hour(NMT)"]).sort_values("time").reset_index(drop=True)
    return df


def flag_outage_days(df: pd.DataFrame) -> pd.Series:
    """Find days where the plant produced ~nothing although the sun was out.

    These are almost certainly plant outages or missing readings, not real
    weather. If we keep them, the model is taught that "sunny = no power".
    Returns a True/False flag per hour.
    """
    day = df["time"].dt.date
    daily = df.groupby(day).agg(rad=("Radiation", "sum"), prod=(TARGET, "sum"))
    sunny = daily["rad"] > daily["rad"].median()
    dead = daily["prod"] < 0.01 * daily["prod"].median()
    bad_days = daily.index[sunny & dead]
    return day.isin(bad_days)
