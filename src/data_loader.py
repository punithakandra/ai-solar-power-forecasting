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

# Outage rule settings (hand-picked for this dataset, see flag_outage_days)
MIN_DAY_RADIATION = 500      # ignore near-dark days (not enough sun to judge)
OUTAGE_RATIO = 0.05          # output per unit of sunlight below 5% of a normal day
SNOW_TEMP_C = 1.0            # colder than this, zero output is probably snow, not an outage


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["Date-Hour(NMT)"], format="%d.%m.%Y-%H:%M")
    df = df.drop(columns=["Date-Hour(NMT)"]).sort_values("time").reset_index(drop=True)
    return df


def flag_outage_days(df: pd.DataFrame) -> pd.Series:
    """Find days where the plant produced ~nothing although there was sunlight.

    These are almost certainly plant outages or missing readings, not real
    weather. If we keep them, the model is taught that "sunny = no power".

    A day is flagged when its output per unit of sunlight is below 5% of a
    normal day, AND the day is warmer than 1 C. The temperature condition keeps
    cold winter days with zero output, which look like snow covering the
    panels. Those are real behaviour, not a data fault.

    Compared with the first version of this rule, it also catches overcast
    outage days (the old one only looked at sunnier-than-median days) and a
    day on which the outage started part-way through.

    Returns a True/False flag per hour.
    """
    day = df["time"].dt.date
    daily = pd.DataFrame(
        {
            "rad": df["Radiation"].clip(lower=0).groupby(day).sum(),
            "prod": df[TARGET].groupby(day).sum(),
            "temp": df["AirTemperature"].groupby(day).mean(),
        }
    )
    ratio = daily["prod"] / daily["rad"].where(daily["rad"] > 0)
    typical = ratio[daily["rad"] > 1000].median()
    bad = (
        (daily["rad"] > MIN_DAY_RADIATION)
        & (ratio < OUTAGE_RATIO * typical)
        & (daily["temp"] > SNOW_TEMP_C)
    )
    return day.isin(daily.index[bad])


def daylight_mask(df: pd.DataFrame) -> pd.Series:
    """Hours where the sun is up (this hour or the one before, because output
    follows the previous hour's radiation). Uses weather only, never the target.

    Scoring only these hours matters: 63% of the year is night, where
    predicting zero is trivial and inflates R2.
    """
    rad = df["Radiation"]
    return (rad > 0) | (rad.shift(1).fillna(0) > 0)
