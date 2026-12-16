"""Deviation penalty calculator (simplified, for learning and comparison).

Compares a schedule with actual output and estimates a penalty. The RULES dict
below is an ILLUSTRATIVE simplification of India's wind/solar deviation rules.
Tolerance bands, slab limits and multipliers differ by regulation, state and
PPA, and have changed over time, so check the current regulation before use.

Usage:  python dsm.py
"""
import numpy as np
import pandas as pd

from src.data_loader import TARGET, flag_outage_days, load_data
from src.features import build_features
from src.models import cross_validate_all

RULES = {
    "tolerance_pct": 5.0,      # free band, % of plant capacity (solar; verify current value)
    "slabs": [                 # (width in % points beyond the band, multiplier of tariff)
        (5.0, 1.0),
        (5.0, 1.5),
        (float("inf"), 2.0),
    ],
    "tariff_per_kwh": 3.0,     # Rs/kWh, example PPA tariff (change to your case)
}


def deviation_charges(schedule, actual, capacity, rules=RULES):
    """Return penalty (Rs) per block. Error is measured against plant capacity."""
    schedule, actual = np.asarray(schedule, float), np.asarray(actual, float)
    error_pct = 100 * np.abs(actual - schedule) / capacity
    excess_pct = np.clip(error_pct - rules["tolerance_pct"], 0, None)
    penalty = np.zeros_like(excess_pct)
    lower = 0.0
    for width, mult in rules["slabs"]:
        in_slab = np.clip(excess_pct - lower, 0, width)
        penalty += in_slab / 100 * capacity * rules["tariff_per_kwh"] * mult
        lower += width
    return penalty


def main():
    df = load_data()
    df = df[~flag_outage_days(df)].reset_index(drop=True)
    X, y = build_features(df), df[TARGET]
    _, oof = cross_validate_all(X, y, df["time"].dt.month)
    capacity = y.max()  # proxy for plant capacity

    schedules = {
        "ML forecast (Gradient Boosting)": oof["Gradient Boosting"],
        "Naive: same hour yesterday": y.shift(24).bfill().to_numpy(),
        "Naive: always the average": np.full(len(y), y.mean()),
    }
    revenue = (y * RULES["tariff_per_kwh"]).sum()
    rows = []
    for name, sched in schedules.items():
        p = deviation_charges(sched, y, capacity)
        err = 100 * np.abs(y - sched) / capacity
        rows.append({
            "Schedule used": name,
            "Blocks outside band": f"{(err > RULES['tolerance_pct']).mean():.0%}",
            "Penalty (Rs lakh)": round(p.sum() / 1e5, 1),
            "Penalty % of revenue": round(100 * p.sum() / revenue, 1),
        })
    print(f"Capacity (max observed output): {capacity:,.0f}   Tariff: Rs {RULES['tariff_per_kwh']}/kWh")
    print(f"Free band: +/-{RULES['tolerance_pct']}% of capacity   Revenue: Rs {revenue/1e5:,.0f} lakh\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nIllustrative only: rules simplified, hourly data, capacity assumed.")


if __name__ == "__main__":
    main()

    ## Deviation penalty estimate

`python dsm.py` compares three schedules (ML forecast, same hour yesterday,
daily average) and estimates deviation penalties against actual output.
The tolerance band, slabs and tariff are illustrative placeholders in the
`RULES` dictionary, because real rules vary by regulation, state and PPA.
Use it to compare schedules, not to quote rupee amounts.