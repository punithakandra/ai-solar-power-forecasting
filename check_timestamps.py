"""Check whether weather and plant output are shifted in time.

Usage:  python check_timestamps.py
Tries shifting Radiation by -3..+3 hours and reports how well it matches output.
"""
import pandas as pd

from src.data_loader import TARGET, flag_outage_days, load_data

df = load_data()
df = df[~flag_outage_days(df)].reset_index(drop=True)

print("Shift (hours)   Correlation   Meaning")
rows = []
for shift in range(-3, 4):
    corr = df[TARGET].corr(df["Radiation"].shift(shift))
    rows.append((shift, corr))
best = max(rows, key=lambda r: r[1])[0]
for shift, corr in rows:
    note = "  <- best match" if shift == best else ""
    print(f"{shift:>+8}        {corr:.3f}{note}")

# Daily solar peak hour: when are radiation and output highest on average?
hourly = df.groupby(df["time"].dt.hour)[[TARGET, "Radiation"]].mean()
print(f"\nAverage peak hour - output: {hourly[TARGET].idxmax()}:00, radiation: {hourly['Radiation'].idxmax()}:00")
print("A shift of +1 means output follows the radiation of the PREVIOUS hour.")