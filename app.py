"""Streamlit dashboard: live solar forecast.  Run:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from live import fetch_weather, predict

CITIES = {
    "Hyderabad": (17.385, 78.487),
    "Chennai": (13.083, 80.270),
    "Jodhpur": (26.292, 73.017),
    "Delhi": (28.614, 77.209),
    "Custom": None,
}

st.set_page_config(page_title="Solar Power Forecast", page_icon="☀️", layout="wide")
st.title("☀️ Live Solar Power Forecast")
st.caption("Fresh weather from Open-Meteo on every load, passed through a model trained on one 2017 plant.")

city = st.sidebar.selectbox("Location", list(CITIES))
if CITIES[city]:
    lat, lon = CITIES[city]
else:
    lat = st.sidebar.number_input("Latitude", -90.0, 90.0, 17.385, format="%.3f")
    lon = st.sidebar.number_input("Longitude", -180.0, 180.0, 78.487, format="%.3f")


@st.cache_data(ttl=3600, show_spinner="Downloading live weather...")
def get_forecast(lat, lon):
    result = predict(fetch_weather(lat, lon))
    start = result["time"].min().normalize() + pd.Timedelta(days=1)
    return result[result["time"] >= start].reset_index(drop=True)


try:
    fc = get_forecast(lat, lon)
except Exception as e:  # network problem, bad location, etc.
    st.error(f"Could not get live weather: {e}")
    st.stop()

daily = fc.groupby(fc["time"].dt.date)["predicted_output"].sum()
cols = st.columns(len(daily))
for col, (day, total) in zip(cols, daily.items()):
    col.metric(f"{day:%a %d %b}", f"{total:,.0f} kWh")

st.subheader("Hourly predicted output")
st.line_chart(fc.set_index("time")["predicted_output"], y_label="Predicted output (kWh per hour)")

with st.expander("Hourly weather used"):
    st.dataframe(fc.rename(columns={"Radiation": "Radiation (W/m²)", "AirTemperature": "Temp (°C)"}))

st.subheader("How accurate is the model?")
try:
    with open("outputs/results_summary.json") as f:
        summary = json.load(f)
    dev, hold = summary["development_scores"], summary["holdout_scores"]
    a, b, c = st.columns(3)
    a.metric("Daytime R² (unseen months)", f"{dev['Day R2']:.2f}")
    b.metric("Daytime error vs average output", f"{dev['Day nMAE']:.0%}")
    c.metric("Daytime R² on 2 harder held-out months", f"{hold['Day R2']:.2f}")
    st.caption(
        "Measured on the 2017 plant with measured weather, scored on daylight hours only. "
        "Accuracy at another site, or with forecast weather, is unknown and likely lower."
    )
except (FileNotFoundError, KeyError):
    st.info("Run `python main.py` to create the accuracy scores.")

st.warning(
    "Demo only: the model learned from one plant in a cooler climate, and the weather "
    "here is forecast data. Numbers show the pipeline works, not what a real plant would produce."
)
