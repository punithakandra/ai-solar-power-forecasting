"""Streamlit dashboard: live solar forecast.  Run:  streamlit run app.py"""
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
    scores = pd.read_csv("outputs/model_scores.csv", index_col=0).loc["Gradient Boosting"]
    a, b, c = st.columns(3)
    a.metric("R² (unseen months)", f"{scores['R2']:.2f}")
    b.metric("Average error (MAE)", f"{scores['MAE']:.0f}")
    c.metric("RMSE", f"{scores['RMSE']:.0f}")
except (FileNotFoundError, KeyError):
    st.info("Run `python main.py` to create the accuracy scores.")

st.warning(
    "Demo only: the model learned from one plant in a cooler climate, and the weather "
    "here is forecast data. Numbers show the pipeline works, not what a real plant would produce."
)
