# ☀️ AI-Powered Solar Power Forecasting
**Live demo:** https://ai-solar-power-forecasting-lqgdqmtus6hraaotmtquvq.streamlit.app/

**Renewable energy + machine learning.** This project predicts how much electricity a solar plant will produce each hour from weather data, and it is tested honestly, on months the AI has never seen.

> Why it matters: solar power changes with the sun and clouds. If grid operators and building managers can predict it, they can plan, store and use more clean energy and burn less fossil fuel.

---

## 🎯 What this project does

| # | Step | What happens | File |
|---|------|--------------|------|
| 1 | **Load & clean data** | Reads one year of hourly weather and real solar output, finds and removes plant-outage days | `src/data_loader.py` |
| 2 | **Build features** | Adds hour, season and nearby-sunlight clues so the AI understands *when* it is | `src/features.py` |
| 3 | **Train & test AI** | Compares 3 models against 3 simple baselines on whole months they have never seen, plus a locked holdout | `src/models.py` |
| 4 | **Show results** | Draws six clear charts into `outputs/` | `src/visualize.py` |
| 5 | **Measure impact** | Total clean energy and CO₂ avoided | `main.py` |

`main.py` runs everything in order.

---

## 📊 Results (real data, 8,760 hours of 2017)

### Headline numbers

Scores are for **daylight hours only**, because 63% of the year is night, where predicting zero is trivial and flatters R². "Error" is the average miss as a share of the average daytime output (about 1,400 per hour; the plant peaks at 7,701).

| Metric | Result |
|---|---|
| Best model | **Gradient Boosting** (Random Forest is within noise) |
| Daytime accuracy (R²), development months | **0.84** (1.0 = perfect) |
| Typical daytime error, development months | **~32%** of average output |
| Same, on the 2 locked holdout months (Mar + Oct) | R² **0.73**, error **~44%** |
| All-hours R² (flattered by the nights) | 0.87 |
| Yearly energy: AI vs actual | **3.4% difference** (6.20 M vs 6.00 M kWh) |
| Clean energy produced | 5,997,017 kWh (22 outage days removed) |
| CO₂ avoided | **~4,258 tonnes** (at 0.71 kg CO₂/kWh) |

The yearly energy total looks good because over- and under-predictions cancel out. It says little about how right each individual hour is.

### Model comparison, against simple baselines (whole months never seen in training)

| Model | Daytime R² (dev) | Error (dev) | Daytime R² (holdout) | Error (holdout) |
|---|---|---|---|---|
| Baseline: same hour yesterday | 0.38 | 59% | 0.23 | 71% |
| Baseline: sunlight only, straight line | 0.79 | 38% | 0.65 | 53% |
| Linear Regression | 0.80 | 37% | 0.64 | 54% |
| Random Forest | 0.83 | 32% | 0.72 | 45% |
| **Gradient Boosting** | **0.84** | **32%** | **0.73** | **44%** |

**How to read this:** most of the skill comes from one input, the previous hour's sunlight. A straight line through that alone already scores 0.79. The tree models add about +0.05 R² on the development months and +0.08 on the holdout, a real but modest gain that held up on months the choice was not made on. "Dev" = 10 development months (5-fold month-blocked cross-validation). "Holdout" = March and October, never used to pick the model, trained on the other ten months and tested once. (It was also consulted once to reject some extra features, see "What did not help" below, so it is not perfectly untouched.) The holdout is only ~62 days, so treat its numbers as rough.

![Model comparison](outputs/2_model_comparison.png)

### One summer week: AI vs reality
The blue line (AI) follows the real output (orange) hour by hour, including the cloudy dip on 16 June. It misses some sharp peaks and overshoots a few middays (for example 15 and 18 June), which is where the ~32% typical error comes from.

![Week](outputs/3_week_actual_vs_predicted.png)

### Whole year, month by month
![Monthly](outputs/5_monthly_energy.png)

### Predicted vs actual (every hour)
Points near the dashed line are accurate predictions.

![Scatter](outputs/4_predicted_vs_actual.png)

### What does the AI look at?
Sunlight, especially the **previous hour's** radiation, is by far the biggest driver, followed by time of day and season.

![Importance](outputs/6_feature_importance.png)

### Data check: finding a plant outage
22 days (2 to 23 May) show **zero output** although there was sunlight. This is almost certainly an outage or missing data. Left in, these days teach the AI that "sunny = no power". The project detects and removes them. An earlier version of the rule only caught the sunnier days and left 5 overcast outage days in the data; the current rule compares each day's output per unit of sunlight, so it catches them all. Cold days (below 1 °C) with zero output are deliberately **kept**: they look like snow covering the panels, which is real behaviour.

![Data quality](outputs/1_data_quality.png)

---

## 🚀 How to run it

```bash
# 1. Get the code
git clone https://github.com/punithakandra/ai-solar-power-forecasting.git
cd ai-solar-power-forecasting

# 2. Install the libraries
pip install -r requirements.txt

# 3. Run the project
python main.py
```

You will see each step printed, and charts appear in `outputs/`. The trained model is saved to `models/solar_model.joblib`.

### Use the saved model
```python
import joblib, pandas as pd

saved = joblib.load("models/solar_model.joblib")
model, features = saved["model"], saved["features"]
# X = a DataFrame with the same columns as `features`
# prediction = model.predict(X[features])
```

---

## 🧠 How it works, step by step

**Step 1 - Data.** One row per hour: wind speed, sunshine, air pressure, radiation, temperature, humidity, and the plant's real output (`SystemProduction`). 63% of hours are night, so output is zero.

**Step 2 - Features.** Raw weather alone does not tell the AI *when* it is. We add hour of day and season (as sine/cosine so 23:00 is close to 00:00), plus the radiation of the previous and next hour and 3-hour averages. Weather forecasts supply these in advance, so they are fair to use. The output follows the *previous* hour's radiation more closely (correlation 0.90) than the current hour's (0.84), probably because of how the dataset's timestamps were recorded.

**Step 3 - Fair testing.** Many tutorials shuffle hourly data randomly before splitting. That lets the AI "peek" at the hours right beside each test hour and **inflates the score**. Here we use **month-blocked cross-validation**: the AI is trained on some months and tested on completely different months, five times over. On top of that, **March and October are locked away** and used only once, at the end, because choosing features and settings against the same folds you report on quietly inflates the score (this project saw exactly that: see "What did not help" below). Scores are also reported for daylight hours only, since night is trivially zero.

**Step 4 - Models.** Three baselines show what "no intelligence" scores: always guess the average, copy the same hour from yesterday, and a straight line through last hour's sunlight (the one that matters, because it shows how much the machine learning adds beyond basic physics). Linear Regression is the simple model. Random Forest (many decision trees voting) and Gradient Boosting (trees that fix each other's mistakes) capture the curves of how sunlight becomes power.

**Step 5 - Impact.** Energy and CO₂ are summed over the year.

---

## ⚠️ Honest limits

- **Timestamp lag:** radiation leads plant output by about 1 to 2 hours (see `check_timestamps.py`). The model handles this with lagged radiation features.
- **Only one year of data.** The AI never sees the same month twice, so it has less to learn from. More years would improve it, especially in winter.
- **Weather inputs are measured values.** A real forecasting system would use *forecast* weather, which is less accurate. Expect somewhat lower accuracy in practice.
- **Units:** output is treated as kWh per hour. Check this against your dataset's documentation.
- **CO₂ factor** (0.71 kg/kWh) is an assumed grid average. Change `CO2_KG_PER_KWH` in `main.py` for your region.
- **Outage detection** is a simple rule with hand-picked thresholds (a day with output below 5% of normal per unit of sunlight, and warmer than 1 °C). Check the red days in the data-quality chart.
- **The model depends on site-specific clock features.** Hour of day and time of year encode where the sun is at *this* plant. Without them, daytime R² on the holdout months falls from 0.73 to 0.58, below the sunlight-only line (0.65) (`python check_portability.py`). So skill at another location, such as the Hyderabad live forecast, is likely much lower than the numbers above, and has not been measured.
- **Winter is the weak spot.** Cold, sunny hours often show zero output (43% of sunny hours between -5 and 0 °C, against 1% above 15 °C), most likely snow on the panels. Cold-spell features did not fix it (see below).
- **The holdout is two months (~62 days).** It is a sanity check, not a precise estimate. It was also consulted to compare versions of the pipeline, so it is no longer a perfectly untouched test.

### What did not help (tried, measured, dropped)
These looked good on the development months and were dropped because they did not help on the locked holdout:

- A second radiation lag, 24-hour pressure change, 24-hour humidity average, and "cold-spell memory" snow features: up to +0.02 daytime R² on development months, but slightly **worse** on the holdout (0.73 down to 0.71).
- Tuning Gradient Boosting settings, a Poisson loss, Extra Trees, and blending Random Forest with Gradient Boosting: every variant landed within about ±0.01 R² of the default, which is noise at this data size.

The honest conclusion is that this data is close to what these inputs can support. More gains need more data (several years, other plants) or forecast-based inputs, not more feature tweaks.

## 🔧 Ideas to extend it
- Add more years of data, or data from other plants.
- Use real weather-forecast APIs for true day-ahead prediction.
- Try deep learning (LSTM) or XGBoost.
- Combine with building energy use to plan how much of a building's power solar can cover.
- Build a small dashboard (Streamlit) so anyone can try it.

## 📁 Project structure

```
ai-solar-power-forecasting/
├── main.py                  # run everything
├── check_timestamps.py      # is output delayed relative to sunlight?
├── check_portability.py     # does the model rely on site-specific clock features?
├── requirements.txt
├── data/
│   └── solar_data.csv       # hourly weather + solar output (2017)
├── src/
│   ├── data_loader.py       # Step 1
│   ├── features.py          # Step 2
│   ├── models.py            # Step 3
│   └── visualize.py         # charts
├── models/                  # saved trained model
└── outputs/                 # charts + scores (shown above)
```

## 📚 Data source
This project uses a **public, openly shared solar-plant dataset from Kaggle**, not data collected by the author: 8,760 hourly rows covering 1 Jan to 31 Dec 2017, with weather measurements (wind speed, sunshine, air pressure, radiation, air temperature, humidity) and the plant's real output (`SystemProduction`). The same file is used in other public analyses under the name `Solar_Power_Plant_Data.csv`.

- Kaggle: [Solar Power plant Dataset](https://www.kaggle.com/datasets/pythonafroz/solar-power) (uploader: pythonafroz)
- Related Kaggle dataset page: [Solar Powe Generation Data](https://www.kaggle.com/datasets/pythonafroz/solar-powe-generation-data)
- Example of another public analysis of the same file: [Solar Power Prediction by Caio Sóter](https://clodon1109.github.io/caiosoter-webpage/projects/Solar_Power_Prediction.html)

All credit for collecting and sharing the data goes to its original authors. The dataset page on Kaggle lists the license; check it before reusing the data commercially.

## 📜 License
Code: MIT - free to use and learn from.



## Live forecast

Run `python main.py` once, then `python live.py [latitude longitude]`.
Each run downloads fresh weather from Open-Meteo and predicts hourly solar
output for today and the next two days. The default location is Hyderabad.

**Limits:** the model was trained on one 2017 plant in a cooler climate, and
the live weather is forecast data, not measured data. Results are a demo
of the pipeline, not a calibrated forecast for a real plant.

## Deviation penalty estimate

`python dsm.py` compares three schedules (ML forecast, same hour yesterday,
daily average) and estimates deviation penalties against actual output.
The tolerance band, slabs and tariff are illustrative placeholders in the
`RULES` dictionary, because real rules vary by regulation, state and PPA.
Use it to compare schedules, not to quote rupee amounts.