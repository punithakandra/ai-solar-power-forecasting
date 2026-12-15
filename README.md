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
| 3 | **Train & test AI** | Compares 3 models on whole months they have never seen | `src/models.py` |
| 4 | **Show results** | Draws six clear charts into `outputs/` | `src/visualize.py` |
| 5 | **Measure impact** | Total clean energy and CO₂ avoided | `main.py` |

`main.py` runs everything in order.

---

## 📊 Results (real data, 8,760 hours of 2017)

### Headline numbers

| Metric | Result |
|---|---|
| Best model | **Gradient Boosting** (Random Forest almost identical) |
| Accuracy (R²) on unseen months | **0.85** (1.0 = perfect) |
| Average error (MAE) | **~250** per hour, on a peak output of 7,701 |
| Yearly energy: AI vs actual | **3.2% difference** (6.19 M vs 6.00 M kWh) |
| Clean energy produced | 5,998,376 kWh |
| CO₂ avoided | **~4,259 tonnes** (at 0.71 kg CO₂/kWh) |

### Model comparison (tested on whole months never seen in training)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Baseline (always guess the average) | -0.06 | 1,054 | 1,561 |
| Linear Regression | 0.82 | 310 | 653 |
| Random Forest | 0.85 | 246 | 597 |
| **Gradient Boosting** | **0.85** | 253 | 595 |

![Model comparison](outputs/2_model_comparison.png)

### One summer week: AI vs reality
The blue line (AI) follows the real output (orange) hour by hour, including the cloudy dip on 16 June.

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
18 sunny days (mostly 3 to 23 May) show **zero output**. The weather was fine, so this is almost certainly an outage or missing data. Left in, these days teach the AI that "sunny = no power". The project detects and removes them.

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

**Step 3 - Fair testing.** Many tutorials shuffle hourly data randomly before splitting. That lets the AI "peek" at the hours right beside each test hour and **inflates the score**. Here we use **month-blocked cross-validation**: the AI is trained on some months and tested on completely different months, six times over. This is a much harder, more honest test.

**Step 4 - Models.** A baseline (always guess the average) shows what "no intelligence" scores. Linear Regression is the simple model. Random Forest (many decision trees voting) and Gradient Boosting (trees that fix each other's mistakes) capture the curves of how sunlight becomes power.

**Step 5 - Impact.** Energy and CO₂ are summed over the year.

---

## ⚠️ Honest limits

- **Timestamp lag:** radiation leads plant output by about 1 to 2 hours (see `check_timestamps.py`). The model handles this with lagged radiation features.
- **Only one year of data.** The AI never sees the same month twice, so it has less to learn from. More years would improve it, especially in winter.
- **Weather inputs are measured values.** A real forecasting system would use *forecast* weather, which is less accurate. Expect somewhat lower accuracy in practice.
- **Units:** output is treated as kWh per hour. Check this against your dataset's documentation.
- **CO₂ factor** (0.71 kg/kWh) is an assumed grid average. Change `CO2_KG_PER_KWH` in `main.py` for your region.
- **Outage detection** is a simple rule (a sunny day with almost no output). Check the red days in the data-quality chart.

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