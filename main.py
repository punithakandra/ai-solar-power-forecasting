"""AI-Powered Solar Power Forecasting (Renewable Energy).

Usage:  python main.py
"""
import json
import os

import joblib

from src.data_loader import TARGET, daylight_mask, flag_outage_days, load_data
from src.features import build_features
from src.models import (
    HOLDOUT_MONTHS,
    ML_MODELS,
    PERSISTENCE,
    cross_validate_all,
    holdout_evaluate,
    oof_predictions,
    persistence_forecast,
    split_holdout,
    train_final,
)
from src.visualize import (
    plot_data_quality,
    plot_importance,
    plot_model_comparison,
    plot_monthly,
    plot_scatter,
    plot_week,
)

OUT = "outputs"
CO2_KG_PER_KWH = 0.71  # grid emission factor (assumption - change for your region)
SHOW = ["Day R2", "Day MAE", "Day nMAE", "R2", "MAE", "RMSE"]


def title(text):
    print("\n" + "=" * 64 + f"\n{text}\n" + "=" * 64)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    title("STEP 1: Load and clean the data")
    df = load_data()
    outage = flag_outage_days(df)
    n_days = int(outage.sum() // 24)
    print(f"Rows            : {len(df)} hours ({df['time'].min():%d %b %Y} to {df['time'].max():%d %b %Y})")
    print(f"Peak output     : {df[TARGET].max():,.0f}")
    print(f"Night hours     : {(df[TARGET] == 0).mean():.0%} of the year produce zero power")
    print(f"Suspected outage: {n_days} days with ~zero output despite sunlight -> removed")
    plot_data_quality(df, outage, OUT)

    title("STEP 2: Build features (time of day, season, nearby sunlight)")
    # Features are built on the full continuous series, then outage rows are dropped.
    X_all = build_features(df)
    keep = ~outage.to_numpy()
    clean = df[keep].reset_index(drop=True)
    X = X_all[keep].reset_index(drop=True)
    daylight = daylight_mask(df)[keep].reset_index(drop=True)
    persistence = persistence_forecast(df, outage)[keep].reset_index(drop=True)
    y = clean[TARGET]
    months = clean["time"].dt.month
    print(f"{X.shape[1]} features: {', '.join(X.columns)}")
    print(f"Daylight hours  : {daylight.sum()} of {len(y)} ({daylight.mean():.0%}); mean output then = {y[daylight].mean():,.0f}")

    title("STEP 3a: Compare models on development months (month-blocked cross-validation)")
    dev = split_holdout(months)
    names = ", ".join(str(m) for m in HOLDOUT_MONTHS)
    print(f"Locked holdout months (month numbers {names}) are NOT used in this step.\n")
    table, _ = cross_validate_all(
        X[dev].reset_index(drop=True),
        y[dev].reset_index(drop=True),
        months[dev].reset_index(drop=True),
        daylight[dev].reset_index(drop=True),
        extra={PERSISTENCE: persistence[dev].to_numpy()},
    )
    print(table[SHOW + ["Day R2 spread (+/-)"]].round(3).to_string())
    plot_model_comparison(table, OUT)

    best = table.loc[ML_MODELS, "Day R2"].idxmax()
    print(f"\nBest model (highest daytime R2 on development months): {best}")

    title("STEP 3b: One-time check on the locked holdout months")
    holdout = holdout_evaluate(X, y, months, daylight, extra={PERSISTENCE: persistence.to_numpy()})
    print(holdout[SHOW].round(3).to_string())
    print("(The model was chosen in step 3a. These months were not used to choose it.)")

    title("STEP 4: Charts (best model, every month predicted while unseen)")
    pred = oof_predictions(X, y, months, best)
    plot_week(clean, y, pred, OUT)
    plot_scatter(y, pred, OUT)
    plot_monthly(clean, y, pred, OUT)
    final = train_final(X, y, best)
    if hasattr(final, "feature_importances_"):
        imp = final.feature_importances_
    else:
        from sklearn.inspection import permutation_importance

        imp = permutation_importance(final, X, y, n_repeats=3, random_state=0).importances_mean
    imp = [max(v, 0) for v in imp]
    imp = [v / sum(imp) for v in imp]  # share of total importance (adds up to 100%)
    plot_importance(list(X.columns), imp, OUT)
    top = sorted(zip(X.columns, imp), key=lambda t: -t[1])[:3]
    print("Top drivers:", ", ".join(f"{k} ({v:.0%})" for k, v in top))

    title("STEP 5: Renewable energy impact")
    actual_total = y.sum()
    pred_total = pred.sum()
    print(f"Actual clean energy produced   : {actual_total:,.0f} kWh")
    print(f"AI-predicted energy            : {pred_total:,.0f} kWh ({abs(pred_total-actual_total)/actual_total:.1%} difference)")
    print(f"CO2 avoided (at {CO2_KG_PER_KWH} kg/kWh)    : {actual_total * CO2_KG_PER_KWH / 1000:,.0f} tonnes")

    # The saved model is trained on all clean data, for the live forecast and dashboard.
    joblib.dump({"model": final, "features": list(X.columns)}, "models/solar_model.joblib")
    table.round(4).to_csv(f"{OUT}/model_scores.csv")
    holdout.round(4).to_csv(f"{OUT}/holdout_scores.csv")
    with open(f"{OUT}/results_summary.json", "w") as f:
        json.dump(
            {
                "best_model": best,
                "development_scores": table.loc[best].round(4).to_dict(),
                "holdout_months": list(HOLDOUT_MONTHS),
                "holdout_scores": holdout.loc[best].round(4).to_dict(),
                "outage_days_removed": n_days,
                "actual_energy_kwh": round(float(actual_total)),
                "predicted_energy_kwh": round(float(pred_total)),
            },
            f,
            indent=2,
        )
    print(f"\nDone. Charts, scores and the saved model are in '{OUT}/' and 'models/'.")


if __name__ == "__main__":
    main()
