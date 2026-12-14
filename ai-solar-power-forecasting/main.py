"""AI-Powered Solar Power Forecasting (Renewable Energy).

Usage:  python main.py
"""
import json
import os

import joblib

from src.data_loader import TARGET, flag_outage_days, load_data
from src.features import build_features
from src.models import cross_validate_all, train_final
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


def title(text):
    print("\n" + "=" * 64 + f"\n{text}\n" + "=" * 64)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    title("STEP 1: Load and clean the data")
    df = load_data()
    outage = flag_outage_days(df)
    n_days = outage.sum() // 24
    print(f"Rows            : {len(df)} hours ({df['time'].min():%d %b %Y} to {df['time'].max():%d %b %Y})")
    print(f"Peak output     : {df[TARGET].max():,.0f}")
    print(f"Night hours     : {(df[TARGET] == 0).mean():.0%} of the year produce zero power")
    print(f"Suspected outage: {n_days} sunny days with ~zero output -> removed from training")
    plot_data_quality(df, outage, OUT)

    clean = df[~outage].reset_index(drop=True)
    y = clean[TARGET]

    title("STEP 2: Build features (time of day, season, nearby sunlight)")
    X = build_features(clean)
    print(f"{X.shape[1]} features: {', '.join(X.columns)}")

    title("STEP 3: Train 3 AI models and test on months they have never seen")
    months = clean["time"].dt.month
    table, oof = cross_validate_all(X, y, months)
    print(table.round(3).to_string())
    plot_model_comparison(table, OUT)

    best = table.drop(index="Baseline (always the average)")["R2"].idxmax()
    print(f"\nBest model: {best}")

    title("STEP 4: Charts")
    pred = oof[best]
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

    joblib.dump({"model": final, "features": list(X.columns)}, "models/solar_model.joblib")
    table.round(4).to_csv(f"{OUT}/model_scores.csv")
    with open(f"{OUT}/results_summary.json", "w") as f:
        json.dump(
            {
                "best_model": best,
                "scores": table.loc[best].round(4).to_dict(),
                "outage_days_removed": int(n_days),
                "actual_energy_kwh": round(float(actual_total)),
                "predicted_energy_kwh": round(float(pred_total)),
            },
            f,
            indent=2,
        )
    print(f"\nDone. Charts, scores and the saved model are in '{OUT}/' and 'models/'.")


if __name__ == "__main__":
    main()
