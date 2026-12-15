"""STEP 4 - Charts saved to outputs/."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORANGE, BLUE, GREEN, GREY, RED = "#f28e2b", "#1f77b4", "#2e8b57", "#8c8c8c", "#d62728"


def _save(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=140)
    plt.close(fig)


def plot_data_quality(df, outage_mask, outdir):
    daily = df.assign(out=outage_mask).groupby(df["time"].dt.date).agg(
        prod=("SystemProduction", "sum"), out=("out", "max")
    )
    fig, ax = plt.subplots(figsize=(11, 4))
    days = pd.to_datetime(daily.index)
    ax.bar(days, daily["prod"] / 1000, color=ORANGE, width=1.0)
    for i, d in enumerate(days[daily["out"].values]):
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color=RED, alpha=0.35,
                   label="Suspected outage (sunny but ~zero output)" if i == 0 else None)
    ax.set_title("Data check: daily solar production")
    ax.set_ylabel("Energy per day (thousand units)")
    ax.legend(loc="upper left")
    _save(fig, "1_data_quality.png", outdir)


def plot_model_comparison(table, outdir):
    """Daylight-hours scores. Grey bars are simple baselines, coloured bars are models."""
    t = table.drop(index="Baseline (always the average)")  # R2 below 0, off the chart
    model_colors = {"Linear Regression": BLUE, "Random Forest": GREEN, "Gradient Boosting": ORANGE}
    labels = [n.replace("Baseline ", "").strip("()").capitalize() if n.startswith("Baseline") else n
              for n in t.index]
    cols = [model_colors.get(n, GREY) for n in t.index]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    b1 = axes[0].bar(labels, t["Day R2"], color=cols)
    axes[0].bar_label(b1, fmt="%.2f", padding=3)
    axes[0].set_title("Accuracy in daylight hours (R2) - higher is better")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=20)
    b2 = axes[1].bar(labels, t["Day nMAE"] * 100, color=cols)
    axes[1].bar_label(b2, fmt="%.0f%%", padding=3)
    axes[1].set_title("Average error as % of average output - lower is better")
    axes[1].set_ylim(0, t["Day nMAE"].max() * 100 * 1.2)
    axes[1].tick_params(axis="x", rotation=20)
    _save(fig, "2_model_comparison.png", outdir)


def plot_week(df, y, pred, outdir, start="2017-06-12", days=7):
    s = pd.Timestamp(start)
    m = (df["time"] >= s) & (df["time"] < s + pd.Timedelta(days=days))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(df.loc[m, "time"], y[m], color=ORANGE, alpha=0.45, label="Actual")
    ax.plot(df.loc[m, "time"], pred[m], color=BLUE, lw=2, label="AI prediction")
    ax.set_title("One summer week: actual vs AI prediction (month never seen in training)")
    ax.set_ylabel("Power output")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "3_week_actual_vs_predicted.png", outdir)


def plot_scatter(y, pred, outdir):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, pred, s=6, alpha=0.3, color=BLUE)
    lim = max(y.max(), pred.max())
    ax.plot([0, lim], [0, lim], color=RED, ls="--", label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs actual (all hours)")
    ax.legend()
    _save(fig, "4_predicted_vs_actual.png", outdir)


def plot_monthly(df, y, pred, outdir):
    m = df["time"].dt.month
    a = y.groupby(m).sum() / 1000
    p = pd.Series(pred, index=y.index).groupby(m).sum() / 1000
    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x - 0.2, a.reindex(x).fillna(0), 0.4, color=ORANGE, label="Actual")
    ax.bar(x + 0.2, p.reindex(x).fillna(0), 0.4, color=BLUE, label="AI prediction")
    ax.set_xticks(x)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Monthly energy: actual vs AI prediction (outage days excluded)")
    ax.set_ylabel("Energy (thousand units)")
    ax.legend()
    _save(fig, "5_monthly_energy.png", outdir)


def plot_importance(names, values, outdir):
    order = np.argsort(values)[-10:]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(np.array(names)[order], np.array(values)[order], color=GREEN)
    ax.set_title("What does the AI use to predict solar power? (top 10)")
    ax.set_xlabel("Share of total importance")
    _save(fig, "6_feature_importance.png", outdir)
