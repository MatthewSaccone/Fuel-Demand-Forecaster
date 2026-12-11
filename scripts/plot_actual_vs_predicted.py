"""Plot actual weekly demand against the four fixed-fit model forecasts.

Reads the aligned test predictions written by final.ipynb (Section 5.5) and
writes report/figures/actual_vs_predicted.pdf. Run from the repository root:

    python scripts/plot_actual_vs_predicted.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

PREDICTIONS = Path("outputs/comparison/predictions.csv")
OUTPUT = Path("report/figures/actual_vs_predicted.pdf")

# Same model colors as the other report figures (final.ipynb Section 5.5).
MODELS = {
    "XGBoost": ("XGBoost", "#1f77b4"),
    "Random Forest": ("Random Forest", "#2ca02c"),
    "LSTM (fixed tuned)": ("LSTM", "#9467bd"),
    "SVR": ("SVR", "#d62728"),
}
SHOCK = ("2020-03-01", "2020-07-31")  # the 22 weeks excluded in the sensitivity check
ZOOM = ("2020-01-03", "2020-12-25")


def draw(ax, data, markers):
    ax.plot(data.index, data["actual"], color="black", linewidth=1.4, label="Actual",
            marker="o" if markers else None, markersize=2.5, zorder=3)
    for column, (label, color) in MODELS.items():
        ax.plot(data.index, data[column], color=color, linewidth=0.9, label=label,
                marker="o" if markers else None, markersize=2, alpha=0.9)
    ax.set_ylabel("Demand (thousand bbl/day)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    predictions = pd.read_csv(PREDICTIONS, parse_dates=["date"], index_col="date")

    fig, (full, zoom) = plt.subplots(2, 1, figsize=(7.0, 4.2),
                                     gridspec_kw={"height_ratios": [1, 1]})
    draw(full, predictions, markers=False)
    full.axvspan(pd.Timestamp(SHOCK[0]), pd.Timestamp(SHOCK[1]), color="#eeeeee", zorder=0)
    full.set_title("(a) Full test period, March 2019 to December 2025", fontsize=8, loc="left")
    full.xaxis.set_major_locator(mdates.YearLocator())
    full.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    draw(zoom, predictions.loc[ZOOM[0]:ZOOM[1]], markers=True)
    zoom.set_title("(b) 2020 only", fontsize=8, loc="left")
    zoom.xaxis.set_major_locator(mdates.MonthLocator())
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    handles, labels = full.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
