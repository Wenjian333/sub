from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
VARIABLES = [
    ("cdcjsll_2_1", "Influent flow rate (m³/h)"),
    ("jcsy_zd", "Raw water turbidity (NTU)"),
    ("jcsy_sw", "Water temperature (°C)"),
    ("jcsy_ph", "pH"),
    ("jcsy_ddl", "Electrical conductivity (μS/cm)"),
    ("jcsy_tp", "Total phosphorus (mg/L)"),
    ("jcsy_hyl", "Oxygen consumption (mg/L)"),
]


def main() -> None:
    data = pd.read_csv(ROOT / "data.csv", parse_dates=["plotdate"])
    figure, axes = plt.subplots(4, 2, figsize=(10.8, 10.6))
    axes = axes.ravel()
    colors = {2024: "#4C78A8", 2025: "#F58518"}
    ticks = [pd.Timestamp(f"2000-{month:02d}-01") for month in range(7, 12)]
    for index, (column, label) in enumerate(VARIABLES):
        axis = axes[index]
        for year in [2024, 2025]:
            part = data[data["year"] == year].sort_values("plotdate")
            axis.plot(part["plotdate"], part[column], color=colors[year], linewidth=1, label=str(year))
        axis.set_ylabel(label)
        axis.set_xticks(ticks)
        axis.set_xticklabels(["07-01", "08-01", "09-01", "10-01", "11-01"])
        axis.text(-0.12, 1.03, f"({chr(97 + index)})", transform=axis.transAxes, fontweight="bold")
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=True)
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print(ROOT / "figure.png")


if __name__ == "__main__":
    main()
