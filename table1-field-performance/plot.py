from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent


def main() -> None:
    data = pd.read_csv(ROOT / "table.csv")
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for year, group in data.groupby("year"):
        label = str(year)
        axes[0].errorbar(group["month"], group["mean"], yerr=group["sd"], marker="o", label=label)
        axes[1].plot(group["month"], group["dosage"], marker="o", label=label)
        axes[2].plot(group["month"], group["ratio"], marker="o", label=label)
    axes[0].set_ylabel("Effluent turbidity (NTU)")
    axes[1].set_ylabel("Coagulant dosage")
    axes[2].set_ylabel("Exceedance ratio (%)")
    for axis in axes:
        axis.set_xlabel("Month")
        axis.set_xticks([7, 8, 9, 10, 11])
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print(ROOT / "figure.png")


if __name__ == "__main__":
    main()
