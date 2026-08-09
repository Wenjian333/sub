from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent


def main() -> None:
    data = pd.read_csv(ROOT / "summary.csv")
    tasks = list(data["task"].drop_duplicates())
    models = list(data["model"].drop_duplicates())
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    width = 0.25
    positions = np.arange(len(tasks))
    for axis, metric, label in zip(
        axes,
        ["rmse", "mape", "r2"],
        ["RMSE", "MAPE (%)", "R²"],
    ):
        for index, model in enumerate(models):
            values = [
                float(
                    data[(data["task"] == task) & (data["model"] == model)][
                        metric
                    ].iloc[0]
                )
                for task in tasks
            ]
            axis.bar(positions + (index - 1) * width, values, width, label=model)
        axis.set_xticks(positions)
        axis.set_xticklabels(["Effluent", "Intermediate", "Dosage"], rotation=20)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print(ROOT / "figure.png")


if __name__ == "__main__":
    main()
