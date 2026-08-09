from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent


def main() -> None:
    turbidity = pd.read_excel(ROOT / "turbidity.xlsx")
    dosage = pd.read_excel(ROOT / "dosage.xlsx")
    figure, axes = plt.subplots(2, 1, figsize=(10, 6.5), constrained_layout=True)

    axes[0].plot(turbidity["Phase II"], linewidth=0.8, label="Phase II")
    axes[0].plot(turbidity["Phase III"], linewidth=0.8, label="Phase III")
    axes[0].axhline(0.8, color="red", linestyle="--", linewidth=0.8, label="Setpoint")
    rawcolumn = next(column for column in turbidity.columns if "Raw" in column)
    secondary = axes[0].twinx()
    secondary.plot(turbidity[rawcolumn], color="black", linewidth=0.6, alpha=0.7)
    axes[0].set_ylabel("Effluent turbidity (NTU)")
    secondary.set_ylabel("Raw water turbidity (NTU)")
    axes[0].legend(frameon=False, ncol=3)

    phase2 = next(column for column in dosage.columns if column.lower() == "phase ii coagulant dosage")
    phase3 = next(column for column in dosage.columns if column.lower() == "phase iii coagulant dosage")
    axes[1].plot(dosage[phase2], linewidth=0.8, label="Phase II")
    axes[1].plot(dosage[phase3], linewidth=0.8, label="Phase III")
    axes[1].set_ylabel("Coagulant dosage (mg/L)")
    axes[1].set_xlabel("Sample")
    axes[1].legend(frameon=False)

    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print(ROOT / "figure.png")


if __name__ == "__main__":
    main()
