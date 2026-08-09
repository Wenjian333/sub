from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
TASKS = [
    ("sedimentation-effluent-turbidity", "Sedimentation effluent turbidity", "Turbidity (NTU)"),
    ("mid-sedimentation-turbidity", "Mid-sedimentation turbidity", "Turbidity (NTU)"),
    ("coagulant-dosage", "Coagulant dosage", "Dosage"),
]


def main() -> None:
    figure, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    for axis, (folder, title, ylabel) in zip(axes, TASKS):
        data = pd.read_csv(ROOT / folder / "predictions.csv")
        axis.plot(data.iloc[:, 0], label="Observed", linewidth=0.7)
        axis.plot(data.iloc[:, 1], label="Predicted", linewidth=0.7)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("Sample")
        axis.legend(frameon=False, ncol=2)
    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print(ROOT / "figure.png")


if __name__ == "__main__":
    main()
