from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn.preprocessing import MinMaxScaler

from model import DA_RNN
from whale import Whale


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
TARGETS = {
    "effluent": "cdccszd_2_1",
    "mid": "czzd_2",
    "dose": "jfl",
}


def parseargs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TARGETS)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parseargs()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    data = pd.read_csv(ROOT / f"{args.task}.csv")
    targetname = TARGETS[args.task]
    target = data[targetname].to_numpy(dtype=float)
    inputs = data.drop(columns=[targetname]).to_numpy(dtype=float)
    inputs = MinMaxScaler().fit_transform(inputs)
    targetmean = float(np.mean(target[: int(len(target) * 0.7)]))

    def objective(encoder: float, decoder: float, steps: float, batch: float) -> float:
        model = DA_RNN(
            inputs,
            target,
            int(round(steps)),
            int(round(encoder)),
            int(round(decoder)),
            int(round(batch)),
            0.001,
            args.epochs,
        )
        model.fit()
        prediction = model.test() + targetmean
        truth = model.y[model.train_timesteps :] + targetmean
        return float(np.mean((truth - prediction) ** 2))

    optimizer = Whale(
        objective,
        [(32, 128), (32, 128), (5, 10), (32, 32)],
        population=3,
        generations=args.generations,
    )
    best = optimizer.run()
    history = pd.DataFrame(optimizer.history)
    history.to_csv(ROOT / f"{args.task}history.csv", index=False)
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(history["generation"], history["fitness"], marker="o")
    axis.set_xlabel("Generation")
    axis.set_ylabel("Best MSE")
    figure.tight_layout()
    figure.savefig(ROOT / f"{args.task}.png", dpi=300)
    plt.close(figure)
    print("best", [int(round(value)) for value in best])


if __name__ == "__main__":
    main()
