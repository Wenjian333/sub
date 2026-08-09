from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from model import DA_RNN
from whale import Whale


ROOT = Path(__file__).resolve().parent
TARGETS = {
    "effluent": "cdccszd_2_1",
    "mid": "czzd_2",
    "dose": "jfl",
}


def parseargs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TARGETS)
    parser.add_argument("--population", type=int, default=3)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=150)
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

    def objective(steps: float, encoder: float, decoder: float) -> float:
        model = DA_RNN(
            inputs,
            target,
            int(round(steps)),
            int(round(encoder)),
            int(round(decoder)),
            128,
            0.001,
            args.epochs,
        )
        model.fit()
        prediction = model.test() + targetmean
        truth = model.y[model.train_timesteps :] + targetmean
        return float(np.mean((truth - prediction) ** 2))

    optimizer = Whale(
        objective,
        [(5, 10), (32, 128), (32, 128)],
        population=args.population,
        generations=args.generations,
    )
    best = optimizer.run()
    history = pd.DataFrame(optimizer.history)
    history.to_csv(ROOT / f"{args.task}history.csv", index=False)
    print("best", [int(round(value)) for value in best])


if __name__ == "__main__":
    main()
