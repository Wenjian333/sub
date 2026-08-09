from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from model import DA_RNN


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
FEATURES = ["hyl", "pH", "ad", "rjy", "sw", "ddl", "yszd", "zl", "jcll"]
SELECTED = ["zl", "ddl", "hyl", "pH", "sw", "jcll", "yszd"]
LABELS = [
    "Total phosphorus",
    "Electrical conductivity",
    "Oxygen consumption",
    "pH",
    "Water temperature",
    "Influent flow rate",
    "Raw water turbidity",
]
EVENTS = [("eventa.csv", "a"), ("eventb.csv", "b"), ("eventc.csv", "c")]


def smooth(values: np.ndarray, window: int = 7) -> np.ndarray:
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def attention(
    data: pd.DataFrame,
    model: DA_RNN,
    scaler: object,
    start: int = 17000,
    stop: int = 17250,
) -> np.ndarray:
    inputs = scaler.transform(data[FEATURES].to_numpy(dtype=float))
    target = data["jfl"].to_numpy(dtype=float)
    targetmean = float(np.mean(target[: model.train_timesteps]))
    centered = target - targetmean
    indices = np.arange(start, stop)
    windows = np.stack([inputs[index - model.T : index - 1] for index in indices])
    history = np.stack([centered[index - model.T : index - 1] for index in indices])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.device = device
    model.Encoder.to(device)
    model.Decoder.to(device)
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(windows).float().to(device)
        _, _, weights = model.Encoder(tensor, return_attn=True)
        historytensor = torch.from_numpy(history).float().to(device)
        model.Decoder(model.Encoder(tensor)[1], historytensor)
    meanweights = weights.detach().cpu().numpy().mean(axis=1)
    selected = [FEATURES.index(name) for name in SELECTED]
    heatmap = meanweights[:, selected].T
    return np.vstack([smooth(row) for row in heatmap])


def main() -> None:
    model = torch.load(ROOT / "model.pth", map_location="cpu")
    scaler = joblib.load(ROOT / "scaler.save")
    figure, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    image = None
    for axis, (filename, panel) in zip(axes, EVENTS):
        data = pd.read_csv(ROOT / filename)
        values = attention(data, model, scaler)
        image = axis.imshow(values, aspect="auto", origin="lower", cmap="YlGn")
        axis.set_yticks(np.arange(len(LABELS)))
        axis.set_yticklabels(LABELS)
        axis.set_ylabel(f"({panel})")
        axis.set_xlabel("Event sample")
    if image is not None:
        figure.colorbar(image, ax=axes, label="Input attention weight", shrink=0.8)
    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print(ROOT / "figure.png")


if __name__ == "__main__":
    main()
