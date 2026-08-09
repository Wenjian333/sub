from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd
import torch

from model import DA_RNN


ROOT = Path(__file__).resolve().parent
FEATURES = ["hyl", "pH", "ad", "rjy", "sw", "ddl", "yszd", "zl", "jcll"]
SELECTED = ["zl", "ddl", "hyl", "pH", "sw", "jcll", "yszd"]


def parseargs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "rainfallevent.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "model.pth")
    parser.add_argument("--scaler", type=Path, default=ROOT / "scaler.save")
    parser.add_argument("--start", type=int, default=17000)
    parser.add_argument("--stop", type=int, default=17250)
    parser.add_argument("--output", type=Path, default=ROOT / "attentionweights.csv")
    return parser.parse_args()


def smooth(values: np.ndarray, window: int = 7) -> np.ndarray:
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def attention(
    data: pd.DataFrame,
    model: DA_RNN,
    scaler: object,
    start: int,
    stop: int,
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
    args = parseargs()
    model = torch.load(args.model, map_location="cpu")
    scaler = joblib.load(args.scaler)
    data = pd.read_csv(args.data)
    records = []
    for eventindex, event in enumerate(np.array_split(data, 3), start=1):
        values = attention(event.reset_index(drop=True), model, scaler, args.start, args.stop)
        for feature, row in zip(SELECTED, values):
            for sample, value in enumerate(row):
                records.append(
                    {
                        "event": eventindex,
                        "feature": feature,
                        "sample": sample,
                        "attention": float(value),
                    }
                )
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
