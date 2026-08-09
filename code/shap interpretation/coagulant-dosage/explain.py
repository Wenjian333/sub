from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent
TARGET = "jfl"
FEATURES = ["hyl", "pH", "sw", "ddl", "yszd", "zl", "jcll"]
MAX_SHAP_SAMPLES = 1000

FEATURE_NAME_MAP = {
    "yszd": "Raw water turbidity",
    "sw": "Water temperature",
    "jcll": "Influent flow rate",
    "pH": "pH",
    "ddl": "Electrical conductivity",
    "zl": "Total phosphorus",
    "hyl": "Oxygen consumption",
    "jfl": "Coagulant dosage",
}


def parseargs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data.csv")
    parser.add_argument("--samples", type=int, default=MAX_SHAP_SAMPLES)
    return parser.parse_args()


def displayname(name: str) -> str:
    return FEATURE_NAME_MAP.get(name, name)


def loaddata(path: Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    frame = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"The CSV file must contain columns: {missing}.")
    frame = frame[required].dropna().reset_index(drop=True)
    return frame[FEATURES].copy(), frame[TARGET].copy(), FEATURES


def trainsurrogate(xtrain: pd.DataFrame, ytrain: pd.Series) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(xtrain, ytrain)
    return model


def shapimportance(model: XGBRegressor, xsample: pd.DataFrame) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(xsample)
    return pd.DataFrame(
        {
            "feature": xsample.columns,
            "featuredisplay": [displayname(name) for name in xsample.columns],
            "meanabsshap": np.abs(values).mean(axis=0),
        }
    ).sort_values("meanabsshap", ascending=False)


def main() -> None:
    args = parseargs()
    x, y, features = loaddata(args.data)
    split = int(len(x) * 0.7)
    model = trainsurrogate(x.iloc[:split], y.iloc[:split])
    xsample = x.iloc[split:].head(args.samples).copy()
    importance = shapimportance(model, xsample)
    print("Target:", displayname(TARGET))
    print("Features:", ", ".join(displayname(name) for name in features))
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
