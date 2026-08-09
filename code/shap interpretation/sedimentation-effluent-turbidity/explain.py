from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent
TARGET = "cdccszd_2_1"
EXCLUDED_FEATURES = {"jcsy_ad", "jcsy_rjy"}
MAX_SHAP_SAMPLES = 1000

FEATURE_NAME_MAP = {
    "jcsy_hyl": "Oxygen consumption",
    "jcsy_ph": "pH",
    "jcsy_ad": "Ammonia nitrogen",
    "jcsy_rjy": "Dissolved oxygen",
    "jcsy_sw": "Water temperature",
    "jcsy_ddl": "Electrical conductivity",
    "jcsy_zd": "Raw water turbidity",
    "jcsy_tp": "Total phosphorus",
    "cdcjsll_2_1": "Influent flow rate",
    "cdccszd_2_1": "Sedimentation effluent turbidity",
    "cdcjfl_2_1": "Coagulant dosage",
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
    if TARGET not in frame.columns:
        raise ValueError(f"The CSV file must contain target column '{TARGET}'.")
    features = [name for name in frame.columns if name != TARGET and name not in EXCLUDED_FEATURES]
    frame = frame[features + [TARGET]].dropna().reset_index(drop=True)
    return frame[features].copy(), frame[TARGET].copy(), features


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
