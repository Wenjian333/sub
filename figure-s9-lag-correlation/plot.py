from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent


def main() -> None:
    data = pd.read_csv(ROOT / "data.csv")
    data["datetime"] = pd.to_datetime(
        data["Date_S"].astype(str) + " " + data["Time_S"].astype(str),
        errors="coerce",
    )
    for column in ["jcsy_zd", "cdccszd_2_1"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data.loc[data[column] < 0, column] = np.nan
    data = data.dropna(subset=["datetime"]).set_index("datetime")
    data = data[["jcsy_zd", "cdccszd_2_1"]].resample("1min").mean()
    data = data.interpolate(method="time").ffill().bfill()
    data = data.loc["2024-06-05 00:00:00":"2024-06-25 23:59:00"]
    raw = data["jcsy_zd"].rolling(15, center=True, min_periods=1).mean()
    effluent = data["cdccszd_2_1"].rolling(15, center=True, min_periods=1).mean()
    lags = np.arange(361)
    correlations = np.array([raw.corr(effluent.shift(-lag)) for lag in lags])
    result = pd.DataFrame({"lag": lags, "correlation": correlations})
    result.to_csv(ROOT / "result.csv", index=False)
    best = int(lags[np.nanargmax(correlations)])
    value = float(np.nanmax(correlations))
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(lags, correlations, linewidth=2)
    axis.axvline(best, linestyle="--", linewidth=1)
    axis.scatter(best, value, s=35)
    axis.set_xlabel("Lag time (min)")
    axis.set_ylabel("Correlation coefficient")
    axis.annotate(
        f"Best lag = {best} min\nr = {value:.3f}",
        xy=(best, value),
        xytext=(best + 15, value),
        arrowprops={"arrowstyle": "->"},
    )
    figure.tight_layout()
    figure.savefig(ROOT / "figure.png", dpi=300)
    plt.close(figure)
    print("best lag", best, "correlation", round(value, 3))


if __name__ == "__main__":
    main()
