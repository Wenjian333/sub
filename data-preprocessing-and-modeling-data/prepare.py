from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parent
START = pd.Timestamp("2023-09-01 00:00:00")
STOP = pd.Timestamp("2024-04-01 00:00:00")
MAXGAP = 4
WINDOW = 11
MINSEGMENT = 8
SEED = 42

FEATURES = [
    "rawturbidity",
    "flow",
    "temperature",
    "ph",
    "oxygenconsumption",
    "conductivity",
    "totalphosphorus",
]
CANDIDATES = [*FEATURES, "ammonianitrogen", "dissolvedoxygen"]
TARGETS = ["dosage", "midturbidity", "effluentturbidity"]
VALUES = CANDIDATES + TARGETS

COLUMNMAP = {
    "jcsy_zd": "rawturbidity",
    "cdcjsll_2_1": "flow",
    "jcsy_sw": "temperature",
    "jcsy_ph": "ph",
    "jcsy_hyl": "oxygenconsumption",
    "jcsy_ddl": "conductivity",
    "jcsy_tp": "totalphosphorus",
    "jcsy_ad": "ammonianitrogen",
    "jcsy_rjy": "dissolvedoxygen",
    "cdcjfl_2_1": "dosage",
    "czzd_2": "midturbidity",
    "cdccszd_2_1": "effluentturbidity",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the minute-level preprocessing reported in Section 2.3."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh source.csv from MySQL using DBHOST, DBUSER and DBPASS.",
    )
    return parser.parse_args()


def download() -> pd.DataFrame:
    import pymysql

    required = ["DBHOST", "DBUSER", "DBPASS"]
    unset = [name for name in required if not os.getenv(name)]
    if unset:
        raise RuntimeError("Set database variables before refresh: " + ", ".join(unset))
    selected = [
        "TIMESTAMP(Date_S, Time_S) AS timestamp",
        *[f"`{source}` AS `{target}`" for source, target in COLUMNMAP.items()],
    ]
    sql = f"""
        SELECT {', '.join(selected)}
        FROM chart_all
        WHERE Date_S >= %s AND Date_S < %s
        ORDER BY Date_S, Time_S
    """
    connection = pymysql.connect(
        host=os.environ["DBHOST"],
        user=os.environ["DBUSER"],
        password=os.environ["DBPASS"],
        database=os.getenv("DBNAME", "rglr"),
        port=int(os.getenv("DBPORT", "3306")),
        charset="utf8mb4",
        autocommit=True,
    )
    try:
        frame = pd.read_sql_query(
            sql, connection, params=(START.date(), STOP.date())
        )
    finally:
        connection.close()
    frame.to_csv(ROOT / "source.csv", index=False)
    return frame


def readsource(refresh: bool) -> pd.DataFrame:
    path = ROOT / "source.csv"
    if refresh:
        frame = download()
    elif path.exists():
        frame = pd.read_csv(path)
    else:
        raise FileNotFoundError("Prepare source.csv first by running this script with --refresh.")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    for column in VALUES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def gapruns(mask: pd.Series) -> pd.DataFrame:
    groups = mask.ne(mask.shift(fill_value=False)).cumsum()
    records: list[dict[str, object]] = []
    for _, index in mask[mask].groupby(groups[mask]).groups.items():
        stamps = pd.DatetimeIndex(index)
        records.append(
            {
                "start": stamps.min(),
                "end": stamps.max(),
                "minutes": int(len(stamps)),
            }
        )
    return pd.DataFrame(records, columns=["start", "end", "minutes"])


def fillshort(series: pd.Series) -> tuple[pd.Series, int]:
    gapmask = series.isna()
    groups = gapmask.ne(gapmask.shift(fill_value=False)).cumsum()
    lengths = gapmask.groupby(groups).transform("sum")
    short = gapmask & lengths.le(MAXGAP)
    interpolated = series.interpolate(method="time", limit_area="inside")
    result = series.copy()
    result.loc[short] = interpolated.loc[short]
    return result, int((short & result.notna()).sum())


def removespikes(
    grid: pd.DataFrame, candidate: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleaned = grid.copy()
    records: list[dict[str, object]] = []
    for column in VALUES:
        series = cleaned[column]
        median = series.rolling(WINDOW, center=True, min_periods=5).median()
        residual = (series - median).abs()
        localmad = residual.rolling(WINDOW, center=True, min_periods=5).median()
        globalmad = float(np.nanmedian(residual.to_numpy()))
        if not np.isfinite(globalmad) or globalmad == 0:
            globalmad = float(np.nanmedian(np.abs(series - np.nanmedian(series))))
        if not np.isfinite(globalmad) or globalmad == 0:
            continue
        threshold = np.maximum(
            8 * 1.4826 * localmad,
            8 * 1.4826 * globalmad,
        )
        hampel = residual.gt(threshold)
        groups = hampel.ne(hampel.shift(fill_value=False)).cumsum()
        runlength = hampel.groupby(groups).transform("sum")
        spike = candidate & hampel & runlength.le(2)
        for stamp in series.index[spike.fillna(False)]:
            records.append(
                {
                    "timestamp": stamp,
                    "variable": column,
                    "value": float(series.loc[stamp]),
                    "localmedian": float(median.loc[stamp]),
                }
            )
        cleaned.loc[spike.fillna(False), column] = np.nan
    columns = ["timestamp", "variable", "value", "localmedian"]
    return cleaned, pd.DataFrame(records, columns=columns)


def rounded(value: object) -> object:
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        return round(float(value), 3)
    if isinstance(value, np.integer):
        return int(value)
    return value


def savejson(name: str, content: object) -> None:
    (ROOT / name).write_text(
        json.dumps(rounded(content), indent=2), encoding="utf-8"
    )


def main() -> None:
    raw = readsource(arguments().refresh)
    if raw.empty:
        raise RuntimeError("The selected interval contains 0 records.")

    rawrows = int(len(raw))
    invalidtimestamps = int(raw["timestamp"].isna().sum())
    raw = raw.dropna(subset=["timestamp"]).sort_values("timestamp")
    exactduplicates = int(raw.duplicated("timestamp").sum())
    raw["minute"] = raw["timestamp"].dt.floor("min")
    duplicateminuterows = int(raw.duplicated("minute", keep=False).sum())
    minute = raw.groupby("minute", sort=True)[VALUES].median()

    fullindex = pd.date_range(
        START, STOP - pd.Timedelta(minutes=1), freq="min"
    )
    grid = minute.reindex(fullindex)
    grid.index.name = "timestamp"
    observedminutes = int(grid.notna().any(axis=1).sum())
    fullyobservedminutes = int(grid.notna().all(axis=1).sum())
    initialgaprows = grid.isna().all(axis=1)
    gaps = gapruns(initialgaprows)

    physicalflags: dict[str, int] = {}
    for column in VALUES:
        invalid = grid[column].lt(0)
        if column == "ph":
            invalid = invalid | grid[column].gt(14)
        physicalflags[column] = int(invalid.fillna(False).sum())
        grid.loc[invalid.fillna(False), column] = np.nan

    present = grid.notna().any(axis=1)
    matrix = grid.loc[present, VALUES].copy()
    matrix = matrix.fillna(matrix.median())
    scaled = RobustScaler().fit_transform(matrix)
    detector = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=0.03,
        random_state=SEED,
        n_jobs=1,
    )
    labels = detector.fit_predict(scaled)
    candidate = pd.Series(False, index=grid.index)
    candidate.loc[matrix.index] = labels == -1
    candidatecount = int(candidate.sum())

    cleaned, spikes = removespikes(grid, candidate)
    interpolatedcounts: dict[str, int] = {}
    for column in VALUES:
        cleaned[column], interpolatedcounts[column] = fillshort(cleaned[column])

    complete = cleaned.dropna(subset=VALUES).copy()
    difference = complete.index.to_series().diff()
    complete["segment"] = difference.ne(pd.Timedelta(minutes=1)).cumsum().astype(int)
    segmentsizes = complete.groupby("segment").size()
    eligibleids = segmentsizes[segmentsizes.ge(MINSEGMENT)].index
    eligible = complete[complete["segment"].isin(eligibleids)].copy()

    count = len(eligible)
    firstcut = int(count * 0.6)
    secondcut = int(count * 0.8)
    eligible["split"] = "test"
    splitcolumn = eligible.columns.get_loc("split")
    eligible.iloc[:firstcut, splitcolumn] = "train"
    eligible.iloc[firstcut:secondcut, splitcolumn] = "validation"
    newsegment = (
        eligible.index.to_series().diff().ne(pd.Timedelta(minutes=1))
        | eligible["split"].ne(eligible["split"].shift())
    )
    eligible["segment"] = newsegment.cumsum().astype(int)

    output = eligible.reset_index()[
        ["timestamp", "segment", "split", *VALUES]
    ]
    dosecolumns = ["timestamp", "segment", "split", *FEATURES, "dosage"]
    midcolumns = [
        "timestamp", "segment", "split", *FEATURES, "dosage", "midturbidity"
    ]
    effluentcolumns = [
        "timestamp",
        "segment",
        "split",
        *FEATURES,
        "dosage",
        "effluentturbidity",
    ]
    output.to_csv(ROOT / "clean.csv", index=False, float_format="%.3f")
    output[dosecolumns].to_csv(
        ROOT / "dose.csv", index=False, float_format="%.3f"
    )
    output[midcolumns].to_csv(
        ROOT / "mid.csv", index=False, float_format="%.3f"
    )
    output[effluentcolumns].to_csv(
        ROOT / "effluent.csv", index=False, float_format="%.3f"
    )
    gaps.to_csv(ROOT / "gaps.csv", index=False)
    spikes.to_csv(ROOT / "spikes.csv", index=False, float_format="%.3f")

    train = output[output["split"] == "train"]
    tasks = {
        "dose": [*FEATURES, "dosage"],
        "mid": [*FEATURES, "dosage", "midturbidity"],
        "effluent": [*FEATURES, "dosage", "effluentturbidity"],
    }
    minmax = {
        task: {
            column: {
                "min": float(train[column].min()),
                "max": float(train[column].max()),
            }
            for column in columns
        }
        for task, columns in tasks.items()
    }
    savejson("minmax.json", minmax)

    splits = output.groupby("split", sort=False).agg(
        rows=("timestamp", "size"),
        start=("timestamp", "min"),
        end=("timestamp", "max"),
    )
    splitreport = {
        split: {
            "rows": int(row["rows"]),
            "start": row["start"].isoformat(sep=" "),
            "end": row["end"].isoformat(sep=" "),
        }
        for split, row in splits.iterrows()
    }
    longgaps = gaps[gaps["minutes"] > MAXGAP]
    report = {
        "interval": {
            "start": START.isoformat(sep=" "),
            "endexclusive": STOP.isoformat(sep=" "),
            "expectedminutes": int(len(fullindex)),
        },
        "source": {
            "rawrows": rawrows,
            "invalidtimestamps": invalidtimestamps,
            "exactduplicatetimestamps": exactduplicates,
            "duplicateminuterows": duplicateminuterows,
            "observedminutes": observedminutes,
            "fullyobservedminutes": fullyobservedminutes,
            "availabilitypercent": 100 * observedminutes / len(fullindex),
        },
        "quality": {
            "gapminutes": int(initialgaprows.sum()),
            "gapruns": int(len(gaps)),
            "longgapruns": int(len(longgaps)),
            "longgapminutes": int(longgaps["minutes"].sum()),
            "physicalflags": physicalflags,
            "isolationforestcandidates": candidatecount,
            "replacedspikecells": int(len(spikes)),
            "interpolatedcells": interpolatedcounts,
            "completeafterprocessing": int(len(complete)),
            "eligibleaftersegmentfilter": int(len(eligible)),
            "segmentsbeforefilter": int(len(segmentsizes)),
            "segmentsafterfilter": int(eligible["segment"].nunique()),
            "minimumsegmentminutes": MINSEGMENT,
        },
        "split": splitreport,
        "settings": {
            "shortgapmaximumminutes": MAXGAP,
            "isolationforestcontamination": 0.03,
            "isolationforesttrees": 200,
            "randomseed": SEED,
            "splitratio": [0.6, 0.2, 0.2],
        },
    }
    savejson("report.json", report)
    quality = [
        {"metric": "rawrows", "value": rawrows},
        {"metric": "expectedminutes", "value": len(fullindex)},
        {"metric": "observedminutes", "value": observedminutes},
        {
            "metric": "availabilitypercent",
            "value": round(100 * observedminutes / len(fullindex), 3),
        },
        {"metric": "isolationforestcandidates", "value": candidatecount},
        {"metric": "replacedspikecells", "value": len(spikes)},
        {"metric": "completeafterprocessing", "value": len(complete)},
        {"metric": "eligibleaftersegmentfilter", "value": len(eligible)},
    ]
    pd.DataFrame(quality).to_csv(ROOT / "quality.csv", index=False)
    print(json.dumps(rounded(report), indent=2))


if __name__ == "__main__":
    main()
