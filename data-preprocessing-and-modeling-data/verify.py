from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "train": 175373,
    "validation": 58458,
    "test": 58458,
}


def main() -> None:
    for name in ["clean", "dose", "mid", "effluent"]:
        data = pd.read_csv(ROOT / f"{name}.csv", parse_dates=["timestamp"])
        duplicates = int(data["timestamp"].duplicated().sum())
        nanvalues = int(data.isna().sum().sum())
        print(name, "rows", len(data), "duplicates", duplicates, "nanvalues", nanvalues)
        assert len(data) == 292289
        assert data["timestamp"].is_monotonic_increasing
        assert duplicates == 0
        assert nanvalues == 0

    clean = pd.read_csv(ROOT / "clean.csv")
    assert clean.groupby("split", sort=False).size().to_dict() == EXPECTED
    print("verification passed")


if __name__ == "__main__":
    main()
