import sys
from pathlib import Path

# Add project root to PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd
import numpy as np
from config import WINDOWS, FAILURE_HORIZON

IN_DIR = Path("data/processed")
OUT_DIR = Path("data/processed")

SENSORS = ["volt", "rotate", "pressure", "vibration"]

def build_features(df):
    df = df.sort_values("datetime")
    df = df.set_index("datetime")

    out = []

    for w in WINDOWS:
        rolled = df[SENSORS].rolling(w)

        out.append(rolled.mean().add_suffix(f"_mean_{w}h"))
        out.append(rolled.std().add_suffix(f"_std_{w}h"))
        out.append(rolled.max().add_suffix(f"_max_{w}h"))
        out.append(rolled.min().add_suffix(f"_min_{w}h"))

    feats = pd.concat(out, axis=1)
    return feats.reset_index()

def build_labels(timestamps, failure_times):
    return timestamps.apply(
        lambda t: int(
            ((failure_times > t) &
             (failure_times <= t + pd.Timedelta(hours=FAILURE_HORIZON))
            ).any()
        )
    )

def main():
    telemetry = pd.read_parquet(IN_DIR / "telemetry.parquet")
    failures = pd.read_parquet(IN_DIR / "failures.parquet")

    blocks = []

    for mid, df in telemetry.groupby("machineID"):
        feats = build_features(df)

        f_times = failures.loc[
            failures.machineID == mid, "datetime"
        ]

        feats["label"] = build_labels(feats["datetime"], f_times)
        feats["machineID"] = mid

        feats = feats.dropna()
        blocks.append(feats)

    dataset = pd.concat(blocks, ignore_index=True)
    dataset.to_parquet(OUT_DIR / "dataset.parquet")

    print("✓ Dataset ready")
    print("Shape:", dataset.shape)
    print("Positive rate:", dataset.label.mean())

if __name__ == "__main__":
    main()
