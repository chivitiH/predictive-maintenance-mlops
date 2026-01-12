import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd

DATA = Path("data/processed/dataset.parquet")
OUT = Path("data/processed")

TRAIN_RATIO = 0.8

def main():
    df = pd.read_parquet(DATA)

    df = df.sort_values("datetime")

    split_idx = int(len(df) * TRAIN_RATIO)

    train = df.iloc[:split_idx]
    valid = df.iloc[split_idx:]

    train.to_parquet(OUT / "train.parquet")
    valid.to_parquet(OUT / "valid.parquet")

    print("✓ Temporal split done")
    print("Train shape:", train.shape)
    print("Valid shape:", valid.shape)
    print("Train positive rate:", train.label.mean())
    print("Valid positive rate:", valid.label.mean())

if __name__ == "__main__":
    main()
