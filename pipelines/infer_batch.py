import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd
import joblib

MODEL = Path("data/results/model_xgb.joblib")
DATA = Path("data/processed/dataset.parquet")
OUT = Path("data/results/scored.parquet")

THRESHOLD = 0.15

def main():
    df = pd.read_parquet(DATA)
    model = joblib.load(MODEL)

    X = df.drop(columns=["label", "machineID", "datetime"])
    proba = model.predict_proba(X)[:, 1]

    df["risk_score"] = proba
    df["alert"] = (proba >= THRESHOLD).astype(int)

    df.to_parquet(OUT)
    print("✓ Batch inference done")

if __name__ == "__main__":
    main()
