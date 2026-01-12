import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd
import joblib
import shap

DATA = Path("data/processed/train.parquet")
MODEL = Path("data/results/model_xgb.joblib")

def main():
    df = pd.read_parquet(DATA).sample(50000, random_state=42)

    X = df.drop(columns=["label", "machineID", "datetime"])
    model = joblib.load(MODEL)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    shap.summary_plot(shap_values, X, show=False)

if __name__ == "__main__":
    main()
