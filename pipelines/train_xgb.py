import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, recall_score

DATA_DIR = Path("data/processed")
OUT_DIR = Path("data/results")
OUT_DIR.mkdir(exist_ok=True)

FEATURE_EXCLUDE = ["label", "machineID", "datetime"]

def main():
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    valid = pd.read_parquet(DATA_DIR / "valid.parquet")

    X_tr = train.drop(columns=FEATURE_EXCLUDE)
    y_tr = train["label"]

    X_va = valid.drop(columns=FEATURE_EXCLUDE)
    y_va = valid["label"]

    model = XGBClassifier(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        scale_pos_weight=(len(y_tr) / y_tr.sum()),
        random_state=42
    )

    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_va)[:, 1]
    pred = (proba > 0.5).astype(int)

    print("XGBoost VALIDATION")
    print("AUC   :", roc_auc_score(y_va, proba))
    print("Recall:", recall_score(y_va, pred))

    joblib.dump(model, OUT_DIR / "model_xgb.joblib")
    import numpy as np

    np.save(OUT_DIR / "xgb_valid_proba.npy", proba)

    np.save(OUT_DIR / "xgb_valid_y.npy", y_va.values)

    print("✓ Model saved")

if __name__ == "__main__":
    main()
