import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, mixed_precision
from sklearn.metrics import roc_auc_score, recall_score
import joblib

# ---------------- CONFIG ----------------
BATCH_START = 256
BATCH_MAX = 2048
EPOCHS = 6
LR = 1e-3

SEQ_FILE = Path("data/processed/sequences_72h_with_meta.npz")
OUT_DIR = Path("data/results")
OUT_DIR.mkdir(exist_ok=True)
# ----------------------------------------

mixed_precision.set_global_policy("mixed_float16")

def build_model():
    inp = layers.Input(shape=(72, 4))

    x = layers.Conv1D(64, 5, activation="relu", padding="same")(inp)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(256, 3, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    model = models.Model(inp, out)
    return model

def main():
    print("Loading sequences...")
    data = np.load(SEQ_FILE)
    X = data["X"]
    y = data["y"]

    split = int(len(X) * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="binary_crossentropy",
        metrics=[]
    )

    batch = BATCH_START
    while batch <= BATCH_MAX:
        print(f"Training with batch size {batch}")
        model.fit(
            X_tr,
            y_tr,
            batch_size=batch,
            epochs=EPOCHS,
            verbose=2
        )
        batch *= 2

    print("Evaluating...")
    # Save validation indices

    val_idx = np.arange(split, len(X))

    np.save(OUT_DIR / "cnn_valid_idx.npy", val_idx)

    proba = model.predict(X_va, batch_size=2048).ravel()
    pred = (proba >= 0.5).astype(int)

    print("CNN VALIDATION")
    print("AUC   :", roc_auc_score(y_va, proba))
    print("Recall:", recall_score(y_va, pred))

    model.save(OUT_DIR / "model_cnn.keras")
    np.save(OUT_DIR / "cnn_valid_proba.npy", proba)
    np.save(OUT_DIR / "cnn_valid_y.npy", y_va)

    print("✓ CNN model saved")

if __name__ == "__main__":
    main()
