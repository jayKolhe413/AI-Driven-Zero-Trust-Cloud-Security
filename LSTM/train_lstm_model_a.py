"""
train_lstm_model_a.py — Predictive LSTM (Model A) - Streamlined for Smaller Datasets
"""

import argparse
import json
import os
import pickle
import sys
import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks
except ImportError:
    sys.exit("[error] TensorFlow not found. pip install tensorflow>=2.13")

print(f"[init] TensorFlow {tf.__version__}")

from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score, precision_score, recall_score
)

COL_ACTION_ID = 0

# ── Data Loading (Now fully in RAM) ──────────────────────────────────────────
def load_data(data_dir: str):
    def p(name): return os.path.join(data_dir, name)
    print(f"[load] Loading dataset into memory from {data_dir}/ ...")

    # We load without mmap_mode to put it directly in RAM for speed
    X_train = np.load(p("X_train.npy"))
    y_train = np.load(p("y_train.npy"))
    X_val   = np.load(p("X_val.npy"))
    y_val   = np.load(p("y_val.npy"))
    X_test  = np.load(p("X_test.npy"))
    y_test  = np.load(p("y_test.npy"))

    with open(p("action_encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)

    n_classes = len(encoder.classes_) + 1
    print(f"[load] Loaded shapes → train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, encoder, n_classes


def make_next_action_targets(X: np.ndarray) -> tuple:
    # Model A predicts the LAST action in the window based on the PREVIOUS 49
    X_in = X[:, :-1, :]
    y_next = X[:, -1, COL_ACTION_ID].astype(np.int32)
    return X_in, y_next


# ── Model Definition ─────────────────────────────────────────────────────────
def build_model(seq_len: int, n_features: int, n_classes: int) -> keras.Model:
    inp = keras.Input(shape=(seq_len, n_features), name="event_sequence")
    x = layers.LSTM(64, return_sequences=True, name="lstm_1")(inp)
    x = layers.Dropout(0.2, name="drop_1")(x)
    x = layers.LSTM(64, name="lstm_2")(x)
    x = layers.Dropout(0.2, name="drop_2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="next_action")(x)

    model = keras.Model(inputs=inp, outputs=out, name="model_a_predictive_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Evaluation Logic ─────────────────────────────────────────────────────────
def score_windows(model: keras.Model, X: np.ndarray, top_k: int) -> np.ndarray:
    X_in, y_next = make_next_action_targets(X)
    print(f"[score] Inference on {len(X_in):,} windows (top-k={top_k}) ...")
    probs = model.predict(X_in, batch_size=1024, verbose=0)
    
    # Get top-k predicted action indices
    top_k_preds = np.argsort(probs, axis=1)[:, -top_k:]

    # Anomaly if the actual next action is NOT in the top-k predictions
    anomaly_flags = np.array([
        1 if y_next[i] not in top_k_preds[i] else 0 
        for i in range(len(y_next))
    ], dtype=np.int32)
    
    return anomaly_flags


def calibrate_top_k(model: keras.Model, X_val: np.ndarray, y_val: np.ndarray) -> int:
    print("[calibrate] Sweeping top-k on validation set ...")
    best_k, best_f1 = 1, 0.0
    for k in range(1, 6):
        flags = score_windows(model, X_val, top_k=k)
        f1 = f1_score(y_val, flags, zero_division=0)
        print(f"   k={k} → F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_k = f1, k
    print(f"[calibrate] Best k={best_k} (F1={best_f1:.4f})")
    return best_k


# ── Main ─────────────────────────────────────────────────────────────────────
def run(args):
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load Data
    X_train, y_train, X_val, y_val, X_test, y_test, encoder, n_classes = load_data(args.data_dir)

    # 2. Prepare Targets (Shift windows)
    X_tr_in, y_tr_next = make_next_action_targets(X_train)
    X_vl_in, y_vl_next = make_next_action_targets(X_val)

    # 3. Build Model
    seq_len, n_features = X_tr_in.shape[1], X_tr_in.shape[2]
    model = build_model(seq_len, n_features, n_classes)
    model.summary()

    # 4. Train
    ckpt_path = os.path.join(args.out_dir, "best_model.keras")
    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
    ]

    print(f"\n[train] Starting training: epochs={args.epochs}, batch={args.batch}")
    history = model.fit(
        X_tr_in, y_tr_next,
        validation_data=(X_vl_in, y_vl_next),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=cb_list,
        verbose=1
    )

    # 5. Calibrate and Evaluate
    best_k = calibrate_top_k(model, X_val, y_val)
    print("\n[eval] Final evaluation on test set...")
    test_flags = score_windows(model, X_test, top_k=best_k)

    print("\n── Classification Report (Test Set) ─────────────────────────────")
    print(classification_report(y_test, test_flags, target_names=["normal", "attack"]))

    # 6. Save Artifacts
    model.save(os.path.join(args.out_dir, "model_a_final.keras"))
    
    with open(os.path.join(args.out_dir, "threshold.json"), "w") as f:
        json.dump({"top_k": int(best_k)}, f)

    print(f"\n✅ Training complete. Saved to {args.out_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./output")
    p.add_argument("--out-dir", default="./models/model_a")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    return p.parse_args()

if __name__ == "__main__":
    run(parse_args())
