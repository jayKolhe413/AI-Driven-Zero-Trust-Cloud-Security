"""
train_lstm_model_b.py — LSTM Autoencoder (Model B) - Fixed for ≥0.75 P & R
=============================================================================

Key fixes over the original:
  1. Per-feature Z-score normalisation (fit on normal train only) so that
     integer action_ids don't dominate MSE over small float features.
  2. Deeper architecture: LSTM(128)→LSTM(64)→LSTM(32) encoder, mirrored decoder.
     L2 regularisation prevents memorising rare attack patterns during training.
  3. Threshold calibrated on the FULL validation set (both classes) by sweeping
     MSE percentiles and maximising F1 — NOT the blind mean+Nσ heuristic.
  4. Early stopping now monitors val_loss on normal-only validation (unchanged),
     but threshold search runs separately on the full val set after training.
  5. Normalisation stats saved alongside threshold so evaluate_models.py can
     apply the same transform at inference time.
"""

import argparse
import json
import os
import sys
import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, regularizers
except ImportError:
    sys.exit("[error] TensorFlow not found. pip install tensorflow>=2.13")

print(f"[init] TensorFlow {tf.__version__}")

from sklearn.metrics import (
    classification_report, roc_auc_score,
    f1_score, precision_score, recall_score,
)


# ── Data Loading ──────────────────────────────────────────────────────────────
def load_data(data_dir: str):
    def p(name): return os.path.join(data_dir, name)
    print(f"[load] Loading dataset from {data_dir}/ ...")

    X_train = np.load(p("X_train.npy"))
    y_train = np.load(p("y_train.npy"))
    X_val   = np.load(p("X_val.npy"))
    y_val   = np.load(p("y_val.npy"))
    X_test  = np.load(p("X_test.npy"))
    y_test  = np.load(p("y_test.npy"))

    print(f"[load] Shapes → train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    for split_name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        n1 = int(y.sum()); n0 = len(y) - n1
        print(f"  {split_name:5s}: normal={n0:,}  attack={n1:,}  "
              f"({100.0*n1/max(len(y),1):.1f}% attack)")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ── Feature Normalisation ─────────────────────────────────────────────────────
def fit_normalizer(X_normal: np.ndarray):
    """
    Compute per-feature mean and std from NORMAL training windows only.
    Fitting on normal-only ensures the normaliser is not contaminated by
    attack-pattern statistics, which would compress the MSE gap we rely on.
    """
    N, T, F = X_normal.shape
    flat = X_normal.reshape(-1, F)           # (N*T, F)
    mu   = flat.mean(axis=0).astype(np.float32)
    std  = flat.std(axis=0).astype(np.float32)
    # Binary/constant features (e.g. is_weekend, is_privileged) have very low
    # std — clamp to 1.0 to avoid exploding normalised values.
    std  = np.where(std < 1e-4, 1.0, std)
    return mu, std


def apply_normalizer(X: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mu) / std).astype(np.float32)


# ── Model Architecture ────────────────────────────────────────────────────────
def build_autoencoder(seq_len: int, n_features: int) -> keras.Model:
    """
    Encoder : LSTM(128) → LSTM(64) → LSTM(32 latent)
    Decoder : RepeatVector → LSTM(32) → LSTM(64) → LSTM(128) → Dense(n_features)

    L2 regularisation on recurrent kernels prevents the model from memorising
    any attack sequences that might have leaked through the normal-only filter
    and forces it to learn a compact normal-behaviour manifold.
    """
    reg = regularizers.l2(1e-4)

    inp = keras.Input(shape=(seq_len, n_features), name="event_sequence")

    # ── Encoder ──────────────────────────────────────────────────────────────
    x = layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=reg, recurrent_regularizer=reg,
                    name="enc_lstm_1")(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(64, return_sequences=True,
                    kernel_regularizer=reg, recurrent_regularizer=reg,
                    name="enc_lstm_2")(x)
    x = layers.Dropout(0.2)(x)
    latent = layers.LSTM(32, return_sequences=False,
                         kernel_regularizer=reg, recurrent_regularizer=reg,
                         name="enc_latent")(x)

    # ── Decoder ──────────────────────────────────────────────────────────────
    x = layers.RepeatVector(seq_len, name="repeat")(latent)
    x = layers.LSTM(32, return_sequences=True,
                    kernel_regularizer=reg, recurrent_regularizer=reg,
                    name="dec_lstm_1")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(64, return_sequences=True,
                    kernel_regularizer=reg, recurrent_regularizer=reg,
                    name="dec_lstm_2")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=reg, recurrent_regularizer=reg,
                    name="dec_lstm_3")(x)
    out = layers.TimeDistributed(layers.Dense(n_features), name="reconstruction")(x)

    model = keras.Model(inputs=inp, outputs=out, name="model_b_lstm_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="mse",
        metrics=["mae"],
    )
    return model


# ── Reconstruction Error ──────────────────────────────────────────────────────
def compute_mse(model: keras.Model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    X_hat = model.predict(X, batch_size=batch_size, verbose=0)
    mse   = np.mean((X - X_hat) ** 2, axis=(1, 2))
    return mse.astype(np.float32)


# ── Threshold Calibration ─────────────────────────────────────────────────────
def calibrate_threshold(mse_val: np.ndarray, y_val: np.ndarray,
                        min_recall: float = 0.75) -> float:
    """
    Sweep MSE thresholds derived from fine-grained percentiles of the FULL
    validation MSE distribution (both classes).  Pick the threshold that
    maximises F1-score subject to Recall ≥ min_recall.

    Why percentile-sweep instead of mean+Nσ:
      - mean+Nσ is calibrated only on normal MSE and has no knowledge of where
        the attack MSE distribution sits.
      - Percentile sweep searches the actual decision boundary region and is
        directly optimised for the metric we care about.

    Fallback: if no threshold satisfies the recall constraint, return the one
    with the highest recall (maximally sensitive point).
    """
    print(f"\n[calibrate] Sweeping thresholds on validation set "
          f"(min_recall={min_recall}) ...")

    normal_mse = mse_val[y_val == 0]
    attack_mse = mse_val[y_val == 1]
    print(f"  Normal MSE — mean={normal_mse.mean():.6f}  "
          f"p50={np.percentile(normal_mse,50):.6f}  "
          f"p95={np.percentile(normal_mse,95):.6f}  "
          f"p99={np.percentile(normal_mse,99):.6f}")
    print(f"  Attack MSE — mean={attack_mse.mean():.6f}  "
          f"p50={np.percentile(attack_mse,50):.6f}  "
          f"p05={np.percentile(attack_mse, 5):.6f}")

    # Candidate thresholds: every 0.5-percentile of the combined distribution
    combined    = np.concatenate([normal_mse, attack_mse])
    percentiles = np.arange(1, 99.5, 0.5)
    candidates  = np.percentile(combined, percentiles)
    candidates  = np.unique(candidates)

    best_thresh = candidates[0]
    best_f1     = -1.0
    best_recall = 0.0

    results = []
    for t in candidates:
        preds = (mse_val > t).astype(np.int32)
        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)
        f = f1_score(y_val, preds, zero_division=0)
        results.append((t, p, r, f))

    # Print top candidates by F1 (constrained)
    constrained = [(t, p, r, f) for t, p, r, f in results if r >= min_recall]

    if constrained:
        best = max(constrained, key=lambda x: x[3])   # max F1
        best_thresh, bp, br, bf = best
        print(f"\n[calibrate] Best threshold (F1-optimal, recall≥{min_recall}):")
        print(f"  threshold={best_thresh:.6f}  P={bp:.4f}  R={br:.4f}  F1={bf:.4f}")
    else:
        # Fallback: no point satisfies recall constraint → pick highest recall
        best = max(results, key=lambda x: x[2])
        best_thresh, bp, br, bf = best
        print(f"\n[calibrate] WARNING — no threshold achieved recall≥{min_recall}.")
        print(f"  Falling back to max-recall point:")
        print(f"  threshold={best_thresh:.6f}  P={bp:.4f}  R={br:.4f}  F1={bf:.4f}")
        print(f"  → Consider retraining with more epochs or checking class balance.")

    # Print a summary table around the best point
    print("\n  Top-10 thresholds by F1 (all recall levels):")
    top10 = sorted(results, key=lambda x: x[3], reverse=True)[:10]
    print(f"  {'Threshold':>12}  {'P':>6}  {'R':>6}  {'F1':>6}")
    for t, p, r, f in top10:
        marker = " ← selected" if abs(t - best_thresh) < 1e-9 else ""
        print(f"  {t:12.6f}  {p:6.4f}  {r:6.4f}  {f:6.4f}{marker}")

    return float(best_thresh)


# ── Main ──────────────────────────────────────────────────────────────────────
def run(args):
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(args.data_dir)

    # 2. Separate normal-only for autoencoder training
    X_train_normal = X_train[y_train == 0]
    X_val_normal   = X_val[y_val == 0]
    print(f"\n[filter] Training on {len(X_train_normal):,} normal windows "
          f"(dropped {(y_train==1).sum():,} attack windows)")

    # 3. Normalise features (fit on normal train only)
    print("[normalise] Fitting Z-score normaliser on normal training windows ...")
    mu, std = fit_normalizer(X_train_normal)
    print(f"  Feature means : {mu.round(4)}")
    print(f"  Feature stds  : {std.round(4)}")

    X_tr_n = apply_normalizer(X_train_normal, mu, std)
    X_vl_n = apply_normalizer(X_val_normal,   mu, std)
    X_val_full  = apply_normalizer(X_val,  mu, std)   # full val for threshold search
    X_test_full = apply_normalizer(X_test, mu, std)   # full test for final eval

    # 4. Build model
    seq_len, n_features = X_tr_n.shape[1], X_tr_n.shape[2]
    model = build_autoencoder(seq_len, n_features)
    model.summary()

    # 5. Train (autoencoder trains input → reconstruct input, normal data only)
    ckpt_path = os.path.join(args.out_dir, "best_autoencoder.keras")
    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_loss", save_best_only=True, verbose=0,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1,
        ),
    ]

    print(f"\n[train] epochs={args.epochs}  batch={args.batch}")
    model.fit(
        X_tr_n, X_tr_n,
        validation_data=(X_vl_n, X_vl_n),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=cb_list,
        verbose=1,
    )

    # 6. Compute MSE on FULL validation set (both classes) for threshold search
    print("\n[score] Computing reconstruction MSE on full validation set ...")
    mse_val_full = compute_mse(model, X_val_full)

    # 7. Calibrate threshold
    threshold = calibrate_threshold(mse_val_full, y_val, min_recall=args.min_recall)

    # 8. Final evaluation on test set
    print("\n[eval] Final evaluation on test set ...")
    mse_test = compute_mse(model, X_test_full)
    test_flags = (mse_test > threshold).astype(np.int32)

    print("\n── Classification Report (Test Set) ─────────────────────────────")
    print(classification_report(y_test, test_flags, target_names=["normal", "attack"]))

    try:
        auc = roc_auc_score(y_test, mse_test)
        print(f"AUC-ROC: {auc:.4f}")
    except ValueError:
        pass

    # 9. Save all artefacts
    model.save(os.path.join(args.out_dir, "model_b_final.keras"))

    # Save threshold + normalisation stats together so evaluate_models.py
    # can reproduce the exact same preprocessing at inference time.
    thresh_payload = {
        "threshold": float(threshold),
        "normalizer": {
            "mean": mu.tolist(),
            "std":  std.tolist(),
        },
    }
    thresh_path = os.path.join(args.out_dir, "threshold.json")
    with open(thresh_path, "w") as f:
        json.dump(thresh_payload, f, indent=2)

    print(f"\n✅ Model B training complete.")
    print(f"   Model    → {os.path.join(args.out_dir, 'model_b_final.keras')}")
    print(f"   Threshold → {thresh_path}  (value={threshold:.6f})")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train LSTM Autoencoder (Model B) for anomaly detection"
    )
    p.add_argument("--data-dir",    default="./output",
                   help="Directory containing X_train/val/test.npy and y_*.npy")
    p.add_argument("--out-dir",     default="./models/model_b",
                   help="Output directory for model and threshold")
    p.add_argument("--epochs",      type=int,   default=50,
                   help="Max training epochs (early stopping will cut this short)")
    p.add_argument("--batch",       type=int,   default=128)
    p.add_argument("--min-recall",  type=float, default=0.75,
                   help="Minimum recall constraint during threshold calibration")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
