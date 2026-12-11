"""
evaluate_models.py — Compare Model A and Model B on the Test Set
=================================================================

Changes from original:
  - Model B now applies the Z-score normalisation that was fit during training.
    threshold.json may contain either the old format {"threshold": float} or the
    new format {"threshold": float, "normalizer": {"mean": [...], "std": [...]}}.
    Both are handled transparently.
  - BT score for Model B was inverted in the original (attack windows scored
    HIGHER than normal windows).  Fixed: high MSE → low trust.
  - BT score for Model A was also inverted (flagged anomalies scored 0, which is
    correct, but normal windows scored 1 as a hard binary rather than a soft
    score).  Now uses confidence probability for a smoother signal.
"""

import argparse
import json
import os
import sys
import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    sys.exit("[error] TensorFlow not found.")

from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

COL_ACTION_ID = 0


# ── Normalisation helpers (for Model B) ──────────────────────────────────────
def load_normalizer(thresh_payload: dict):
    """
    Extract normalisation stats from threshold.json if present.
    Returns (mu, std) arrays, or (None, None) if the old format is used.
    """
    norm = thresh_payload.get("normalizer")
    if norm is None:
        return None, None
    mu  = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"],  dtype=np.float32)
    return mu, std


def apply_normalizer(X: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mu) / std).astype(np.float32)


# ── Model A scoring (Predictive top-k) ───────────────────────────────────────
def score_model_a(model, X: np.ndarray, top_k: int) -> tuple:
    """
    Returns:
      flags      : int32 array, 1 = anomaly
      conf_probs : float32 array — probability assigned to the actual next action.
                   Low probability → more anomalous → usable as AUC score.
    """
    X_in   = X[:, :-1, :]
    y_next = X[:, -1, COL_ACTION_ID].astype(np.int32)

    probs = model.predict(X_in, batch_size=1024, verbose=0)

    top_k_preds = np.argsort(probs, axis=1)[:, -top_k:]
    flags = np.array(
        [0 if y_next[i] in top_k_preds[i] else 1 for i in range(len(y_next))],
        dtype=np.int32,
    )

    # Confidence = P(actual next action) — clipped to valid class range
    actual_probs = probs[
        np.arange(len(y_next)),
        np.clip(y_next, 0, probs.shape[1] - 1),
    ]
    return flags, actual_probs.astype(np.float32)


# ── Model B scoring (Autoencoder MSE) ────────────────────────────────────────
def score_model_b(model, X: np.ndarray, threshold: float,
                  mu=None, std=None) -> tuple:
    """
    Returns:
      flags : int32 array, 1 = anomaly (MSE > threshold)
      mse   : float32 array of per-window reconstruction errors
    """
    if mu is not None and std is not None:
        X = apply_normalizer(X, mu, std)

    X_hat = model.predict(X, batch_size=512, verbose=0)
    mse   = np.mean((X - X_hat) ** 2, axis=(1, 2)).astype(np.float32)
    flags = (mse > threshold).astype(np.int32)
    return flags, mse


# ── BT Score helpers ──────────────────────────────────────────────────────────
def bt_score_model_a(conf_probs: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """
    Behaviour Trust for Model A.
    - If the window is flagged (anomaly), BT = 0.
    - Otherwise BT = confidence probability of the predicted next action
      (soft signal: high confidence in normal next action → high trust).
    Clipped to [0, 1].
    """
    bt = np.where(flags == 1, 0.0, conf_probs.astype(np.float64))
    return np.clip(bt, 0.0, 1.0).astype(np.float32)


def bt_score_model_b(mse: np.ndarray, threshold: float) -> np.ndarray:
    """
    Behaviour Trust for Model B.
    - Normal window (low MSE)  → BT close to 1.
    - Anomaly window (high MSE) → BT close to 0.
    Linearly interpolated: BT = 1 − clip(mse / threshold, 0, 1).
    This is the corrected version — the original had this inverted.
    """
    bt = 1.0 - np.clip(mse / max(threshold, 1e-9), 0.0, 1.0)
    return bt.astype(np.float32)


# ── Main ──────────────────────────────────────────────────────────────────────
def run(args):
    # 1. Load test data
    def p(name): return os.path.join(args.data_dir, name)
    print("[load] Loading test data ...")
    X_test = np.load(p("X_test.npy"))
    y_test = np.load(p("y_test.npy"))
    print(f"  Test shape: {X_test.shape}  "
          f"normal={int((y_test==0).sum()):,}  attack={int((y_test==1).sum()):,}")

    # 2. Load thresholds (handle both old and new formats)
    with open(args.thresh_a) as f:
        thresh_a = json.load(f)
    with open(args.thresh_b) as f:
        thresh_b = json.load(f)

    k     = thresh_a.get("top_k", 3)
    mse_t = thresh_b.get("threshold", 0.01)
    mu_b, std_b = load_normalizer(thresh_b)

    if mu_b is not None:
        print("[load] Model B normaliser loaded from threshold.json.")
    else:
        print("[load] Model B threshold.json has no normaliser — "
              "using raw features (old format).")

    # 3. Load models
    print(f"\n[load] Model A: {args.model_a}")
    model_a = keras.models.load_model(args.model_a)
    print(f"[load] Model B: {args.model_b}")
    model_b = keras.models.load_model(args.model_b)

    # 4. Run inference
    print("\n[eval] Model A (Predictive top-k) ...")
    flags_a, conf_a = score_model_a(model_a, X_test, k)

    print("[eval] Model B (Autoencoder MSE) ...")
    flags_b, mse_b = score_model_b(model_b, X_test, mse_t, mu=mu_b, std=std_b)

    # 5. Metrics
    def get_metrics(y_true, y_pred, anomaly_score):
        try:
            auc = roc_auc_score(y_true, anomaly_score)
        except ValueError:
            auc = float("nan")
        return {
            "p":   precision_score(y_true, y_pred, zero_division=0),
            "r":   recall_score(y_true, y_pred, zero_division=0),
            "f1":  f1_score(y_true, y_pred, zero_division=0),
            "auc": auc,
        }

    # For AUC, anomaly score = low confidence (Model A) and high MSE (Model B)
    m_a = get_metrics(y_test, flags_a, 1.0 - conf_a)
    m_b = get_metrics(y_test, flags_b, mse_b)

    # 6. BT scores
    bt_a = bt_score_model_a(conf_a, flags_a)
    bt_b = bt_score_model_b(mse_b, mse_t)

    # 7. Print comparison table
    print("\n" + "=" * 65)
    print(f"{'Metric':<25} | {'Model A (Top-K)':<15} | {'Model B (MSE)':<15}")
    print("-" * 65)
    print(f"{'Precision':<25} | {m_a['p']:>15.4f} | {m_b['p']:>15.4f}")
    print(f"{'Recall':<25} | {m_a['r']:>15.4f} | {m_b['r']:>15.4f}")
    print(f"{'F1-Score':<25} | {m_a['f1']:>15.4f} | {m_b['f1']:>15.4f}")
    print(f"{'AUC-ROC':<25} | {m_a['auc']:>15.4f} | {m_b['auc']:>15.4f}")
    print("-" * 65)
    normal_mask = y_test == 0
    attack_mask = y_test == 1
    print(f"{'Avg BT (Normal)':<25} | "
          f"{bt_a[normal_mask].mean():>15.4f} | "
          f"{bt_b[normal_mask].mean():>15.4f}")
    print(f"{'Avg BT (Attack)':<25} | "
          f"{bt_a[attack_mask].mean():>15.4f} | "
          f"{bt_b[attack_mask].mean():>15.4f}")
    print("=" * 65)

    # 8. Per-class classification reports
    print("\n── Model A — Classification Report ──────────────────────────────")
    print(classification_report(y_test, flags_a, target_names=["normal", "attack"]))
    print("── Model B — Classification Report ──────────────────────────────")
    print(classification_report(y_test, flags_b, target_names=["normal", "attack"]))

    # 9. Save
    report = {
        "model_a": {
            "metrics": m_a,
            "bt_normal": float(bt_a[normal_mask].mean()),
            "bt_attack": float(bt_a[attack_mask].mean()),
        },
        "model_b": {
            "metrics": m_b,
            "threshold_used": float(mse_t),
            "bt_normal": float(bt_b[normal_mask].mean()),
            "bt_attack": float(bt_b[attack_mask].mean()),
        },
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Report saved → {args.out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir",  default="./output")
    p.add_argument("--model-a",   default="./models/model_a/model_a_final.keras")
    p.add_argument("--model-b",   default="./models/model_b/model_b_final.keras")
    p.add_argument("--thresh-a",  default="./models/model_a/threshold.json")
    p.add_argument("--thresh-b",  default="./models/model_b/threshold.json")
    p.add_argument("--out",       default="./evaluation_comparison.json")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
