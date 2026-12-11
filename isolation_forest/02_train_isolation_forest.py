"""
=============================================================
Layer 1 – Isolation Forest: Model Training
=============================================================
Unsupervised anomaly detection on flaws.cloud CloudTrail logs.
Outputs:
  - trained model  → models/if_layer1.pkl
  - scaler         → models/scaler.pkl
  - threshold      → models/threshold.json
  - score plot     → plots/anomaly_scores.png
=============================================================
"""

import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Import our data prep pipeline
from data_preparation import prepare_data   # rename file as needed

os.makedirs("models", exist_ok=True)
os.makedirs("plots",  exist_ok=True)


# ─────────────────────────────────────────────
# 1. HYPERPARAMETERS
# ─────────────────────────────────────────────
# contamination must match the actual attack fraction used in 03_simulate_attacks.py.
# With normal_cap=5000 and attack_fraction=0.05, the training set is ~5% anomalies.
# Setting this correctly shifts the IF decision boundary to the right density region.
CONTAMINATION = 0.05

IF_PARAMS = {
    "contamination"  : CONTAMINATION,
    "n_estimators"   : 200,
    "max_samples"    : "auto",   # min(256, n_samples) — fine for ~5 000 rows
    "max_features"   : 1.0,
    "bootstrap"      : False,
    "random_state"   : 42,
    "n_jobs"         : -1,
}


# ─────────────────────────────────────────────
# 2. TRAIN THE MODEL
# ─────────────────────────────────────────────
def train_isolation_forest(X_train: np.ndarray) -> IsolationForest:
    """
    Fit Isolation Forest on the (predominantly normal) training set.
    """
    print(f"\n[*] Training Isolation Forest on {X_train.shape[0]:,} samples "
          f"with {X_train.shape[1]} features …")

    model = IsolationForest(**IF_PARAMS)
    model.fit(X_train)

    print("[✓] Training complete.")
    return model


# ─────────────────────────────────────────────
# 3. SCORE & THRESHOLD SELECTION
# ─────────────────────────────────────────────
def select_threshold(model: IsolationForest,
                     X: np.ndarray,
                     y: np.ndarray = None,
                     percentile: float = 95.0,
                     min_recall: float = 0.70) -> tuple:
    """
    Choose the score threshold with a recall-first strategy.

    Why recall-first for a ZTA Layer 1:
      A missed attack (false negative) is far more costly than a false
      alarm that the downstream LSTM layers will filter out. We therefore
      find the highest threshold (least aggressive) that still achieves
      at least min_recall on the anomaly class, then print the full
      Precision/Recall trade-off table so you can pick manually if needed.

    Strategy A — Recall-gated PR sweep (preferred, requires labels):
      1. Score every point and build the full PR curve.
      2. Keep only thresholds where recall >= min_recall.
      3. Among those, pick the one with the highest precision
         (i.e. best precision subject to recall >= min_recall).
      4. Fall back to the max-F1 point if no threshold meets min_recall.

    Strategy B — Percentile fallback (no labels):
      Flag the top (100-percentile)% most anomalous scores.
      Always set percentile = 100 * (1 - contamination).
    """
    from sklearn.metrics import precision_recall_curve
    scores = model.score_samples(X)   # higher = more normal

    print(f"[*] Score stats  → min: {scores.min():.4f}  "
          f"mean: {scores.mean():.4f}  max: {scores.max():.4f}")

    if y is not None:
        y_bin = (y == -1).astype(int)   # 1 = anomaly
        prec, rec, thresh = precision_recall_curve(y_bin, -scores)
        # prec/rec have len N, thresh has len N-1 — align
        prec_  = prec[:-1]
        rec_   = rec[:-1]
        f1s    = 2 * prec_ * rec_ / (prec_ + rec_ + 1e-9)

        # Print top candidates around the score gap for manual inspection
        print("[*] Score-gap analysis (sorted by threshold):")
        print(f"    {'Threshold':>10}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
        step = max(1, len(thresh) // 20)   # show ~20 rows
        for i in range(0, len(thresh), step):
            print(f"    {-thresh[i]:>10.4f}  {prec_[i]:>10.3f}  "
                  f"{rec_[i]:>8.3f}  {f1s[i]:>8.3f}")

        # Strategy A: best precision subject to recall >= min_recall
        mask = rec_ >= min_recall
        if mask.any():
            best_idx  = np.argmax(np.where(mask, prec_, -1))
            strategy  = f"recall≥{min_recall:.0%}"
        else:
            # Fallback: max F1 (same as before)
            best_idx  = np.argmax(f1s)
            strategy  = "max-F1 fallback (min_recall not achievable)"

        threshold = -thresh[best_idx]
        print(f"[*] Selected threshold ({strategy}):")
        print(f"    Score threshold = {threshold:.4f}")
        print(f"    Precision       = {prec_[best_idx]:.3f}")
        print(f"    Recall          = {rec_[best_idx]:.3f}")
        print(f"    F1              = {f1s[best_idx]:.3f}")
    else:
        # Strategy B: percentile fallback
        threshold = np.percentile(scores, 100 - percentile)
        print(f"[*] Percentile threshold ({100-percentile:.0f}th pct) = {threshold:.4f}")

    return threshold, scores


# ─────────────────────────────────────────────
# 4. EVALUATE  (requires labelled test set)
# ─────────────────────────────────────────────
def evaluate(model: IsolationForest,
             X_test: np.ndarray,
             y_test: np.ndarray,
             threshold: float):
    """
    y_test: 1 = normal,  -1 = anomaly
    Only call this if you have ground-truth labels
    (e.g. after running the attack simulation script).
    """
    scores  = model.score_samples(X_test)
    y_pred  = np.where(scores < threshold, -1, 1)

    # Map to 0/1 for sklearn metrics
    y_t = np.where(y_test == -1, 1, 0)   # 1 = anomaly
    y_p = np.where(y_pred == -1, 1, 0)

    print("\n[*] Classification Report (1=anomaly, 0=normal):")
    print(classification_report(y_t, y_p,
                                target_names=["normal", "anomaly"]))

    try:
        auc = roc_auc_score(y_t, -scores)  # negate: lower score = more anomalous
        print(f"[*] ROC-AUC = {auc:.4f}")
    except Exception as e:
        print(f"    ROC-AUC skipped: {e}")

    return y_pred, scores


# ─────────────────────────────────────────────
# 5. PLOT ANOMALY SCORES
# ─────────────────────────────────────────────
def plot_scores(scores: np.ndarray, threshold: float,
                labels: np.ndarray = None, save_path: str = "plots/anomaly_scores.png"):
    """
    Plot the raw anomaly score distribution.
    If labels provided, colour normal vs anomaly bars.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Layer 1 – Isolation Forest Anomaly Scores", fontsize=13, fontweight="bold")

    # ── Left: histogram ──
    ax = axes[0]
    if labels is not None:
        normal_s  = scores[labels ==  1]
        anomaly_s = scores[labels == -1]
        ax.hist(normal_s,  bins=50, alpha=0.7, color="steelblue", label="Normal")
        ax.hist(anomaly_s, bins=50, alpha=0.7, color="crimson",   label="Anomaly")
        ax.legend()
    else:
        ax.hist(scores, bins=50, color="steelblue", alpha=0.8)

    ax.axvline(threshold, color="orange", linewidth=2,
               linestyle="--", label=f"Threshold = {threshold:.3f}")
    ax.legend()
    ax.set_xlabel("Anomaly Score (higher = more normal)")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution")

    # ── Right: timeline ──
    ax2 = axes[1]
    colours = ["crimson" if s < threshold else "steelblue" for s in scores]
    ax2.scatter(range(len(scores)), scores, c=colours, s=8, alpha=0.6)
    ax2.axhline(threshold, color="orange", linewidth=1.5, linestyle="--",
                label=f"Threshold = {threshold:.3f}")
    ax2.set_xlabel("Event Index")
    ax2.set_ylabel("Anomaly Score")
    ax2.set_title("Per-Event Score Timeline")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[✓] Plot saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# 6. SAVE ARTEFACTS
# ─────────────────────────────────────────────
def save_artefacts(model, scaler, threshold, feature_names):
    with open("models/if_layer1.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("models/threshold.json", "w") as f:
        json.dump({"threshold": threshold,
                   "feature_names": feature_names}, f, indent=2)
    print("[✓] Artefacts saved:")
    print("    models/if_layer1.pkl")
    print("    models/scaler.pkl")
    print("    models/threshold.json")


# ─────────────────────────────────────────────
# 7. LOAD ARTEFACTS (for inference)
# ─────────────────────────────────────────────
def load_artefacts():
    with open("models/if_layer1.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/threshold.json") as f:
        cfg = json.load(f)
    return model, scaler, cfg["threshold"], cfg["feature_names"]


# ─────────────────────────────────────────────
# 8. MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────
def run_training(csv_path: str,
                 test_size: float = 0.20,
                 score_percentile: float = 90.0,
                 labels_col: str = None):
    """
    csv_path       : path to the flaws.cloud CSV (or augmented CSV with attacks)
    test_size      : fraction held out for evaluation
    score_percentile: top-N% flagged as anomalies
    labels_col     : column name for ground truth (1=normal, -1=anomaly)
                     Set to None for fully unsupervised training.
    """
    # ── Prepare data ──
    data = prepare_data(csv_path)
    X_scaled      = data["X_scaled"]
    feature_names = data["feature_names"]
    scaler        = data["scaler"]
    df            = data["df"]

    # ── Split ──
    if labels_col and labels_col in df.columns:
        y = df[labels_col].values
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y)
        print(f"[+] Train: {len(X_train):,}  Test: {len(X_test):,}"
              f"  (stratified on '{labels_col}')")
    else:
        X_train, X_test = train_test_split(
            X_scaled, test_size=test_size, random_state=42)
        y_train = y_test = None
        print(f"[+] Train: {len(X_train):,}  Test: {len(X_test):,}  (no labels)")

    # ── Train on NORMAL rows only (pure IF: fit the normal density) ──
    # IF learns what "normal" looks like; anomalies will have short
    # isolation paths relative to this learned density.
    if y_train is not None:
        X_train_normal = X_train[y_train == 1]
        print(f"[*] Training on normal-only subset: {X_train_normal.shape[0]:,} rows "
              f"(excluded {(y_train==-1).sum()} labelled attack rows)")
    else:
        X_train_normal = X_train
    model = train_isolation_forest(X_train_normal)

    # ── Threshold: use PR-curve if labels available, else percentile ──
    threshold, train_scores = select_threshold(
        model, X_train,
        y=y_train,
        percentile=score_percentile)

    # ── Evaluate on test set ──
    test_scores = model.score_samples(X_test)

    if y_test is not None:
        evaluate(model, X_test, y_test, threshold)

    # ── Plot full-dataset scores ──
    all_scores = model.score_samples(X_scaled)
    plot_scores(all_scores, threshold,
                labels=y if labels_col and labels_col in df.columns else None)

    # ── Save ──
    save_artefacts(model, scaler, threshold, feature_names)

    # ── Summary stats ──
    flagged = (all_scores < threshold).sum()
    print(f"\n[✓] Training complete.")
    print(f"    Total events  : {len(X_scaled):,}")
    print(f"    Flagged       : {flagged:,}  ({100*flagged/len(X_scaled):.1f}%)")
    print(f"    Threshold     : {threshold:.4f}")

    return model, scaler, threshold


# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    csv_path       = sys.argv[1] if len(sys.argv) > 1 else "flaws_cloud.csv"
    labels_col     = sys.argv[2] if len(sys.argv) > 2 else None   # e.g. "label"
    percentile     = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0

    run_training(csv_path,
                 test_size=0.20,
                 score_percentile=percentile,
                 labels_col=labels_col)
