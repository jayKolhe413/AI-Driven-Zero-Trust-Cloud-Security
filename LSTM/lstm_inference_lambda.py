"""
lstm_inference_lambda.py — Layer 2: LSTM Model C Inference
===========================================================
Invoked asynchronously by the parser Lambda (or directly by a Step Function /
EventBridge rule) after a user profile has been updated in DynamoDB.

Trigger options (choose one):
  A) DynamoDB Streams on UserBehaviourProfiles  ← recommended (event-driven)
  B) Async Lambda invoke from parser Lambda
  C) EventBridge Scheduler (periodic batch sweep)

This Lambda:
  1. Reads the caller-supplied user_arn from the event payload.
  2. Calls get_lstm_input_for_user() to fetch the pre-computed (1,50,8)
     feature window and user_idx from DynamoDB.
  3. Applies the stored Z-score normaliser (from threshold.json).
  4. Runs Model C (BiLSTM classifier) inference.
  5. Compares the output probability against the stored threshold.
  6. Writes the result back to the user's DynamoDB profile and optionally
     publishes a high-severity alert to an SNS topic.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DEPLOYMENT PACKAGE — FILES REQUIRED IN /var/task/
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  File                        Source
  ──────────────────────────  ──────────────────────────────────────────
  lstm_inference_lambda.py    This file  (handler = lambda_handler)

  model_c_final.keras         train_lstm_model_c.py → models/model_c/
                              The full saved Keras model.
                              MUST be on an EFS mount or in /tmp if >250 MB.
                              Typical size: 2–8 MB for this architecture.

  threshold.json              train_lstm_model_c.py → models/model_c/
                              Must contain:
                                "threshold"  : float
                                "normalizer" : {"mean": [...], "std": [...]}
                                "user_map"   : {"num_users": int,
                                               "embed_dim": int}

  Python deps (Lambda Layer — see deployment steps):
    tensorflow-cpu  2.x  or  tensorflow  (CPU build preferred for Lambda)
    numpy
    boto3  ← provided by runtime, do NOT bundle

  Memory: 1 792 MB minimum (TF model load + inference).
          3 008 MB recommended for p99 < 2 s cold-start.
  Timeout: 60 s (cold-start with TF can take 10–20 s).
  Architecture: x86_64  (TF Lambda layers are x86 only as of 2024).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DynamoDB attributes written by this Lambda (added to existing item):
  l2_attack_prob   (N)  raw sigmoid output of Model C  [0, 1]
  l2_is_attack     (N)  1 if prob >= threshold, else 0
  l2_last_scored   (S)  ISO-8601 timestamp of last LSTM inference
  combined_risk    (N)  max(l1_anomaly_prob, l2_attack_prob) — composite score
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP

# ─────────────────────────────────────────────────────────────────────────────
# THREADING & OPTIMIZATION (Must be set before importing TensorFlow)
# ─────────────────────────────────────────────────────────────────────────────
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'false' # Force basic allocation
os.environ['TF_MALLOC_LOG_LEVEL'] = '0'
os.environ['MALLOC_TRIM_THRESHOLD_'] = '0' # Force memory release back to OS
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce log noise

import boto3
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
TABLE_NAME    = os.environ.get("DYNAMODB_TABLE", "UserBehaviourProfiles")
SNS_TOPIC_ARN = os.environ.get("ALERT_SNS_TOPIC_ARN", "")
REGION        = os.environ.get("AWS_REGION", "us-east-2")
MIN_SEQ_LEN   = int(os.environ.get("MIN_SEQ_LEN", "10"))
ALERT_COMBINED_RISK = float(os.environ.get("ALERT_COMBINED_RISK", "0.75"))

# ─────────────────────────────────────────────────────────────────────────────
# AWS CLIENTS
# ─────────────────────────────────────────────────────────────────────────────
dynamodb = boto3.resource("dynamodb", region_name=REGION)
table    = dynamodb.Table(TABLE_NAME)
sns      = boto3.client("sns", region_name=REGION) if SNS_TOPIC_ARN else None

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL MODEL STATE (Lazy-loaded)
# ─────────────────────────────────────────────────────────────────────────────
LSTM_MODEL = None
LSTM_THRESHOLD = 0.5
NORM_MEAN = None
NORM_STD = None
NUM_USERS = 0

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL MODEL STATE
# ─────────────────────────────────────────────────────────────────────────────
LSTM_MODEL = None
LSTM_THRESHOLD = 0.5
NORM_MEAN = None
NORM_STD = None
NUM_USERS = 0

def load_model_if_needed():
    """Loads the model and artifacts only once per cold start."""
    global LSTM_MODEL, LSTM_THRESHOLD, NORM_MEAN, NORM_STD, NUM_USERS
   
    if LSTM_MODEL is not None:
        return

    print("[cold-start] Loading TensorFlow and model...")

    import tensorflow as tf
    from tensorflow import keras

    # === REGISTER CUSTOM LAYER FIRST ===
    @keras.saving.register_keras_serializable(package="Custom", name="UserEmbeddingLayer")
    class UserEmbeddingLayer(keras.layers.Layer):
        def __init__(self, num_users=5, embed_dim=16, **kwargs):
            super().__init__(**kwargs)
            self.num_users = num_users
            self.embed_dim = embed_dim

        def build(self, input_shape):
            self.embedding = self.add_weight(
                shape=(self.num_users, self.embed_dim),
                initializer="uniform",
                trainable=True,
                name="user_embedding"
            )
            super().build(input_shape)

        def call(self, inputs):
            # inputs is list/tuple: [event_sequence, user_id]
            event_seq, user_id = inputs
            user_id = tf.cast(user_id, tf.int32)
            emb = tf.nn.embedding_lookup(self.embedding, user_id)
            # Repeat embedding across sequence length
            emb = tf.repeat(emb[:, tf.newaxis, :], repeats=tf.shape(event_seq)[1], axis=1)
            # Concatenate with event features
            return tf.concat([event_seq, emb], axis=-1)

        def get_config(self):
            config = super().get_config()
            config.update({"num_users": self.num_users, "embed_dim": self.embed_dim})
            return config

    # === LOAD MODEL ===
    _MODEL_PATH = "/var/task/model_c_final.keras"
    _THRESH_PATH = "/var/task/threshold.json"

    try:
        LSTM_MODEL = keras.models.load_model(
            _MODEL_PATH,
            compile=False,
            custom_objects={"UserEmbeddingLayer": UserEmbeddingLayer}
        )
        print(f"[cold-start] Model loaded successfully. Input shape: {LSTM_MODEL.input_shape}")

        # Load threshold + normalizer
        with open(_THRESH_PATH) as f:
            cfg = json.load(f)

        LSTM_THRESHOLD = float(cfg.get("threshold", 0.5))
        norm = cfg.get("normalizer", {})
        NORM_MEAN = np.array(norm.get("mean", [0.0]*8), dtype=np.float32)
        NORM_STD = np.array(norm.get("std", [1.0]*8), dtype=np.float32)
        NORM_STD = np.where(NORM_STD < 1e-4, 1.0, NORM_STD)

        user_map = cfg.get("user_map", {})
        NUM_USERS = int(user_map.get("num_users", 5))

        print(f"[cold-start] Config loaded → Threshold={LSTM_THRESHOLD:.4f}, Users={NUM_USERS}")

    except Exception as e:
        print(f"[FATAL] Model loading failed: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _dec(v: float, places: int = 6) -> Decimal:
    fmt = "0." + "0" * places
    return Decimal(str(v)).quantize(Decimal(fmt), rounding=ROUND_HALF_UP)

def _dec_int(v: int) -> Decimal:
    return Decimal(int(v))

def get_lstm_input_for_user(uid: str) -> tuple[np.ndarray, int, int] | None:
    resp = table.get_item(Key={"user_arn": uid})
    item = resp.get("Item")
    if not item:
        print(f"[skip] No profile found for {uid}")
        return None

    seq = item.get("event_sequence", [])
    seq_len = len(seq)
    user_idx = int(item.get("lstm_user_idx", 0))

    if seq_len < MIN_SEQ_LEN:
        return None

    WINDOW, N_FEAT = 50, 8
    rows = []
    for s in seq:
        rows.append([
            float(s.get("aid", 0)), float(s.get("tdl", 0)),
            float(s.get("ef",  0)), float(s.get("hs",  0)),
            float(s.get("hc",  1)), float(s.get("iw",  0)),
            float(s.get("prv", 0)), float(s.get("af",  0)),
        ])

    # Pre-padding logic
    if len(rows) < WINDOW:
        padding = [[0.0] * N_FEAT] * (WINDOW - len(rows))
        rows = padding + rows
    else:
        rows = rows[-WINDOW:]

    X_raw = np.array(rows, dtype=np.float32)
    X_norm = (X_raw - NORM_MEAN) / NORM_STD
    X = X_norm.reshape(1, WINDOW, N_FEAT)

    # Embedding guard
    if user_idx >= NUM_USERS:
        user_idx = 0

    return X, user_idx, seq_len

def run_lstm_inference(X: np.ndarray, user_idx: int) -> float:
    uid_arr = np.array([user_idx], dtype=np.int32)
    prob = LSTM_MODEL.predict(
        {"event_sequence": X, "user_id": uid_arr},
        batch_size=1,
        verbose=0,
    )
    return float(prob.flatten()[0])

def write_result_to_dynamo(uid: str, prob: float, is_attack: int, combined_risk: float) -> None:
    table.update_item(
        Key={"user_arn": uid},
        UpdateExpression=(
            "SET l2_attack_prob = :prob, "
            "    l2_is_attack   = :atk, "
            "    l2_last_scored = :ts, "
            "    combined_risk  = :risk"
        ),
        ExpressionAttributeValues={
            ":prob": _dec(prob, 6),
            ":atk":  _dec_int(is_attack),
            ":ts":   datetime.now(timezone.utc).isoformat(),
            ":risk": _dec(combined_risk, 4),
        },
    )

def publish_alert(uid: str, prob: float, combined_risk: float, seq_len: int, l1_score: float) -> None:
    if not sns or not SNS_TOPIC_ARN:
        return
    message = {
        "alert_type": "ZTA_LSTM_ATTACK_DETECTED",
        "severity": "HIGH" if combined_risk >= 0.90 else "MEDIUM",
        "user_arn": uid,
        "combined_risk": round(combined_risk, 4),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
    sns.publish(
        TopicArn=SNS_TOPIC_ARN,
        Subject=f"[ZTA ALERT] Threat Detected: {uid[-20:]}",
        Message=json.dumps(message, indent=2)
    )

def extract_user_arns(event: dict) -> list[str]:
    uids = []
    # DynamoDB Stream Trigger
    if "Records" in event:
        for rec in event["Records"]:
            if rec.get("eventName") in ("INSERT", "MODIFY"):
                new_img = rec.get("dynamodb", {}).get("NewImage", {})
                uid = new_img.get("user_arn", {}).get("S", "")
                if uid and uid != "__user_counter__":
                    uids.append(uid)
        return uids
    # Direct/Manual Trigger
    if "user_arns" in event: return event["user_arns"]
    if "user_arn" in event: return [event["user_arn"]]
    return uids

# ─────────────────────────────────────────────────────────────────────────────
# MAIN HANDLER
# ─────────────────────────────────────────────────────────────────────────────

def lambda_handler(event: dict, context) -> dict:
    try:
        load_model_if_needed()
        user_arns = extract_user_arns(event)
        
        scored, skipped, alerts = 0, 0, 0
        results = []

        for uid in user_arns:
            input_data = get_lstm_input_for_user(uid)
            if input_data is None:
                skipped += 1
                continue

            X, user_idx, seq_len = input_data
            prob = run_lstm_inference(X, user_idx)
            is_attack = int(prob >= LSTM_THRESHOLD)

            # Fetch L1 score for combined risk
            profile = table.get_item(Key={"user_arn": uid}, ProjectionExpression="l1_anomaly_prob").get("Item", {})
            l1_prob = float(profile.get("l1_anomaly_prob", 0))
            combined_risk = max(l1_prob, prob)

            write_result_to_dynamo(uid, prob, is_attack, combined_risk)

            if combined_risk >= ALERT_COMBINED_RISK:
                publish_alert(uid, prob, combined_risk, seq_len, l1_prob)
                alerts += 1

            scored += 1
            results.append({"uid": uid, "risk": round(combined_risk, 4)})

        return {"scored": scored, "skipped": skipped, "alerts": alerts, "results": results}

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        raise e
