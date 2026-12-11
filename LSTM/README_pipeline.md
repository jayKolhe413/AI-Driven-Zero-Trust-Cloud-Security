# LSTM Training Pipeline — ZTA Behavioral Anomaly Detection

## Pipeline Overview

```
synthetic_dataset_generator_v4          (C++ binary)
        │
        └── synthetic_s3_training.json  (Path A)
                │
                ▼
    generate_lstm_training_data.py
        │
        ├── output/X_train.npy, y_train.npy      shape (N, 50, 8)
        ├── output/X_val.npy,   y_val.npy
        ├── output/X_test.npy,  y_test.npy
        ├── output/action_encoder.pkl
        ├── output/feature_stats.json
        └── output/dataset_summary.json
                │
        ┌───────┴────────┐
        ▼                ▼
train_lstm_model_a.py    train_lstm_model_b.py
        │                        │
  models/model_a/          models/model_b/
    model_a.keras            model_b.keras
    model_a.tflite           model_b.tflite
    threshold.json           threshold.json
    evaluation_report.json   evaluation_report.json
        │                        │
        └───────────┬────────────┘
                    ▼
         evaluate_models.py
                    │
         evaluation_comparison.json
```

## Feature Schema — (50, 8) per window

| # | Column | Type | Description |
|---|--------|------|-------------|
| 0 | `action_id` | int | LabelEncoder(event_name); 0 = UNK; fit on train only |
| 1 | `time_delta_log` | float | log1p(seconds since previous event for this user) |
| 2 | `error_flag` | 0/1 | 0 if error_code in ('none','0') else 1 |
| 3 | `hour_sin` | float | sin(2π·hour/24) |
| 4 | `hour_cos` | float | cos(2π·hour/24) |
| 5 | `is_weekend` | 0/1 | 1 if Saturday or Sunday (UTC) |
| 6 | `is_privileged` | 0/1 | 1 if action in PRIVILEGED_SET |
| 7 | `action_freq` | float | fraction of this action in user's 50-event window |

Features 1–7 are pre-computed in the dataset by the v4 generator.  
`action_id` (column 0) is derived at preprocessing time so the vocabulary
can be fit on the training split only — preventing leakage.

## Step 1 — Generate Synthetic Data

```bash
g++ -O2 -o gen synthetic_dataset_generator_v4.cpp
./gen 42          # seed=42 for reproducibility
# Produces: synthetic_s3_training.json  synthetic_dynamodb.json
```

## Step 2 — Preprocess

```bash
pip install numpy scikit-learn

python generate_lstm_training_data.py \
    --input  synthetic_s3_training.json \
    --out-dir ./output

# Dry-run (stats only):
python generate_lstm_training_data.py --input synthetic_s3_training.json --dry-run
```

**Output summary printed to stdout:**
```
Train :  N windows  |  normal=X  attack=Y  (Z% attack)
Val   :  ...
Test  :  ...
```

## Step 3a — Train Model A (Predictive LSTM)

```bash
pip install tensorflow>=2.13

python train_lstm_model_a.py \
    --data-dir ./output \
    --out-dir  ./models/model_a \
    --epochs   30 \
    --batch    256
```

Model A is self-supervised. Labels in y_train are NOT used during training —
only for evaluation. The training objective is next-action prediction
(sparse_categorical_crossentropy).

## Step 3b — Train Model B (LSTM Autoencoder)

```bash
python train_lstm_model_b.py \
    --data-dir ./output \
    --out-dir  ./models/model_b \
    --epochs   30 \
    --batch    256 \
    --sigma    2.0
```

Model B trains on NORMAL windows only. Attack windows are excluded from
training — they are used only in the final evaluation. The MSE anomaly
threshold is calibrated on the validation set: `threshold = mean + 2σ`.

## Step 4 — Compare Both Models

```bash
python evaluate_models.py \
    --data-dir  ./output \
    --model-a   ./models/model_a/model_a.keras \
    --model-b   ./models/model_b/model_b.keras \
    --thresh-a  ./models/model_a/threshold.json \
    --thresh-b  ./models/model_b/threshold.json \
    --out       ./evaluation_comparison.json
```

Prints side-by-side metrics table and saves `evaluation_comparison.json`.

## Files Written Per Model

### Model A (`./models/model_a/`)
| File | Description |
|------|-------------|
| `model_a.keras` | Full Keras model for retraining |
| `model_a.tflite` | TFLite flatbuffer for Lambda inference |
| `threshold.json` | `{"top_k": N}` calibrated on val set |
| `training_history.json` | loss/accuracy per epoch |
| `evaluation_report.json` | precision, recall, F1, AUC-ROC, BT scores |

### Model B (`./models/model_b/`)
| File | Description |
|------|-------------|
| `model_b.keras` | Full Keras model |
| `model_b.tflite` | TFLite flatbuffer |
| `threshold.json` | `{"threshold": X, "mean_val_mse": ..., "std_val_mse": ...}` |
| `training_history.json` | loss per epoch |
| `evaluation_report.json` | same schema as Model A |

## Lambda Deployment Notes

1. Upload `model_a.tflite` / `model_b.tflite` to S3 under `models/` prefix.
2. Upload `action_encoder.pkl` to same S3 prefix — needed at inference time.
3. The Lambda scorer reads `recent_events [{a,t,e}]` from DynamoDB and calls
   `build_feature_matrix()` (same logic as this pipeline) to produce a `(50, 8)`
   array, then runs TFLite inference.
4. `threshold.json` from each model must also be bundled with the Lambda or
   stored in DynamoDB config — the scorer needs it to compute anomaly flags
   and BT scores.

## Key Design Decisions (vs. design doc)

| Doc says | This pipeline does | Reason |
|----------|--------------------|--------|
| Input shape `(50, 3)` | `(50, 8)` | v4 generator adds 5 temporal/behavioral features |
| `time_delta` raw int | `time_delta_log = log1p(Δ)` | Log scale: 1s→10s matters more than 1000s→1010s |
| `error_flag` binary | same | No change |
| `action_id` only | + `hour_sin/cos`, `is_weekend`, `is_privileged`, `action_freq` | Temporal patterns and per-user frequency are the strongest anomaly signals |
| Model A input `(50, 3)` | input `(49, 8)` | Shifted by 1: last event is the prediction target |
| Model B input `(50, 3)` | input `(50, 8)` | Autoencoder reconstructs full window |
