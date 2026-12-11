"""
generate_lstm_training_data.py (memory-efficient rewrite - OOM fixed + stats bug fixed)
"""

import argparse
import collections
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from datetime import datetime

import numpy as np

try:
    import ijson
except ImportError:
    sys.exit(
        "[error] ijson not installed.\n"
        " pip install ijson\n"
        "ijson is required for streaming JSON parsing."
    )

from sklearn.preprocessing import LabelEncoder

# ── Config (unchanged) ───────────────────────────────────────────────────────
WINDOW_SIZE = 50
N_FEATURES = 8
SPLIT_TRAIN = 0.70
SPLIT_VAL = 0.85

COL_ACTION_ID = 0
COL_TIME_DELTA_LOG = 1
COL_ERROR_FLAG = 2
COL_HOUR_SIN = 3
COL_HOUR_COS = 4
COL_IS_WEEKEND = 5
COL_IS_PRIVILEGED = 6
COL_ACTION_FREQ = 7

NO_ERROR_CODES = frozenset({"none", "0", "", "null"})

ACTION_MAXLEN = 32
EVENT_DTYPE = np.dtype([
    ("action", f"S{ACTION_MAXLEN}"),
    ("time_delta_log", "f4"),
    ("error_flag", "u1"),
    ("hour_sin", "f4"),
    ("hour_cos", "f4"),
    ("is_weekend", "u1"),
    ("is_privileged", "u1"),
    ("action_freq", "f4"),
    ("label", "u1"),
])


# ─────────────────────────────────────────────────────────────────────────────
# Pass 1 — stream JSON (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def stream_and_group(path: str) -> dict:
    print(f"[pass1] Streaming {path} ...")
    t0 = time.time()

    raw: dict[str, list] = collections.defaultdict(list)

    with open(path, "rb") as fh:
        for ev in ijson.items(fh, "item"):
            uid = ev.get("user_id", "")
            action = ev.get("event_name", "")[:ACTION_MAXLEN].encode("ascii", errors="replace")
            ef = 0 if ev.get("error_code", "none") in NO_ERROR_CODES else 1
            label = int(ev.get("label", 0))
            t_str = ev.get("event_time", "")

            raw[uid].append((
                t_str,
                action,
                float(ev.get("time_delta_log", 0.0)),
                ef,
                float(ev.get("hour_sin", 0.0)),
                float(ev.get("hour_cos", 1.0)),
                int(ev.get("is_weekend", 0)),
                int(ev.get("is_privileged", 0)),
                float(ev.get("action_freq", 0.0)),
                label,
            ))

    n_events = sum(len(v) for v in raw.values())
    print(f"[pass1] {n_events:,} events {len(raw):,} users ({time.time()-t0:.1f}s)")

    print("[pass1] Sorting per-user and converting to structured arrays ...")
    grouped = {}
    for uid, rows in raw.items():
        rows.sort(key=lambda r: r[0])
        arr = np.empty(len(rows), dtype=EVENT_DTYPE)
        for i, (_, act, tdl, ef, hs, hc, iw, ip, af, lb) in enumerate(rows):
            arr[i] = (act, tdl, ef, hs, hc, iw, ip, af, lb)
        grouped[uid] = arr

    del raw
    return grouped


# ─────────────────────────────────────────────────────────────────────────────
# Pass 2 — fit encoder (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def fit_encoder(grouped: dict) -> LabelEncoder:
    action_set = set()
    for arr in grouped.values():
        n = len(arr)
        t1 = max(int(n * SPLIT_TRAIN), min(WINDOW_SIZE, n))
        for b in arr[:t1]["action"]:
            action_set.add(b.decode("ascii", errors="replace").rstrip("\x00"))
    encoder = LabelEncoder()
    encoder.fit(sorted(action_set))
    return encoder


# ─────────────────────────────────────────────────────────────────────────────
# Disk-backed window writer (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
class MmapWindowWriter:
    def __init__(self, tmp_dir: str, split: str, capacity: int):
        self.x_mmap_path = os.path.join(tmp_dir, f"X_{split}.mmap")
        self.y_mmap_path = os.path.join(tmp_dir, f"y_{split}.mmap")
        self.capacity = capacity
        self.count = 0
        self.split = split

        self.X = np.memmap(self.x_mmap_path, dtype="float32", mode="w+",
                           shape=(capacity, WINDOW_SIZE, N_FEATURES))
        self.y = np.memmap(self.y_mmap_path, dtype="int32", mode="w+",
                           shape=(capacity,))

    def write(self, window: np.ndarray, label: int):
        if self.count >= self.capacity:
            new_cap = int(self.capacity * 1.25)
            self._resize(new_cap)
        self.X[self.count] = window
        self.y[self.count] = label
        self.count += 1

    def _resize(self, new_cap: int):
        self.X.flush()
        self.y.flush()
        self.X = np.memmap(self.x_mmap_path, dtype="float32", mode="r+",
                           shape=(new_cap, WINDOW_SIZE, N_FEATURES))
        self.y = np.memmap(self.y_mmap_path, dtype="int32", mode="r+",
                           shape=(new_cap,))
        self.capacity = new_cap

    def flush(self, x_out: str, y_out: str):
        n = self.count
        print(f"    Saving {self.split} split: {n:,} windows...")
        x_mmap = np.memmap(self.x_mmap_path, dtype="float32", mode="r",
                           shape=(self.capacity, WINDOW_SIZE, N_FEATURES))
        np.save(x_out, x_mmap[:n])

        y_mmap = np.memmap(self.y_mmap_path, dtype="int32", mode="r",
                           shape=(self.capacity,))
        np.save(y_out, y_mmap[:n])

        del self.X, self.y, x_mmap, y_mmap
        for p in [self.x_mmap_path, self.y_mmap_path]:
            try:
                os.remove(p)
            except OSError:
                pass

        print(f"    → Saved {os.path.basename(x_out)} ({n:,} windows)")
        return None, None


def estimate_capacity(grouped: dict, frac_start: float, frac_end: float) -> int:
    total = 0
    for arr in grouped.values():
        n = len(arr)
        s = max(int(n * frac_start), min(WINDOW_SIZE, n) if frac_start == 0 else 0)
        e = int(n * frac_end) if frac_end < 1.0 else n
        sz = max(0, e - s)
        total += max(1, sz - WINDOW_SIZE + 1) if sz >= WINDOW_SIZE else (1 if sz > 0 else 0)
    return int(total * 1.10) + 200


# ─────────────────────────────────────────────────────────────────────────────
# Window generation (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def process_user_slice(
    arr: np.ndarray,
    start: int,
    end: int,
    encoder: LabelEncoder,
    writer: MmapWindowWriter,
):
    events = arr[start:end]
    n = len(events)
    if n == 0:
        return

    raw_actions = [
        ev["action"].decode("ascii", errors="replace").rstrip("\x00")
        for ev in events
    ]
    action_ids = np.zeros(n, dtype=np.float32)
    for i, a in enumerate(raw_actions):
        try:
            action_ids[i] = float(encoder.transform([a])[0]) + 1.0
        except ValueError:
            action_ids[i] = 0.0

    feat = np.column_stack([
        action_ids,
        events["time_delta_log"].astype("f4"),
        events["error_flag"].astype("f4"),
        events["hour_sin"].astype("f4"),
        events["hour_cos"].astype("f4"),
        events["is_weekend"].astype("f4"),
        events["is_privileged"].astype("f4"),
        events["action_freq"].astype("f4"),
    ]).astype(np.float32)

    labels = events["label"].astype(np.int32)

    if n < WINDOW_SIZE:
        window = np.zeros((WINDOW_SIZE, N_FEATURES), dtype=np.float32)
        window[WINDOW_SIZE - n:] = feat
        label = int(labels.any())
        writer.write(window, label)
        return

    for s in range(n - WINDOW_SIZE + 1):
        label = int(labels[s : s + WINDOW_SIZE].any())
        writer.write(feat[s : s + WINDOW_SIZE], label)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def run(args):
    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="lstm_mmap_")

    try:
        grouped = stream_and_group(args.input)

        print("[encode] Fitting LabelEncoder on train split ...")
        encoder = fit_encoder(grouped)
        vocab_size = len(encoder.classes_)
        print(f"[encode] {vocab_size} known actions (index 0 reserved for UNK)")

        print("[windows] Building windows (writing directly to disk) ...")

        cap_tr = estimate_capacity(grouped, 0.0, SPLIT_TRAIN)
        cap_vl = estimate_capacity(grouped, SPLIT_TRAIN, SPLIT_VAL)
        cap_te = estimate_capacity(grouped, SPLIT_VAL, 1.0)

        writers = {
            "train": MmapWindowWriter(tmp_dir, "train", cap_tr),
            "val": MmapWindowWriter(tmp_dir, "val", cap_vl),
            "test": MmapWindowWriter(tmp_dir, "test", cap_te),
        }

        total = len(grouped)
        for idx, (uid, arr) in enumerate(grouped.items()):
            n = len(arr)
            t1 = max(int(n * SPLIT_TRAIN), min(WINDOW_SIZE, n))
            t2 = max(int(n * SPLIT_VAL), t1)

            process_user_slice(arr, 0, t1, encoder, writers["train"])
            process_user_slice(arr, t1, t2, encoder, writers["val"])
            process_user_slice(arr, t2, n, encoder, writers["test"])

            if (idx + 1) % 200 == 0 or (idx + 1) == total:
                print(f" {idx+1}/{total} users "
                      f"train={writers['train'].count:,} "
                      f"val={writers['val'].count:,} "
                      f"test={writers['test'].count:,}")

        del grouped

        # ── Save to .npy (memory-safe) ───────────────────────────────────────
        print("\n[save] Flushing mmap to .npy (memory-safe)...")
        def out(name): return os.path.join(args.out_dir, name)

        writers["train"].flush(out("X_train.npy"), out("y_train.npy"))
        writers["val"].flush(out("X_val.npy"), out("y_val.npy"))
        writers["test"].flush(out("X_test.npy"), out("y_test.npy"))

        # Save encoder
        enc_path = out("action_encoder.pkl")
        with open(enc_path, "wb") as f:
            pickle.dump(encoder, f)
        print(f"[save] action_encoder.pkl ({vocab_size} classes)")

        # ── Feature stats — FIXED (safe memmap with correct shape) ───────────
        print("[stats] Computing feature statistics (sampling from train)...")
        X_train_path = out("X_train.npy")

        # Load with correct shape
        X_train_mmap = np.load(X_train_path, mmap_mode='r')   # np.load handles .npy header

        continuous = {
            "time_delta_log": COL_TIME_DELTA_LOG,
            "hour_sin": COL_HOUR_SIN,
            "hour_cos": COL_HOUR_COS,
            "action_freq": COL_ACTION_FREQ,
        }
        feat_stats = {}
        sample_size = min(500_000, len(X_train_mmap))

        for name, col in continuous.items():
            # Correct indexing for 3D array: (N, 50, 8)
            v = X_train_mmap[:sample_size, :, col].ravel()
            feat_stats[name] = {"mean": float(v.mean()), "std": float(v.std())}

        del X_train_mmap

        with open(out("feature_stats.json"), "w") as f:
            json.dump(feat_stats, f, indent=2)
        print("[save] feature_stats.json")

        # ── Summary ─────────────────────────────────────────────────────────
        def bal(y_path):
            y = np.load(y_path, mmap_mode='r')
            n1 = int(y.sum())
            n0 = len(y) - n1
            pct = 100.0 * n1 / max(len(y), 1)
            return f"{len(y):>8,} windows normal={n0:,} attack={n1:,} ({pct:.1f}%)"

        print("\n── Dataset Summary ──────────────────────────────────────────────")
        print(f" Train : {bal(out('y_train.npy'))}")
        print(f" Val   : {bal(out('y_val.npy'))}")
        print(f" Test  : {bal(out('y_test.npy'))}")
        print(f" Shape : X_train = (N, {WINDOW_SIZE}, {N_FEATURES}) float32")
        print(f" Vocab : {vocab_size} known actions (UNK=0)")
        print("─────────────────────────────────────────────────────────────────")

        if args.dry_run:
            print("[dry-run] Skipping dataset_summary.json")
            return

        # Summary JSON
        y_train = np.load(out("y_train.npy"), mmap_mode='r')
        y_val = np.load(out("y_val.npy"), mmap_mode='r')
        y_test = np.load(out("y_test.npy"), mmap_mode='r')

        summary = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "input_file": args.input,
            "window_size": WINDOW_SIZE,
            "n_features": N_FEATURES,
            "feature_columns": [
                "action_id", "time_delta_log", "error_flag",
                "hour_sin", "hour_cos", "is_weekend", "is_privileged", "action_freq",
            ],
            "vocab_size": vocab_size,
            "unk_index": 0,
            "splits": {
                "train": {"windows": int(len(y_train)), "attack": int(y_train.sum())},
                "val": {"windows": int(len(y_val)), "attack": int(y_val.sum())},
                "test": {"windows": int(len(y_test)), "attack": int(y_test.sum())},
            },
            "feature_stats": feat_stats,
        }
        with open(out("dataset_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("[save] dataset_summary.json")
        print("\n✅ Done.")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Memory-efficient LSTM preprocessing")
    p.add_argument("--input", default="synthetic_s3_training.json",
                   help="Path to input JSON")
    p.add_argument("--out-dir", default="./output",
                   help="Output directory")
    p.add_argument("--dry-run", action="store_true",
                   help="Skip writing summary JSON")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
