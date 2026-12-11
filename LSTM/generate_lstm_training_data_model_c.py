"""
generate_lstm_training_data_v2.py
===================================
Upgrade over v1: saves y_user_train/val/test.npy alongside every split so
that Model C can use EXACT per-user embeddings instead of the action-proxy
approximation.

Only change from the original: each MmapWindowWriter now also tracks the
user index for each window and flushes it as y_user_<split>.npy.

All other logic (sliding window stride=1, label=any-attack-in-window,
70/15/15 time-ordered split, Z-score normalisation) is UNCHANGED.

Usage:
    python generate_lstm_training_data_v2.py --input synthetic_s3_training.json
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
    sys.exit("[error] ijson not installed. pip install ijson")

from sklearn.preprocessing import LabelEncoder

WINDOW_SIZE = 50
N_FEATURES  = 8
SPLIT_TRAIN = 0.70
SPLIT_VAL   = 0.85

COL_ACTION_ID      = 0
COL_TIME_DELTA_LOG = 1
COL_ERROR_FLAG     = 2
COL_HOUR_SIN       = 3
COL_HOUR_COS       = 4
COL_IS_WEEKEND     = 5
COL_IS_PRIVILEGED  = 6
COL_ACTION_FREQ    = 7

NO_ERROR_CODES = frozenset({"none", "0", "", "null"})
ACTION_MAXLEN  = 32

EVENT_DTYPE = np.dtype([
    ("action",         f"S{ACTION_MAXLEN}"),
    ("time_delta_log", "f4"),
    ("error_flag",     "u1"),
    ("hour_sin",       "f4"),
    ("hour_cos",       "f4"),
    ("is_weekend",     "u1"),
    ("is_privileged",  "u1"),
    ("action_freq",    "f4"),
    ("label",          "u1"),
])


def stream_and_group(path: str) -> dict:
    print(f"[pass1] Streaming {path} ...")
    t0  = time.time()
    raw = collections.defaultdict(list)

    with open(path, "rb") as fh:
        for ev in ijson.items(fh, "item"):
            uid    = ev.get("user_id", "")
            action = ev.get("event_name", "")[:ACTION_MAXLEN].encode("ascii", errors="replace")
            ef     = 0 if ev.get("error_code", "none") in NO_ERROR_CODES else 1
            label  = int(ev.get("label", 0))
            t_str  = ev.get("event_time", "")
            raw[uid].append((
                t_str, action,
                float(ev.get("time_delta_log", 0.0)),
                ef,
                float(ev.get("hour_sin",  0.0)),
                float(ev.get("hour_cos",  1.0)),
                int(ev.get("is_weekend",  0)),
                int(ev.get("is_privileged", 0)),
                float(ev.get("action_freq", 0.0)),
                label,
            ))

    n_events = sum(len(v) for v in raw.values())
    print(f"[pass1] {n_events:,} events  {len(raw):,} users  ({time.time()-t0:.1f}s)")

    grouped = {}
    for uid, rows in raw.items():
        rows.sort(key=lambda r: r[0])
        arr = np.empty(len(rows), dtype=EVENT_DTYPE)
        for i, (_, act, tdl, ef, hs, hc, iw, ip, af, lb) in enumerate(rows):
            arr[i] = (act, tdl, ef, hs, hc, iw, ip, af, lb)
        grouped[uid] = arr

    del raw
    return grouped


def fit_encoder(grouped: dict) -> LabelEncoder:
    action_set = set()
    for arr in grouped.values():
        n  = len(arr)
        t1 = max(int(n * SPLIT_TRAIN), min(WINDOW_SIZE, n))
        for b in arr[:t1]["action"]:
            action_set.add(b.decode("ascii", errors="replace").rstrip("\x00"))
    enc = LabelEncoder()
    enc.fit(sorted(action_set))
    return enc


class MmapWindowWriter:
    """Identical to v1 but also stores user_id per window."""

    def __init__(self, tmp_dir: str, split: str, capacity: int):
        self.x_path    = os.path.join(tmp_dir, f"X_{split}.mmap")
        self.y_path    = os.path.join(tmp_dir, f"y_{split}.mmap")
        self.uid_path  = os.path.join(tmp_dir, f"uid_{split}.mmap")
        self.capacity  = capacity
        self.count     = 0
        self.split     = split

        self.X   = np.memmap(self.x_path,   dtype="float32", mode="w+",
                             shape=(capacity, WINDOW_SIZE, N_FEATURES))
        self.y   = np.memmap(self.y_path,   dtype="int32",   mode="w+",
                             shape=(capacity,))
        self.uid = np.memmap(self.uid_path, dtype="int32",   mode="w+",
                             shape=(capacity,))

    def write(self, window: np.ndarray, label: int, user_idx: int):
        if self.count >= self.capacity:
            self._resize(int(self.capacity * 1.25))
        self.X[self.count]   = window
        self.y[self.count]   = label
        self.uid[self.count] = user_idx
        self.count += 1

    def _resize(self, new_cap: int):
        for attr in ["X", "y", "uid"]:
            getattr(self, attr).flush()
        shape_x   = (new_cap, WINDOW_SIZE, N_FEATURES)
        shape_1d  = (new_cap,)
        self.X   = np.memmap(self.x_path,   dtype="float32", mode="r+", shape=shape_x)
        self.y   = np.memmap(self.y_path,   dtype="int32",   mode="r+", shape=shape_1d)
        self.uid = np.memmap(self.uid_path, dtype="int32",   mode="r+", shape=shape_1d)
        self.capacity = new_cap

    def flush(self, x_out, y_out, uid_out):
        n = self.count
        print(f"    Saving {self.split}: {n:,} windows ...")

        x_mm = np.memmap(self.x_path,   dtype="float32", mode="r",
                         shape=(self.capacity, WINDOW_SIZE, N_FEATURES))
        np.save(x_out, x_mm[:n])

        y_mm = np.memmap(self.y_path,   dtype="int32", mode="r", shape=(self.capacity,))
        np.save(y_out, y_mm[:n])

        uid_mm = np.memmap(self.uid_path, dtype="int32", mode="r", shape=(self.capacity,))
        np.save(uid_out, uid_mm[:n])

        del self.X, self.y, self.uid, x_mm, y_mm, uid_mm
        for p in [self.x_path, self.y_path, self.uid_path]:
            try: os.remove(p)
            except OSError: pass

        print(f"    → {os.path.basename(x_out)}  {os.path.basename(uid_out)}")


def estimate_capacity(grouped, frac_start, frac_end):
    total = 0
    for arr in grouped.values():
        n = len(arr)
        s = max(int(n * frac_start), min(WINDOW_SIZE, n) if frac_start == 0 else 0)
        e = int(n * frac_end) if frac_end < 1.0 else n
        sz = max(0, e - s)
        total += max(1, sz - WINDOW_SIZE + 1) if sz >= WINDOW_SIZE else (1 if sz > 0 else 0)
    return int(total * 1.10) + 200


def process_user_slice(arr, start, end, encoder, writer, user_idx: int):
    events = arr[start:end]
    n      = len(events)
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
        writer.write(window, int(labels.any()), user_idx)
        return

    for s in range(n - WINDOW_SIZE + 1):
        writer.write(feat[s:s + WINDOW_SIZE], int(labels[s:s + WINDOW_SIZE].any()), user_idx)


def run(args):
    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="lstm_mmap_v2_")

    try:
        grouped = stream_and_group(args.input)

        print("[encode] Fitting LabelEncoder on train split ...")
        encoder    = fit_encoder(grouped)
        vocab_size = len(encoder.classes_)
        print(f"[encode] {vocab_size} known actions (index 0 = UNK)")

        # Assign sequential integer index to each user (0 reserved for unknown)
        user_list = list(grouped.keys())
        user_to_idx = {uid: i + 1 for i, uid in enumerate(user_list)}
        num_users   = len(user_list) + 1   # +1 for cold-start unknown slot
        print(f"[user-map] {len(user_list)} unique users → indices 1..{len(user_list)}")

        cap_tr = estimate_capacity(grouped, 0.0, SPLIT_TRAIN)
        cap_vl = estimate_capacity(grouped, SPLIT_TRAIN, SPLIT_VAL)
        cap_te = estimate_capacity(grouped, SPLIT_VAL, 1.0)

        writers = {
            "train": MmapWindowWriter(tmp_dir, "train", cap_tr),
            "val":   MmapWindowWriter(tmp_dir, "val",   cap_vl),
            "test":  MmapWindowWriter(tmp_dir, "test",  cap_te),
        }

        total = len(grouped)
        for idx, (uid, arr) in enumerate(grouped.items()):
            n       = len(arr)
            t1      = max(int(n * SPLIT_TRAIN), min(WINDOW_SIZE, n))
            t2      = max(int(n * SPLIT_VAL), t1)
            uidx    = user_to_idx[uid]

            process_user_slice(arr, 0,  t1, encoder, writers["train"], uidx)
            process_user_slice(arr, t1, t2, encoder, writers["val"],   uidx)
            process_user_slice(arr, t2, n,  encoder, writers["test"],  uidx)

            if (idx + 1) % 200 == 0 or (idx + 1) == total:
                print(f" {idx+1}/{total} users "
                      f"train={writers['train'].count:,} "
                      f"val={writers['val'].count:,} "
                      f"test={writers['test'].count:,}")

        del grouped

        def out(name): return os.path.join(args.out_dir, name)

        writers["train"].flush(out("X_train.npy"), out("y_train.npy"), out("uid_train.npy"))
        writers["val"].flush(  out("X_val.npy"),   out("y_val.npy"),   out("uid_val.npy"))
        writers["test"].flush( out("X_test.npy"),  out("y_test.npy"),  out("uid_test.npy"))

        # Save encoder and user map
        with open(out("action_encoder.pkl"), "wb") as f:
            pickle.dump(encoder, f)

        user_map_payload = {
            "user_to_idx": user_to_idx,
            "num_users": num_users,
            "note": "Index 0 is reserved for unknown/cold-start users.",
        }
        with open(out("user_map.json"), "w") as f:
            json.dump(user_map_payload, f, indent=2)

        print(f"\n✅ Done.  uid_train/val/test.npy saved alongside X and y files.")
        print(f"   Pass --user-id-dir {args.out_dir} to train_lstm_model_c.py")
        print(f"   num_users = {num_users}  (use this for --num-users flag)")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args():
    p = argparse.ArgumentParser(description="LSTM preprocessing v2 — saves user IDs")
    p.add_argument("--input",    default="synthetic_s3_training.json")
    p.add_argument("--out-dir",  default="./output")
    p.add_argument("--dry-run",  action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
