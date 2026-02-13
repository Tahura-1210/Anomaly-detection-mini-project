import os
import joblib
import time
import json
import pandas as pd
import numpy as np
from datetime import datetime

# BASE project directory (edit if needed)
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

# artifact paths (try several names for robustness)
MODEL_CANDIDATES = [
    os.path.join(BASE, "outputs", "best_model.pkl"),
    os.path.join(BASE, "outputs", "best_model.joblib"),
    os.path.join(BASE, "outputs", "best_model"),
    os.path.join(BASE, "outputs", "rf_model.joblib"),
]
SCALER_CANDIDATES = [
    os.path.join(BASE, "outputs", "best_scaler.pkl"),
    os.path.join(BASE, "outputs", "best_scaler.joblib"),
    os.path.join(BASE, "outputs", "scaler.joblib"),
]
FEATURES_PATH = os.path.join(BASE, "outputs", "features.txt")
ALERTS_FILE = os.path.join(BASE, "data", "alerts.jsonl")

def _locate(path_list):
    for p in path_list:
        if os.path.exists(p):
            return p
    return None

MODEL_PATH = _locate(MODEL_CANDIDATES)
SCALER_PATH = _locate(SCALER_CANDIDATES)

if MODEL_PATH is None:
    raise FileNotFoundError("Model not found - expected one of: " + ", ".join(MODEL_CANDIDATES))
if not os.path.exists(FEATURES_PATH):
    raise FileNotFoundError("Features file not found: " + FEATURES_PATH)

print("Loading model from:", MODEL_PATH)
model = joblib.load(MODEL_PATH)

if SCALER_PATH:
    print("Loading scaler from:", SCALER_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    print("No scaler found; predictions will run without scaling.")
    scaler = None

with open(FEATURES_PATH, "r") as f:
    FEATURES = [line.strip() for line in f.readlines() if line.strip()]

print(f"Loaded {len(FEATURES)} features.")

def make_vector_from_dict(sample: dict):
    """
    Ensure ordering and fill missing features with 0.
    Returns 2D numpy array (1, n_features).
    """
    row = []
    for feat in FEATURES:
        v = sample.get(feat, 0)
        # try convert to numeric; if not possible fill 0
        try:
            row.append(float(v))
        except Exception:
            row.append(0.0)
    arr = np.array(row).reshape(1, -1)
    if scaler is not None:
        arr = scaler.transform(arr)
    return arr

def write_alert_json(sample: dict, proba: float, pred:int):
    alert = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "pred": int(pred),
        "proba": float(proba),
        "reason": "realtime_detection",
        # keep a small preview of features (first 15)
        "sample_preview": {k: float(sample.get(k, 0)) for k in FEATURES[:15]}
    }
    os.makedirs(os.path.dirname(ALERTS_FILE), exist_ok=True)
    with open(ALERTS_FILE, "a") as f:
        f.write(json.dumps(alert) + "\n")

def predict_and_alert(sample: dict, threshold=0.7, write_alert=True):
    """
    sample: dict of feature_name -> value
    threshold: probability threshold to raise an alert
    """
    x = make_vector_from_dict(sample)
    # if model supports predict_proba, use prob for class 1
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)[0][1]
        pred = int(proba >= threshold)
    else:
        pred = int(model.predict(x)[0])
        proba = float(pred)
    if write_alert and pred == 1:
        write_alert_json(sample, proba, pred)
    return {"pred": int(pred), "proba": float(proba)}

# quick test helper (simulate)
if __name__ == "__main__":
    demo = {f: 0 for f in FEATURES}
    demo["Flow Duration"] = 100
    demo["Total Fwd Packets"] = 10
    demo["Total Backward Packets"] = 1
    print("Demo predict:", predict_and_alert(demo))
