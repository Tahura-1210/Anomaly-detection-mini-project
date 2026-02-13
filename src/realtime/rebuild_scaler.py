import pandas as pd
import json
from sklearn.preprocessing import StandardScaler
import joblib
import os
import numpy as np

BASE = r"C:\Users\tahur\Documents\Project\DDoS-Detection"

PROCESSED = os.path.join(BASE, "outputs", "processed.csv")
FEATURES_JSON = os.path.join(BASE, "outputs", "features.json")
SCALER_OUT = os.path.join(BASE, "outputs", "best_scaler.pkl")

print("Loading processed.csv...")
df = pd.read_csv(PROCESSED)

print("Loading features.json...")
with open(FEATURES_JSON, "r") as f:
    features = json.load(f)

print("Total features in JSON:", len(features))

# KEEP ONLY FEATURES
df = df[features]

print("Data shape before cleaning:", df.shape)

# STEP 1: Replace infinities
df = df.replace([np.inf, -np.inf], np.nan)

# STEP 2: Replace NaN with column mean
df = df.fillna(df.mean())

print("Data shape after cleaning:", df.shape)
print("Any NaN left:", df.isna().sum().sum())

# Train scaler
print("Training scaler...")
scaler = StandardScaler()
scaler.fit(df)

joblib.dump(scaler, SCALER_OUT)

print("Saved scaler to:", SCALER_OUT)
print("scaler.mean_.shape:", scaler.mean_.shape)
