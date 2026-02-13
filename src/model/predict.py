import joblib
import pandas as pd
import yaml
import os

# Load model
model = joblib.load("../../outputs/rf_model.joblib")
print("Model loaded successfully!")

# Load config to get final feature list
config_path = "../../config.yaml"

with open("../../config.yaml", "r") as f:
    config = yaml.safe_load(f)

feature_list = config["preprocessing"]["selected_features"]

def predict_single(sample_dict):
    # Convert sample to DataFrame
    df = pd.DataFrame([sample_dict])

    # Ensure all 66 features exist (missing = 0)
    for col in feature_list:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns to match training order
    df = df[feature_list]

    # Predict
    pred = model.predict(df)[0]
    label = "BENIGN" if pred == 0 else "ATTACK"
    return label


# ------------------------------
# YOUR SAMPLE INPUT (PUT ANY REAL VALUES)
# ------------------------------
sample = {
    "Flow Duration": 1000,
    "Total Fwd Packets": 20,
    "Total Backward Packets": 5,
    "Flow IAT Mean": 200,
    "Flow Bytes/s": 3000
    # ✔ Only 5 values bhi chalega, baaki 61 features auto fill = 0
}

result = predict_single(sample)
print("Prediction:", result)

