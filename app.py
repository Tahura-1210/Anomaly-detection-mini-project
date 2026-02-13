import streamlit as st
import pandas as pd
import joblib
import numpy as np
import json   # <-- IMPORTANT (missing earlier)

# ---------------------------
# Load model + encoder + scaler
# ---------------------------
MODEL_PATH = "outputs/ddos_model.pkl"
SCALER_PATH = "outputs/best_scaler.pkl"
ENCODER_PATH = "outputs/label_encoder.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

st.set_page_config(page_title="DDoS Attack Detection", layout="wide")

st.title("🛡️ Real-Time DDoS Attack Detection System")
st.write("Upload network flow data to detect whether it is BENIGN or an ATTACK.")

# -------------------------------------------------
# Feature list (MUST match training)
# -------------------------------------------------
with open("outputs/features.json", "r") as f:
    FEATURES = json.load(f)        # <-- FIXED

uploaded_file = st.file_uploader("Upload CSV File for Prediction", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.write("### 🔍 Uploaded Data Preview:")
    st.dataframe(df.head())

    # Ensure all required features exist
    missing = [f for f in FEATURES if f not in df.columns]
    
    if missing:
        st.error(f"❌ Missing required features in CSV:\n{missing}")

    else:
        # Extract only trained features
        X = df[FEATURES]

        # Scale input
        X_scaled = scaler.transform(X)

        # Predict
        predictions = model.predict(X_scaled)
        labels = label_encoder.inverse_transform(predictions)

        # Add output column
        df["Prediction"] = labels

        st.success("✔ Prediction Completed Successfully!")
        st.write("### 🧾 Prediction Results:")
        st.dataframe(df.head(20))

        # Download results
        csv = df.to_csv(index=False).encode()
        st.download_button("📥 Download Prediction Results", csv, "predictions.csv")