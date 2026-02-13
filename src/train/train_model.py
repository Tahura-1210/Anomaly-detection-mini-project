import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATASET = r"F:\tahura\Project\DDoS-Detection\outputs\processed.csv"

print("\n▶ Loading processed.csv ...")
df = pd.read_csv(DATASET)
print("✔ Dataset loaded:", df.shape)

# -----------------------------------------------------------
# CLEAN COLUMN NAMES
# -----------------------------------------------------------
df.columns = (
    df.columns.str.strip()
    .str.replace(" ", "_")
    .str.replace("-", "_")
)

# -----------------------------------------------------------
# CHECK LABEL COLUMN EXISTS
# -----------------------------------------------------------
if "Label" not in df.columns:
    print("❌ ERROR: 'Label' column NOT FOUND")
    print("Available columns:", df.columns.tolist())
    exit()

# -----------------------------------------------------------
# DATA CLEANING: FIX INF, NAN, LARGE VALUES
# -----------------------------------------------------------
print("\n▶ Cleaning dataset...")

# Replace inf / -inf with NaN
df = df.replace([np.inf, -np.inf], np.nan)

# Fill NaN with column mean (safe method)
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Clip extremely large values
df[numeric_cols] = df[numeric_cols].clip(lower=-1e9, upper=1e9)

print("✔ Cleaning complete")

# -----------------------------------------------------------
# SPLIT FEATURES + LABEL
# -----------------------------------------------------------
X = df.drop("Label", axis=1)
y = df["Label"]

# -----------------------------------------------------------
# ENCODE LABELS
# -----------------------------------------------------------
print("\n▶ Encoding labels...")
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

joblib.dump(label_encoder, r"F:\tahura\Project\DDoS-Detection\outputs\label_encoder.pkl")
print("✔ Saved label_encoder.pkl")

# -----------------------------------------------------------
# TRAIN / TEST SPLIT
# -----------------------------------------------------------
print("\n▶ Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------------------------
# TRAIN MODEL
# -----------------------------------------------------------
print("\n▶ Training RandomForest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
print("✔ Model training completed")

# -----------------------------------------------------------
# EVALUATE MODEL
# -----------------------------------------------------------
print("\n▶ Evaluating model...")
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------------------------------------
# SAVE MODEL
# -----------------------------------------------------------
joblib.dump(model, r"F:\tahura\Project\DDoS-Detection\outputs\ddos_model.pkl")
print("\n✔ Saved ddos_model.pkl")

print("\n🚀 TRAINING COMPLETE — MODEL READY FOR DEPLOYMENT!")