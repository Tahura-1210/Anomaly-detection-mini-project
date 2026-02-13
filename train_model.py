import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

print("▶ Training script started...")

DATA_PATH = r"F:\tahura\Project\DDoS-Detection\data\combined_dataset.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)
print("✔ Dataset loaded:", df.shape)

# Drop rows with missing values
df = df.dropna()

# Split features/target
X = df.drop("Label", axis=1)
y = df["Label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train_scaled, y_train)

# Evaluate
pred = clf.predict(X_test_scaled)
print("\n🎯 Accuracy:", accuracy_score(y_test, pred))
print("\n📊 Classification Report:\n", classification_report(y_test, pred))

# Save model + scaler
os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/ddos_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\n✅ Model saved to: model/ddos_model.pkl")
print("✅ Scaler saved to: model/scaler.pkl")