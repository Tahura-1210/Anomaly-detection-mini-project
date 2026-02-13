import os
import joblib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

config_path = os.path.join(BASE_DIR, "config.yaml")
dataset_path = os.path.join(BASE_DIR, "outputs", "processed.csv")

with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

label_col = cfg["label_column"]

print("Loading dataset:", dataset_path)
df = pd.read_csv(dataset_path)

# Split
X = df.drop(label_col, axis=1)
y = df[label_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    n_jobs=-1,
    random_state=42
)

print("Training model...")
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"Accuracy: {acc:.4f}")

# Save model
model_path = os.path.join(BASE_DIR, "outputs", "rf_model.joblib")
joblib.dump(model, model_path)

print("Model saved to:", model_path)
