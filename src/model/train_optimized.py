import os
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# =====================================================
# 1. LOAD NUMPY DATA
# =====================================================

print("Loading dataset...")
base = "C:/Users/tahur/Documents/Project/DDoS-Detection/outputs"

X_train = np.load(os.path.join(base, "X_train.npy"))
X_test  = np.load(os.path.join(base, "X_test.npy"))
y_train = np.load(os.path.join(base, "y_train.npy"))
y_test  = np.load(os.path.join(base, "y_test.npy"))

print(f"Train shape: {X_train.shape}")
print(f"Test shape:  {X_test.shape}")

# =====================================================
# 2. SCALE DATA
# =====================================================

print("\nScaling data...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(base, "best_scaler.pkl"))

# =====================================================
# 3. OPTIMIZED RANDOM FOREST MODEL
# =====================================================

print("\nTraining optimized RandomForest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    n_jobs=-1,
    bootstrap=True,
    verbose=1
)

model.fit(X_train_scaled, y_train)

print("\nSaving model...")
joblib.dump(model, os.path.join(base, "best_model.pkl"))

# =====================================================
# 4. EVALUATE
# =====================================================

print("\nEvaluating model...")

preds = model.predict(X_test_scaled)
acc = accuracy_score(y_test, preds)

print(f"\nAccuracy: {acc}")

print("\nClassification Report:")
report = classification_report(y_test, preds)
print(report)

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, preds)
print(cm)

# =====================================================
# 5. SAVE REPORT
# =====================================================

report_path = os.path.join(base, "model_report.txt")

with open(report_path, "w") as f:
    f.write("===== MODEL REPORT =====\n\n")
    f.write(f"Accuracy: {acc}\n\n")
    f.write("Classification Report:\n")
    f.write(report + "\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm) + "\n")

print(f"\nSaved report → {report_path}")
print("\n🎉 Optimized training complete!")
