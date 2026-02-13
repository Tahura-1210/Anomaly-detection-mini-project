import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def evaluate_model():
    print("Loading test data...")
    X_test = np.load("outputs/X_test.npy")
    y_test = np.load("outputs/y_test.npy")

    print("Loading model...")
    model = joblib.load("outputs/rf_model.joblib")

    print("Running predictions...")
    y_pred = model.predict(X_test)

    print("\n===== MODEL EVALUATION =====\n")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    evaluate_model()
