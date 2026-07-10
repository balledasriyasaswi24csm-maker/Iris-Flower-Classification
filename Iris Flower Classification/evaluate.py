"""Evaluate saved Iris classifier.
Usage: python evaluate.py
"""
import os
import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "iris_model.joblib")


def main():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Run `python train.py` first.")
        return

    clf = joblib.load(MODEL_PATH)
    data = load_iris()
    X, y = data.data, data.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names))


if __name__ == "__main__":
    main()
