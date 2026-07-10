"""Predict Iris class for given features.
Usage examples:
  python predict.py 5.1 3.5 1.4 0.2
  python predict.py --interactive
"""
import os
import sys
import joblib
import numpy as np

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "iris_model.joblib")
META_PATH = os.path.join(ARTIFACT_DIR, "meta.npz")


def predict_from_array(arr):
    clf = joblib.load(MODEL_PATH)
    meta = np.load(META_PATH, allow_pickle=True)
    target_names = meta["target_names"]
    pred = clf.predict([arr])[0]
    print("Predicted class:", target_names[pred])


def interactive():
    print("Enter four features: sepal_length sepal_width petal_length petal_width")
    vals = input("features> ").strip().split()
    if len(vals) != 4:
        print("Need 4 numeric values")
        return
    arr = [float(v) for v in vals]
    predict_from_array(arr)


def main():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Run `python train.py` first.")
        return
    if not os.path.exists(META_PATH):
        print("Metadata missing. Run `python train.py` first.")
        return

    if len(sys.argv) == 2 and sys.argv[1] == "--interactive":
        interactive()
        return

    if len(sys.argv) != 5:
        print("Usage: python predict.py sepal_length sepal_width petal_length petal_width")
        print("Or: python predict.py --interactive")
        return

    arr = [float(x) for x in sys.argv[1:5]]
    predict_from_array(arr)


if __name__ == "__main__":
    main()
