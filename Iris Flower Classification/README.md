# Iris Flower Classification

Minimal Python project that trains a RandomForest classifier on the Iris dataset (from scikit-learn).

Files:
- [train.py](train.py#L1): Train and save a classifier to `artifacts/`.
- [evaluate.py](evaluate.py#L1): Evaluate the saved classifier.
- [predict.py](predict.py#L1): Predict a class from four features.
- [requirements.txt](requirements.txt#L1): Python dependencies.

Quick start

1. Create a virtualenv and activate it (optional but recommended):

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# or on cmd
.venv\Scripts\activate.bat
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model:

```bash
python train.py
```

4. Evaluate:

```bash
python evaluate.py
```

5. Predict interactively:

```bash
python predict.py --interactive
```

If you want me to run the training here, I can attempt it now (I may need you to install dependencies first).