import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score

TARGET = "defects"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

FEATURES = [c for c in train.columns if c not in (TARGET, "id")]


def _engineer(X):
    """Add ratio features and log1p transform. Returns a numpy array."""
    X = pd.DataFrame(X, columns=FEATURES).copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.clip(lower=0)
    eps = 1.0
    X["comment_ratio"] = X["lOComment"] / (X["loc"] + eps)
    X["blank_ratio"] = X["lOBlank"] / (X["loc"] + eps)
    X["op_ratio"] = X["total_Op"] / (X["total_Opnd"] + eps)
    X["uniq_ratio"] = X["uniq_Op"] / (X["uniq_Opnd"] + eps)
    X["cx_per_loc"] = X["v(g)"] / (X["loc"] + eps)
    X["branch_per_loc"] = X["branchCount"] / (X["loc"] + eps)
    return np.log1p(X.values.astype(float))


lr = Pipeline(
    [
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(C=0.3, max_iter=2000, random_state=42)),
    ]
)
rf = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42
)
hgb = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_depth=3,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
)

ens = VotingClassifier([("lr", lr), ("rf", rf), ("hgb", hgb)], voting="soft")

pipe = Pipeline(
    [
        ("fe", FunctionTransformer(_engineer, validate=False)),
        ("imp", SimpleImputer(strategy="median")),
        ("ens", ens),
    ]
)

X_train = train[FEATURES]
y_train = train[TARGET].astype(int)
X_val = val[FEATURES]
y_val = val[TARGET].astype(int)

pipe.fit(X_train, y_train)


def predict(X):
    """Predict defect labels.

    X: pandas DataFrame containing the feature columns (same names as training).
    Returns: 1-D numpy array of booleans (True = defect).
    """
    X = X.reindex(columns=FEATURES)
    return pipe.predict(X).astype(bool)


val_pred = predict(X_val)
acc = accuracy_score(y_val.astype(bool), val_pred)
print(f"Validation accuracy: {acc:.6f}")

test_path = "./input/test.csv"
if os.path.exists(test_path):
    test = pd.read_csv(test_path)
    os.makedirs("./working", exist_ok=True)
    preds = predict(test)
    sub = pd.DataFrame({"defects": preds})
    if "id" in test.columns:
        sub.insert(0, "id", test["id"].values)
    sub.to_csv("./working/submission.csv", index=False)
