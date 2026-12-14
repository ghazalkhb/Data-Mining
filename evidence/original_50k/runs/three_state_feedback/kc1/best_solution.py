import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "defects"


def to_int(y):
    return y.astype(str).str.lower().isin(["true", "1", "1.0"]).astype(int).values


y_train = to_int(train[TARGET])
y_val = to_int(val[TARGET])
FEATURES = [c for c in train.columns if c != TARGET]


def engineer(X):
    """Coerce to numeric, add ratio features, apply signed log1p."""
    X = X[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    eps = 1.0
    X["comment_ratio"] = (X["lOComment"] + X["locCodeAndComment"]) / (X["loc"] + eps)
    X["blank_ratio"] = X["lOBlank"] / (X["loc"] + eps)
    X["opnd_op_ratio"] = X["total_Opnd"] / (X["total_Op"] + eps)
    X["cplx_per_loc"] = X["v(g)"] / (X["loc"] + eps)
    X["branch_per_loc"] = X["branchCount"] / (X["loc"] + eps)
    return X


def slog(A):
    return np.sign(A) * np.log1p(np.abs(A))


imputer = SimpleImputer(strategy="median")
Xtr = slog(imputer.fit_transform(engineer(train)))

model = RandomForestClassifier(
    n_estimators=500,
    min_samples_leaf=3,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)
model.fit(Xtr, y_train)


def predict(X):
    """X: pandas DataFrame with the feature columns. Returns 1-D array of
    predicted labels (bool: True = defect)."""
    A = slog(imputer.transform(engineer(X)))
    return model.predict(A).astype(bool)


val_pred = predict(val.drop(columns=[TARGET]))
acc = accuracy_score(y_val, val_pred.astype(int))
print(f"Validation accuracy: {acc:.6f}")

if os.path.exists("./input/test.csv"):
    test = pd.read_csv("./input/test.csv")
    os.makedirs("./working", exist_ok=True)
    pd.DataFrame({TARGET: predict(test)}).to_csv(
        "./working/submission.csv", index=False
    )
