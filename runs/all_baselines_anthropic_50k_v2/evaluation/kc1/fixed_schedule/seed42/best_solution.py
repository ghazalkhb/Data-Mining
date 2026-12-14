import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

np.random.seed(42)

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "defects"

feature_cols = [c for c in train.columns if c != TARGET]


def to_numeric_frame(X):
    X = X.copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan
    X = X[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


def add_features(X):
    X = X.copy()
    eps = 1.0
    X["comment_density"] = X["lOComment"] / (X["loc"] + eps)
    X["blank_ratio"] = X["lOBlank"] / (X["loc"] + eps)
    X["op_rep"] = X["total_Op"] / (X["uniq_Op"] + eps)
    X["opnd_rep"] = X["total_Opnd"] / (X["uniq_Opnd"] + eps)
    return X


def transform_log(X):
    X = X.clip(lower=0)
    return np.log1p(X)


# Fit preprocessing on training data only
Xtr_raw = add_features(to_numeric_frame(train[feature_cols]))
imputer = SimpleImputer(strategy="median")
Xtr_imp = imputer.fit_transform(Xtr_raw)
cols_all = list(Xtr_raw.columns)
scaler = StandardScaler()
Xtr = scaler.fit_transform(transform_log(pd.DataFrame(Xtr_imp, columns=cols_all)))
ytr = train[TARGET].astype(int).values

model = LogisticRegression(C=0.5, max_iter=2000, random_state=42)
model.fit(Xtr, ytr)


def predict(X):
    """Predict defect labels (bool) for a DataFrame of feature columns.
    X: pandas DataFrame with the same feature columns as train.csv (target optional).
    Returns a 1-D numpy array of booleans."""
    Xr = add_features(to_numeric_frame(X))
    Xi = imputer.transform(Xr)
    Xs = scaler.transform(transform_log(pd.DataFrame(Xi, columns=cols_all)))
    return model.predict(Xs).astype(bool)


preds = predict(val[feature_cols])
acc = accuracy_score(val[TARGET].astype(bool).values, preds)
print(f"Validation accuracy: {acc:.4f}")
