import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

TARGET = "defects"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

feature_cols = [c for c in train.columns if c != TARGET]


def make_features(X):
    """Build the feature frame (raw columns + a few engineered ratios), robust to missing columns."""
    X = (
        X.reindex(columns=feature_cols)
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
    )
    X = X.replace([np.inf, -np.inf], np.nan)
    out = X.copy()
    loc = X["loc"].clip(lower=1)
    out["code_ratio"] = X["lOCode"] / loc
    out["comment_ratio"] = X["lOComment"] / loc
    out["blank_ratio"] = X["lOBlank"] / loc
    out["op_x_opnd"] = X["uniq_Op"] * X["uniq_Opnd"]
    out["complexity_per_loc"] = X["v(g)"] / loc
    return out


def signed_log(A):
    return np.sign(A) * np.log1p(np.abs(A))


Xtr_raw = make_features(train[feature_cols])
ytr = train[TARGET].astype(int).values
imputer = SimpleImputer(strategy="median")
imputer.fit(Xtr_raw)


def preprocess(X):
    return signed_log(imputer.transform(make_features(X)))


model = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_leaf=3,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
)
model.fit(preprocess(train[feature_cols]), ytr)


def predict(X):
    """Predict defect labels.

    X: pandas DataFrame containing the feature columns (the target column is optional/ignored).
    Returns: 1-D numpy array of booleans (True = defective).
    """
    return model.predict(preprocess(X)).astype(bool)


pred = predict(val[feature_cols])
acc = accuracy_score(val[TARGET].astype(bool).values, pred)
print(f"Validation accuracy: {acc:.4f}")
