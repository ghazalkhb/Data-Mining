import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
target = "defects"
feature_cols = [c for c in train.columns if c != target]


def to_label(s):
    if s.dtype == bool:
        return s.astype(int)
    return s.map(lambda v: 1 if str(v).lower() in ("true", "1", "1.0") else 0).astype(
        int
    )


def prep(X):
    X = X[feature_cols].apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    out = X.copy()
    for c in ["loc", "lOCode", "v", "e", "t", "n", "total_Op", "total_Opnd"]:
        if c in X.columns:
            out[c + "_log"] = np.log1p(X[c].clip(lower=0))
    return out


y_tr = to_label(train[target])
y_va = to_label(val[target])

imputer = SimpleImputer(strategy="median")
X_tr = imputer.fit_transform(prep(train))
X_va = imputer.transform(prep(val))

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    max_depth=4,
    min_samples_leaf=20,
    l2_regularization=1.0,
    random_state=42,
)
model.fit(X_tr, y_tr)


def predict(X):
    """X: pandas DataFrame with the feature columns. Returns 1-D numpy array of bool labels (defects)."""
    Z = imputer.transform(prep(X))
    return model.predict(Z).astype(bool)


preds = predict(val)
acc = accuracy_score(y_va.astype(bool), preds)
print(f"Validation accuracy: {acc:.4f}")
