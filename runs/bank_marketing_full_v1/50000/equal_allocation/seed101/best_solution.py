import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score
import os

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

TARGET = "y"
feature_cols = [c for c in train.columns if c != TARGET]
cat_cols = [
    c
    for c in feature_cols
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
num_cols = [c for c in feature_cols if c not in cat_cols]

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
)
encoder.fit(train[cat_cols].astype(object))


def _prep(X):
    X = X.copy()
    out = pd.DataFrame(index=X.index)
    for c in num_cols:
        out[c] = pd.to_numeric(X[c], errors="coerce")
    out["pdays_never"] = (out["pdays"] == 999).astype(int)
    out["pdays"] = out["pdays"].replace(999, np.nan)
    enc = encoder.transform(X[cat_cols].astype(object))
    for i, c in enumerate(cat_cols):
        out[c] = enc[:, i]
    return out


X_train = _prep(train[feature_cols])
cat_mask = [c in cat_cols for c in X_train.columns]
y_train = (train[TARGET] == "yes").astype(int).values

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=500,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=30,
    categorical_features=cat_mask,
    random_state=101,
)
model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X containing the
    feature columns (same as train.csv without 'y'). Returns a 1-D numpy array."""
    X = X.reindex(columns=feature_cols)
    p = model.predict(_prep(X))
    return np.where(p == 1, "yes", "no")


val_pred = predict(val[feature_cols])
acc = accuracy_score(val[TARGET], val_pred)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"y": val_pred}).to_csv("./working/submission.csv", index=False)
