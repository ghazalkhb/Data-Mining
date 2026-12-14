import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score

RS = 101
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
cat_cols = [
    c
    for c in train.columns
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
cat_cols = [c for c in cat_cols if c != target]
num_cols = [c for c in train.columns if c not in cat_cols + [target]]
feat_cols = cat_cols + num_cols

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
enc.fit(train[cat_cols].astype(object))


def prep(X):
    X = X.copy()
    out = pd.DataFrame(index=X.index)
    out[cat_cols] = enc.transform(X[cat_cols].astype(object))
    for c in num_cols:
        out[c] = pd.to_numeric(X[c], errors="coerce")
    out["pdays_never"] = (out["pdays"] == 999).astype(int)
    out["pdays"] = out["pdays"].replace(999, np.nan)
    return out[cat_cols + num_cols + ["pdays_never"]]


Xtr = prep(train[feat_cols])
ytr = (train[target] == "yes").astype(int).values
Xva = prep(val[feat_cols])
yva = (val[target] == "yes").astype(int).values

cat_mask = [c in cat_cols for c in Xtr.columns]
model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=300,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    categorical_features=cat_mask,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=RS,
)
model.fit(Xtr, ytr)


def predict(X):
    """X: pandas DataFrame with the original feature columns (target optional).
    Returns a 1-D numpy array of labels 'no'/'yes'."""
    p = model.predict(prep(X[feat_cols]))
    return np.where(p == 1, "yes", "no")


preds = predict(val)
acc = accuracy_score(val[target].values, preds)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"y": preds}).to_csv("./working/submission.csv", index=False)
