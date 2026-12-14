import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score

RS = 102
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
feats = [c for c in train.columns if c != target]
cat_cols = [
    c
    for c in feats
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
num_cols = [c for c in feats if c not in cat_cols]


def add_feats(X):
    X = X.copy()
    X["pdays_none"] = (X["pdays"] == 999).astype(int)
    X["pdays_clean"] = X["pdays"].where(X["pdays"] != 999, np.nan)
    return X


enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
Xtr_raw = add_feats(train[feats])
enc.fit(Xtr_raw[cat_cols].astype(str))
all_cols = cat_cols + [c for c in Xtr_raw.columns if c not in cat_cols]


def preprocess(X):
    X = add_feats(X[feats])
    out = X.copy()
    out[cat_cols] = enc.transform(X[cat_cols].astype(str))
    return out[all_cols]


Xtr = preprocess(train)
ytr = (train[target] == "yes").astype(int).values
Xva = preprocess(val)
yva = (val[target] == "yes").astype(int).values

cat_mask = [c in cat_cols for c in all_cols]
model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=500,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    categorical_features=cat_mask,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    random_state=RS,
)
model.fit(Xtr, ytr)


def predict(X):
    """X: pandas DataFrame with the original feature columns. Returns array of 'no'/'yes' labels."""
    p = model.predict(preprocess(X))
    return np.where(p == 1, "yes", "no")


pred = predict(val)
print("Validation accuracy:", accuracy_score(val[target].values, pred))

if os.path.exists("./input/test.csv"):
    os.makedirs("./working", exist_ok=True)
    test = pd.read_csv("./input/test.csv")
    pd.DataFrame({"y": predict(test)}).to_csv("./working/submission.csv", index=False)
