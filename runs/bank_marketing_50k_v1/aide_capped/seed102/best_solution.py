import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score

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

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
enc.fit(train[cat_cols])


def prep(X):
    X = X.copy()
    out = X[num_cols].astype(float).copy()
    out["pdays_contacted"] = (X["pdays"] != 999).astype(float)
    out["pdays"] = X["pdays"].replace(999, np.nan).astype(float)
    cats = pd.DataFrame(enc.transform(X[cat_cols]), columns=cat_cols, index=X.index)
    out = pd.concat([out, cats], axis=1)
    return out


Xtr = prep(train[feats])
ytr = (train[target] == "yes").astype(int).values
Xva = prep(val[feats])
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
    random_state=102,
)


# categorical features need non-negative values; shift unknown(-1) to a valid code
def fix(X):
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].replace(-1, 99).astype(float)
    return X


# map codes to compact non-negative ints (< 255)
Xtr_f, Xva_f = fix(Xtr), fix(Xva)
model.fit(Xtr_f, ytr)


def predict(X):
    """X: pandas DataFrame with the original feature columns (no 'y').
    Returns a 1-D numpy array of labels 'no'/'yes'."""
    Xp = fix(prep(X[feats]))
    pred = model.predict(Xp)
    return np.where(pred == 1, "yes", "no")


preds = predict(val)
acc = accuracy_score(val[target].values, preds)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"y": preds}).to_csv("./working/val_predictions.csv", index=False)
