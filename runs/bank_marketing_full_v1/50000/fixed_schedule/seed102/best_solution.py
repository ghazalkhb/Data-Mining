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

enc = OrdinalEncoder(
    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
)
enc.fit(train[cat_cols].astype(object))


def preprocess(X):
    """Convert raw feature DataFrame into model matrix using fitted encoders."""
    X = X.copy()
    num = X[num_cols].astype(float).copy()
    num["pdays_flag"] = (X["pdays"] == 999).astype(float)
    cats = enc.transform(X[cat_cols].astype(object))
    cats = pd.DataFrame(cats, columns=cat_cols, index=X.index)
    return pd.concat([cats, num], axis=1)


Xtr = preprocess(train[feats])
ytr = (train[target] == "yes").astype(int).values
Xva = preprocess(val[feats])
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
# categorical features need non-negative values; shift unknown (-1) handled below
Xtr_m = Xtr.copy()
Xva_m = Xva.copy()
for c in cat_cols:
    Xtr_m[c] = Xtr_m[c] + 1
    Xva_m[c] = Xva_m[c] + 1
model.fit(Xtr_m, ytr)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame of feature columns."""
    P = preprocess(X[feats])
    for c in cat_cols:
        P[c] = P[c] + 1
    pred = model.predict(P)
    return np.where(pred == 1, "yes", "no")


acc = accuracy_score(val[target].values, predict(val[feats]))
print(f"Validation accuracy: {acc:.4f}")

if os.path.exists("./input/test.csv"):
    os.makedirs("./working", exist_ok=True)
    test = pd.read_csv("./input/test.csv")
    pd.DataFrame({"y": predict(test[feats])}).to_csv(
        "./working/submission.csv", index=False
    )
