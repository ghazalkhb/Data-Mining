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
enc.fit(train[cat_cols].fillna("missing").astype(str))


def preprocess(X):
    X = X.copy()
    cats = enc.transform(X[cat_cols].fillna("missing").astype(str))
    nums = X[num_cols].astype(float).copy()
    nums["pdays_flag"] = (nums["pdays"] >= 999).astype(float)
    nums["pdays"] = nums["pdays"].replace(999, np.nan)
    out = np.hstack([cats, nums.values])
    return out


cat_mask = [True] * len(cat_cols) + [False] * (len(num_cols) + 1)

ytr = (train[target] == "yes").astype(int).values
yva = (val[target] == "yes").astype(int).values

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=500,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    categorical_features=cat_mask,
    random_state=102,
)
model.fit(preprocess(train[feats]), ytr)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X containing the feature columns."""
    p = model.predict(preprocess(X[feats]))
    return np.where(p == 1, "yes", "no")


pred = predict(val[feats])
print("Validation accuracy:", accuracy_score(val[target].values, pred))
