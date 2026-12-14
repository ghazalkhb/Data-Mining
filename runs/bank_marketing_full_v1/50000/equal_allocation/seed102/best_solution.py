import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
feature_cols = [c for c in train.columns if c != target]
cat_cols = [
    c
    for c in feature_cols
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
num_cols = [c for c in feature_cols if c not in cat_cols]

encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
encoder.fit(train[cat_cols].astype(str))


def preprocess(X):
    X = X.copy()
    cats = encoder.transform(X[cat_cols].astype(str))
    nums = X[num_cols].apply(pd.to_numeric, errors="coerce").copy()
    nums["pdays_contacted"] = (nums["pdays"] != 999).astype(int)
    out = np.hstack([nums.values.astype(float), cats])
    return out


n_num = len(num_cols) + 1
cat_mask = np.array([False] * n_num + [True] * len(cat_cols))

y_train = (train[target] == "yes").astype(int).values
y_val = (val[target] == "yes").astype(int).values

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
model.fit(preprocess(train[feature_cols]), y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X containing the feature columns.
    Returns a 1-D numpy array of string labels."""
    p = model.predict(preprocess(X[feature_cols]))
    return np.where(p == 1, "yes", "no")


preds = predict(val)
acc = accuracy_score(val[target].values, preds)
print(f"Validation accuracy: {acc:.4f}")
