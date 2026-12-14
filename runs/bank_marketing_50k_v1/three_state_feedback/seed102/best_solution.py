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
feat_cols = [c for c in train.columns if c != target]
cat_cols = [
    c
    for c in feat_cols
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
num_cols = [c for c in feat_cols if c not in cat_cols]

classes = np.array(sorted(train[target].unique()))
y_train = (train[target] == classes[1]).astype(int).values
y_val = (val[target] == classes[1]).astype(int).values

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
)
encoder.fit(train[cat_cols].astype(object))


def preprocess(X):
    X = X.copy()
    for c in feat_cols:
        if c not in X.columns:
            X[c] = np.nan
    X = X[feat_cols]
    cats = encoder.transform(X[cat_cols].astype(object))
    nums = X[num_cols].apply(pd.to_numeric, errors="coerce").copy()
    out = pd.DataFrame(nums.values, columns=num_cols, index=X.index)
    if "pdays" in out.columns:
        out["pdays_never"] = (out["pdays"] == 999).astype(float)
        out["pdays"] = out["pdays"].replace(999, np.nan)
    cat_df = pd.DataFrame(cats, columns=cat_cols, index=X.index)
    full = pd.concat([cat_df, out], axis=1)
    return full


Xtr = preprocess(train[feat_cols])
cat_mask = [c in cat_cols for c in Xtr.columns]


# categorical features in HGB must be non-negative; shift by 1 so unseen (-1) -> 0
def shift(X):
    X = X.copy()
    X[cat_cols] = X[cat_cols] + 1
    return X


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
model.fit(shift(Xtr), y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of feature columns."""
    Xp = shift(preprocess(X))
    return classes[model.predict(Xp)]


preds = predict(val[feat_cols])
acc = accuracy_score(val[target].values, preds)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
if os.path.exists("./input/test.csv"):
    test = pd.read_csv("./input/test.csv")
    pd.DataFrame({"prediction": predict(test)}).to_csv(
        "./working/submission.csv", index=False
    )
else:
    pd.DataFrame({"prediction": preds}).to_csv("./working/submission.csv", index=False)
