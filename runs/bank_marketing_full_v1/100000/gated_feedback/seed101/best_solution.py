import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

RS = 101
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "y"
feat_cols = [c for c in train.columns if c != TARGET]
cat_cols = [
    c
    for c in feat_cols
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
num_cols = [c for c in feat_cols if c not in cat_cols]

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
enc.fit(train[cat_cols].astype(str))
num_medians = train[num_cols].median()


def prep(X):
    X = X.copy()
    cats = enc.transform(X[cat_cols].astype(str)) if cat_cols else np.empty((len(X), 0))
    nums = X[num_cols].apply(pd.to_numeric, errors="coerce").fillna(num_medians)
    out = nums.copy()
    out["never_contacted"] = (nums["pdays"] == 999).astype(int)
    out["euribor_x_emp"] = nums["euribor3m"] * nums["nr.employed"] / 1000.0
    out["age_bucket"] = np.digitize(nums["age"], [25, 35, 45, 55, 65])
    out["log_campaign"] = np.log1p(nums["campaign"])
    for i, c in enumerate(cat_cols):
        out["cat_" + c] = cats[:, i]
    return out.values.astype(float)


Xtr = prep(train[feat_cols])
ytr = (train[TARGET] == "yes").astype(int).values
Xva = prep(val[feat_cols])
yva = (val[TARGET] == "yes").astype(int).values

N_SEEDS = 5


def make_model(seed):
    return GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.06,
        max_depth=3,
        subsample=0.8,
        max_features=0.8,
        min_samples_leaf=20,
        random_state=seed,
    )


def fit_bag(X, y):
    return [make_model(RS + i).fit(X, y) for i in range(N_SEEDS)]


def bag_proba(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


oof = np.zeros(len(ytr))
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RS)
for tr_i, te_i in skf.split(Xtr, ytr):
    ms = fit_bag(Xtr[tr_i], ytr[tr_i])
    oof[te_i] = bag_proba(ms, Xtr[te_i])
ths = np.arange(0.3, 0.71, 0.01)
accs = [accuracy_score(ytr, (oof >= t).astype(int)) for t in ths]
threshold = float(ths[int(np.argmax(accs))])
print("Chosen threshold:", threshold, "OOF acc:", max(accs))

models = fit_bag(Xtr, ytr)


def predict(X):
    """X: pandas DataFrame of feature columns (no 'y'). Returns 1-D array of 'yes'/'no' labels."""
    p = bag_proba(models, prep(X[feat_cols]))
    return np.where(p >= threshold, "yes", "no")


val_pred = predict(val)
print("Validation accuracy:", accuracy_score(val[TARGET].values, val_pred))

for path in ["./input/test.csv"]:
    if os.path.exists(path):
        test = pd.read_csv(path)
        os.makedirs("./working", exist_ok=True)
        pd.DataFrame({"y": predict(test)}).to_csv(
            "./working/submission.csv", index=False
        )
