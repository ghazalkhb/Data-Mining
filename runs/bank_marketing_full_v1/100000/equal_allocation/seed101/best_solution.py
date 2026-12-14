import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score

SEED = 101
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

MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ]
    )
}
extra_names = []


def preprocess(X):
    X = X.copy()
    for c in feats:
        if c not in X.columns:
            X[c] = np.nan
    X = X[feats]
    cats = enc.transform(X[cat_cols].astype(object))
    nums = X[num_cols].apply(pd.to_numeric, errors="coerce").copy()
    if "pdays" in nums:
        nums["pdays_never"] = (nums["pdays"] >= 999).astype(int)
        nums["pdays"] = nums["pdays"].where(nums["pdays"] < 999, np.nan)
    else:
        nums["pdays_never"] = 0
    ex = pd.DataFrame(index=X.index)
    if "euribor3m" in nums and "nr.employed" in nums:
        ex["eur_emp"] = nums["euribor3m"] * nums["nr.employed"] / 1000.0
    if "emp.var.rate" in nums and "cons.conf.idx" in nums:
        ex["emp_conf"] = nums["emp.var.rate"] * nums["cons.conf.idx"]
    if "cons.price.idx" in nums and "cons.conf.idx" in nums:
        ex["price_conf"] = nums["cons.price.idx"] - nums["cons.conf.idx"]
    if "previous" in nums:
        ex["prev_any"] = (nums["previous"] > 0).astype(int)
        if "campaign" in nums:
            ex["camp_ratio"] = nums["campaign"] / (nums["previous"] + 1.0)
    if "campaign" in nums:
        ex["log_campaign"] = np.log1p(nums["campaign"].clip(lower=0))
    if "age" in nums:
        ex["age_bin"] = nums["age"] // 10
    if "month" in X.columns:
        ex["month_num"] = X["month"].map(MONTHS).astype(float)
    if "poutcome" in X.columns:
        ex["pout_success"] = (X["poutcome"] == "success").astype(int)
    out = np.hstack([cats, nums.values.astype(float), ex.values.astype(float)])
    return out


n_extra = preprocess(train[feats].head(5)).shape[1] - len(cat_cols) - len(num_cols) - 1
cat_mask = [True] * len(cat_cols) + [False] * (len(num_cols) + 1 + n_extra)

ytr = (train[target] == "yes").astype(int).values
yva = (val[target] == "yes").astype(int).values

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=300,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    categorical_features=cat_mask,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=SEED,
)


def prep(X):
    A = preprocess(X)
    A[:, : len(cat_cols)] += 1
    return A


model.fit(prep(train[feats]), ytr)


def predict(X):
    """X: pandas DataFrame with feature columns. Returns array of 'yes'/'no' labels."""
    p = model.predict(prep(X))
    return np.where(p == 1, "yes", "no")


pred = predict(val[feats])
acc = accuracy_score(val[target].values, pred)
print("Validation accuracy:", acc)

test_path = "./input/test.csv"
if os.path.exists(test_path):
    os.makedirs("./working", exist_ok=True)
    te = pd.read_csv(test_path)
    tf = te[[c for c in feats if c in te.columns]]
    pd.DataFrame({"y": predict(tf)}).to_csv("./working/submission.csv", index=False)
