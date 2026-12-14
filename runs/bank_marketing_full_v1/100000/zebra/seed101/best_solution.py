import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

RS = 101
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


def add_features(df):
    df = df.copy()
    df["pdays_never"] = (df["pdays"] == 999).astype(int)
    df["pdays"] = df["pdays"].replace(999, np.nan)
    df["log_campaign"] = np.log1p(df["campaign"].clip(lower=0))
    df["age_bin"] = pd.cut(
        df["age"], [0, 25, 35, 45, 55, 65, 200], labels=False
    ).astype(float)
    df["eur_emp"] = df["euribor3m"] * df["nr.employed"] / 1000.0
    return df


Xtr_f = add_features(train[feature_cols])
new_num = num_cols + ["pdays_never", "log_campaign", "age_bin", "eur_emp"]

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
imp = SimpleImputer(strategy="median")
cat_fill = {c: Xtr_f[c].mode(dropna=True)[0] for c in cat_cols}


def transform(X):
    X = add_features(X[feature_cols])
    cats = X[cat_cols].copy()
    for c in cat_cols:
        cats[c] = cats[c].fillna(cat_fill[c]).astype(str)
    C = enc.transform(cats)
    N = imp.transform(X[new_num])
    return np.hstack([N, C])


# fit preprocessing on train only
_cats = Xtr_f[cat_cols].copy()
for c in cat_cols:
    _cats[c] = _cats[c].fillna(cat_fill[c]).astype(str)
enc.fit(_cats)
imp.fit(Xtr_f[new_num])

Xtr = transform(train)
ytr = (train[target] == "yes").astype(int).values
Xva = transform(val)
yva = (val[target] == "yes").astype(int).values

model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    min_samples_leaf=20,
    random_state=RS,
)
model.fit(Xtr, ytr)


def predict(X):
    """X: pandas DataFrame of feature columns. Returns array of 'yes'/'no' labels."""
    p = model.predict(transform(X))
    return np.where(p == 1, "yes", "no")


pred = predict(val)
acc = accuracy_score(val[target].values, pred)
print("Validation accuracy:", acc)

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"prediction": pred}).to_csv("./working/submission.csv", index=False)
