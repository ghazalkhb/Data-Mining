import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

TARGET = "y"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")


def add_features(df):
    df = df.copy()
    if "pdays" in df.columns:
        df["pdays_999"] = (df["pdays"] == 999).astype(int)
        df["pdays_clean"] = df["pdays"].where(df["pdays"] != 999, np.nan)
    if "campaign" in df.columns:
        df["log_campaign"] = np.log1p(df["campaign"].clip(lower=0))
    if "previous" in df.columns:
        df["was_contacted"] = (df["previous"] > 0).astype(int)
    return df


X_train_raw = train.drop(columns=[TARGET])
y_train = (train[TARGET] == "yes").astype(int).values
X_val_raw = val.drop(columns=[TARGET])
y_val = (val[TARGET] == "yes").astype(int).values

X_train_fe = add_features(X_train_raw)
cat_cols = [
    c
    for c in X_train_fe.columns
    if X_train_fe[c].dtype == object or str(X_train_fe[c].dtype) in ("str", "category")
]
num_cols = [c for c in X_train_fe.columns if c not in cat_cols]

cat_imputer = SimpleImputer(strategy="most_frequent")
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
num_imputer = SimpleImputer(strategy="median")

# fit preprocessing on train only
cat_tr = encoder.fit_transform(
    cat_imputer.fit_transform(X_train_fe[cat_cols].astype(object))
)
num_tr = num_imputer.fit_transform(X_train_fe[num_cols])
Xtr = np.hstack([num_tr, cat_tr])


def preprocess(X):
    Xf = add_features(X)
    for c in num_cols + cat_cols:
        if c not in Xf.columns:
            Xf[c] = np.nan
    cat = encoder.transform(cat_imputer.transform(Xf[cat_cols].astype(object)))
    num = num_imputer.transform(Xf[num_cols])
    return np.hstack([num, cat])


model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    min_samples_leaf=20,
    random_state=101,
)
model.fit(Xtr, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    if TARGET in X.columns:
        X = X.drop(columns=[TARGET])
    p = model.predict(preprocess(X))
    return np.where(p == 1, "yes", "no")


val_pred = predict(X_val_raw)
acc = accuracy_score(y_val, (val_pred == "yes").astype(int))
print("Validation accuracy:", acc)

for path in ["./input/test.csv"]:
    if os.path.exists(path):
        test = pd.read_csv(path)
        os.makedirs("./working", exist_ok=True)
        preds = predict(test)
        out = pd.DataFrame({"prediction": preds})
        if "id" in test.columns:
            out.insert(0, "id", test["id"].values)
        out.to_csv("./working/submission.csv", index=False)
