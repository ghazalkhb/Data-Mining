import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "y"

feat_cols = [c for c in train.columns if c != TARGET]
cat_cols = [
    c
    for c in feat_cols
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
base_num = [c for c in feat_cols if c not in cat_cols]
extra_num = ["pdays_contacted", "prev_flag", "log_campaign"]
num_cols = base_num + [c for c in extra_num if c not in base_num]


def fe(X):
    """Feature engineering on a DataFrame of raw feature columns."""
    X = X.copy()
    for c in feat_cols:
        if c not in X.columns:
            X[c] = np.nan
    for c in base_num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    if "pdays" in X.columns:
        p = X["pdays"]
        X["pdays_contacted"] = (p < 999).astype(float)
        X["pdays"] = p.where(p < 999, np.nan)
    else:
        X["pdays_contacted"] = 0.0
    if "previous" in X.columns:
        X["prev_flag"] = (X["previous"] > 0).astype(float)
    else:
        X["prev_flag"] = 0.0
    if "campaign" in X.columns:
        X["log_campaign"] = np.log1p(X["campaign"])
    else:
        X["log_campaign"] = 0.0
    for c in cat_cols:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X[cat_cols + num_cols]


pre_rf = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ]
)
rf = Pipeline(
    [
        ("pre", pre_rf),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=-1,
                random_state=101,
            ),
        ),
    ]
)

pre_hgb = ColumnTransformer(
    [
        (
            "cat",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
            cat_cols,
        )
    ],
    remainder="passthrough",
)
n_cat = len(cat_cols)
hgb = Pipeline(
    [
        ("pre", pre_hgb),
        (
            "hgb",
            HistGradientBoostingClassifier(
                learning_rate=0.04,
                max_iter=600,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=30,
                categorical_features=list(range(n_cat)) if n_cat else None,
                random_state=101,
            ),
        ),
    ]
)

X_train = fe(train.drop(columns=[TARGET]))
y_train = train[TARGET]
y_val = val[TARGET]

rf.fit(X_train, y_train)
hgb.fit(X_train, y_train)
classes = rf.classes_


def predict(X):
    """Predict labels for a DataFrame X of raw feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array.
    Averages probabilities of a random forest and a gradient boosting model."""
    F = fe(X)
    proba = 0.5 * rf.predict_proba(F) + 0.5 * hgb.predict_proba(F)
    return classes[np.argmax(proba, axis=1)]


Xv = val.drop(columns=[TARGET])
print(f"RF alone: {accuracy_score(y_val, rf.predict(fe(Xv))):.4f}")
print(f"HGB alone: {accuracy_score(y_val, hgb.predict(fe(Xv))):.4f}")
preds = predict(Xv)
acc = accuracy_score(y_val, preds)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"y": preds}).to_csv("./working/submission.csv", index=False)
