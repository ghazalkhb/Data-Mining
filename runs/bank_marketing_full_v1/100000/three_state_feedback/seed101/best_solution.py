import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

TARGET = "y"
cat_cols = [
    c
    for c in train.columns
    if (train[c].dtype == object or str(train[c].dtype).startswith("str"))
    and c != TARGET
]


def add_features(X):
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    X["pdays"] = X["pdays"].replace(999, np.nan)
    X["log_campaign"] = np.log1p(X["campaign"])
    X["rate_x_euribor"] = X["emp.var.rate"] * X["euribor3m"]
    X["prev_contacted"] = (X["previous"] > 0).astype(int)
    for c in cat_cols:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X


feature_cols = [c for c in train.columns if c != TARGET]
X_train = add_features(train[feature_cols])
y_train = (train[TARGET] == "yes").astype(int).values
X_val = add_features(val[feature_cols])
y_val = (val[TARGET] == "yes").astype(int).values

num_cols = [c for c in X_train.columns if c not in cat_cols]

rf_model = Pipeline(
    [
        (
            "pre",
            ColumnTransformer(
                [
                    ("num", SimpleImputer(strategy="median"), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ]
            ),
        ),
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

ordered_cols = num_cols + cat_cols
n_num = len(num_cols)
hgb_model = Pipeline(
    [
        (
            "pre",
            ColumnTransformer(
                [
                    ("num", "passthrough", num_cols),
                    (
                        "cat",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=np.nan,
                            encoded_missing_value=np.nan,
                        ),
                        cat_cols,
                    ),
                ]
            ),
        ),
        (
            "hgb",
            HistGradientBoostingClassifier(
                learning_rate=0.04,
                max_iter=400,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=30,
                categorical_features=list(range(n_num, n_num + len(cat_cols))),
                random_state=101,
            ),
        ),
    ]
)


def blend_proba(rf, hgb, X):
    return 0.5 * rf.predict_proba(X)[:, 1] + 0.5 * hgb.predict_proba(X)[:, 1]


# OOF blended probabilities (train only)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=101)
oof = np.zeros(len(X_train))
for tr_idx, va_idx in skf.split(X_train, y_train):
    rf = clone(rf_model).set_params(rf__n_estimators=250)
    hg = clone(hgb_model)
    Xa, Xb = X_train.iloc[tr_idx], X_train.iloc[va_idx]
    rf.fit(Xa, y_train[tr_idx])
    hg.fit(Xa, y_train[tr_idx])
    oof[va_idx] = blend_proba(rf, hg, Xb)

grid = np.arange(0.3, 0.65, 0.01)
accs = [accuracy_score(y_train, (oof >= t).astype(int)) for t in grid]
THRESHOLD = float(grid[int(np.argmax(accs))])
print(
    "Best OOF threshold:",
    THRESHOLD,
    "OOF acc:",
    max(accs),
    "OOF acc@0.5:",
    accuracy_score(y_train, (oof >= 0.5).astype(int)),
)

rf_model.fit(X_train, y_train)
hgb_model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X of raw feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    X = X.copy()
    if TARGET in X.columns:
        X = X.drop(columns=[TARGET])
    Xf = add_features(X[feature_cols])
    proba = blend_proba(rf_model, hgb_model, Xf)
    return np.where(proba >= THRESHOLD, "yes", "no")


val_pred = predict(val[feature_cols])
print("Validation accuracy:", accuracy_score(val[TARGET].values, val_pred))
