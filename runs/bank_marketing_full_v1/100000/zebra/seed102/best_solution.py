import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]

cat_cols = X_train.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()
num_cols = [c for c in X_train.columns if c not in cat_cols]


def add_features(X):
    """Add engineered features (pdays 'never contacted' flag)."""
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    return X


X_train_f = add_features(X_train)
num_cols_f = num_cols + ["pdays_never"]

pre = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols_f),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            cat_cols,
        ),
    ]
)

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=102,
            ),
        ),
    ]
)
model.fit(X_train_f, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    X = X.drop(columns=[target], errors="ignore")
    return model.predict(add_features(X))


val_pred = predict(X_val)
print("Validation accuracy:", accuracy_score(y_val, val_pred))
