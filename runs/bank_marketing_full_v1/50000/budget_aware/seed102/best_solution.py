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
X_train = train.drop(columns=[target])
y_train = (train[target] == "yes").astype(int).values
X_val = val.drop(columns=[target])
y_val = (val[target] == "yes").astype(int).values


def add_features(X):
    X = X.copy()
    if "pdays" in X.columns:
        X["pdays_contacted"] = (X["pdays"] != 999).astype(int)
    return X


X_train_f = add_features(X_train)
cat_cols = [
    c
    for c in X_train_f.columns
    if X_train_f[c].dtype == object or str(X_train_f[c].dtype).startswith("str")
]
num_cols = [c for c in X_train_f.columns if c not in cat_cols]

pre = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    (
                        "ohe",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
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
                max_iter=300,
                max_leaf_nodes=15,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=102,
            ),
        ),
    ]
)

model.fit(X_train_f, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X of feature columns (no 'y')."""
    X = add_features(X.drop(columns=[target], errors="ignore"))
    X = X[X_train_f.columns]
    pred = model.predict(X)
    return np.where(pred == 1, "yes", "no")


val_pred = predict(X_val)
acc = accuracy_score(val[target].values, val_pred)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"y": val_pred}).to_csv("./working/val_predictions.csv", index=False)
