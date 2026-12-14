import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

TARGET = "y"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")


def add_features(X):
    X = X.copy()
    X["pdays_contacted"] = (X["pdays"] != 999).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != 999, -1)
    return X


X_train = add_features(train.drop(columns=[TARGET]))
y_train = (train[TARGET] == "yes").astype(int).values
X_val = add_features(val.drop(columns=[TARGET]))
y_val = (val[TARGET] == "yes").astype(int).values

cat_cols = [
    c
    for c in X_train.columns
    if X_train[c].dtype == object or str(X_train[c].dtype).startswith("str")
]
num_cols = [c for c in X_train.columns if c not in cat_cols]

pre = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore")),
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
            ExtraTreesClassifier(
                n_estimators=500,
                min_samples_leaf=10,
                max_features=0.3,
                criterion="entropy",
                n_jobs=-1,
                random_state=101,
            ),
        ),
    ]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X of raw feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    X = add_features(X.drop(columns=[TARGET], errors="ignore"))
    X = X[X_train.columns]
    p = model.predict(X)
    return np.where(p == 1, "yes", "no")


pred = predict(val.drop(columns=[TARGET]))
acc = accuracy_score(val[TARGET].values, pred)
print("Validation accuracy:", acc)
