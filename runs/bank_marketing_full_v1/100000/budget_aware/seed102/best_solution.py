import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

RS = 102
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")


def add_features(X):
    X = X.copy()
    X["pdays_999"] = (X["pdays"] == 999).astype(int)
    X["prev_contacted"] = (X["previous"] > 0).astype(int)
    X["eur_x_emp"] = X["euribor3m"] * X["emp.var.rate"]
    return X


y_train = train["y"].values
y_val = val["y"].values
X_train = add_features(train.drop(columns=["y"]))
X_val = add_features(val.drop(columns=["y"]))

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
            GradientBoostingClassifier(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.7,
                min_samples_leaf=30,
                max_features=0.5,
                random_state=RS,
            ),
        ),
    ]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X of raw feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    X = add_features(X.drop(columns=["y"], errors="ignore"))
    X = X[X_train.columns]
    return np.asarray(model.predict(X))


preds = predict(val.drop(columns=["y"]))
acc = accuracy_score(y_val, preds)
print("Validation accuracy:", acc)
