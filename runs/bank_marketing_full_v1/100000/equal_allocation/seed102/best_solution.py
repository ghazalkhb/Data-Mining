import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]


def add_features(X):
    """Add engineered features to a copy of the feature DataFrame."""
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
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

base = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                early_stopping=False,
                random_state=102,
            ),
        ),
    ]
)

param_dist = {
    "clf__learning_rate": [0.02, 0.03, 0.05, 0.08],
    "clf__max_iter": [100, 150, 200, 300, 400],
    "clf__max_leaf_nodes": [7, 10, 15, 25, 31],
    "clf__min_samples_leaf": [20, 40, 60, 100],
    "clf__l2_regularization": [0.0, 1.0, 5.0, 10.0],
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=102)
search = RandomizedSearchCV(
    base,
    param_dist,
    n_iter=15,
    scoring="accuracy",
    cv=cv,
    random_state=102,
    n_jobs=-1,
    refit=True,
)
search.fit(X_train_f, y_train)
print("Best params:", search.best_params_)
print("CV accuracy:", search.best_score_)
model = search.best_estimator_


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    return model.predict(add_features(X))


preds = predict(X_val)
print("Validation accuracy:", accuracy_score(y_val, preds))

if os.path.exists("./input/test.csv"):
    os.makedirs("./working", exist_ok=True)
    test = pd.read_csv("./input/test.csv")
    test_X = test.drop(columns=[target], errors="ignore")
    pd.DataFrame({"y": predict(test_X)}).to_csv("./working/submission.csv", index=False)
