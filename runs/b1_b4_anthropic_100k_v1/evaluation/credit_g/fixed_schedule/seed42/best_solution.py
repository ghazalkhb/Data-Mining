import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
    AdaBoostClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "class"
X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]

cat_cols = [
    c
    for c in X_train.columns
    if X_train[c].dtype == object or str(X_train[c].dtype).startswith("str")
]
num_cols = [c for c in X_train.columns if c not in cat_cols]


def ohe():
    return OneHotEncoder(handle_unknown="ignore")


# HGB pipeline (ordinal categorical)
pre_hgb = ColumnTransformer(
    [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    (
                        "enc",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value", unknown_value=-1
                        ),
                    ),
                ]
            ),
            cat_cols,
        ),
    ]
)
cat_mask = [False] * len(num_cols) + [True] * len(cat_cols)
hgb = Pipeline(
    [
        ("pre", pre_hgb),
        (
            "clf",
            HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_iter=200,
                max_depth=3,
                min_samples_leaf=20,
                l2_regularization=1.0,
                categorical_features=cat_mask,
                random_state=42,
            ),
        ),
    ]
)

# RF pipeline (one-hot)
pre_rf = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", ohe())]),
            cat_cols,
        ),
    ]
)
rf = Pipeline(
    [
        ("pre", pre_rf),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
        ),
    ]
)

# LR pipeline (scaled + one-hot)
pre_lr = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
            ),
            num_cols,
        ),
        (
            "cat",
            Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", ohe())]),
            cat_cols,
        ),
    ]
)
lr = Pipeline(
    [
        ("pre", pre_lr),
        ("clf", LogisticRegression(C=0.3, max_iter=2000, random_state=42)),
    ]
)

# AdaBoost pipeline (one-hot)
pre_ada = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", ohe())]),
            cat_cols,
        ),
    ]
)
ada = Pipeline(
    [
        ("pre", pre_ada),
        (
            "clf",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
                n_estimators=200,
                learning_rate=0.5,
                random_state=42,
            ),
        ),
    ]
)

model = VotingClassifier(
    estimators=[("hgb", hgb), ("rf", rf), ("lr", lr), ("ada", ada)],
    voting="soft",
)
model.fit(X_train, y_train)


def predict(X):
    """Predict class labels.

    X: pandas DataFrame containing the feature columns (without 'class').
    Returns: 1-D numpy array of predicted labels ('good'/'bad').
    """
    return model.predict(X)


preds = predict(X_val)
acc = accuracy_score(y_val, preds)
print(f"Validation accuracy: {acc:.4f}")
