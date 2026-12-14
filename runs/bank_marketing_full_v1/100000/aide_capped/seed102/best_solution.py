import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

TARGET = "y"
cat_cols = [
    "contact",
    "day_of_week",
    "default",
    "education",
    "housing",
    "loan",
    "marital",
    "poutcome",
]
base_num = [
    "age",
    "campaign",
    "cons.conf.idx",
    "cons.price.idx",
    "emp.var.rate",
    "euribor3m",
    "nr.employed",
    "pdays",
    "previous",
]
num_cols = base_num + ["pdays_contacted", "log_campaign"]


def add_features(X):
    """Add engineered features to a copy of the raw feature DataFrame."""
    X = X.copy()
    for c in cat_cols:
        if c not in X.columns:
            X[c] = np.nan
    for c in base_num:
        if c not in X.columns:
            X[c] = np.nan
    X["pdays_contacted"] = (pd.to_numeric(X["pdays"], errors="coerce") < 999).astype(
        int
    )
    X["log_campaign"] = np.log1p(
        pd.to_numeric(X["campaign"], errors="coerce").clip(lower=0)
    )
    X[cat_cols] = X[cat_cols].astype(object)
    return X[cat_cols + num_cols]


pre = ColumnTransformer(
    [
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    (
                        "ord",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=np.nan,
                            encoded_missing_value=np.nan,
                        ),
                    ),
                ]
            ),
            cat_cols,
        ),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ],
    sparse_threshold=0.0,
)

n_cat = len(cat_cols)
cat_mask = [True] * n_cat + [False] * len(num_cols)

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
                categorical_features=cat_mask,
                random_state=102,
            ),
        ),
    ]
)

X_train = add_features(train.drop(columns=[TARGET]))
y_train = train[TARGET]
X_val = add_features(val.drop(columns=[TARGET]))
y_val = val[TARGET]

model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame of raw feature columns.
    Returns a 1-D numpy array."""
    return model.predict(add_features(X))


val_pred = predict(val.drop(columns=[TARGET]))
print("Validation accuracy:", accuracy_score(y_val, val_pred))

if os.path.exists("./input/test.csv"):
    os.makedirs("./working", exist_ok=True)
    test = pd.read_csv("./input/test.csv")
    test_X = test.drop(columns=[TARGET], errors="ignore")
    pd.DataFrame({"y": predict(test_X)}).to_csv("./working/submission.csv", index=False)
