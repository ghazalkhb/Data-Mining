import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

TARGET = "y"
train = pd.read_csv("./input/train.csv")
valid = pd.read_csv("./input/validation.csv")

CAT_COLS = [
    c
    for c in train.columns
    if c != TARGET
    and train[c].dtype == object
    or (c != TARGET and str(train[c].dtype).startswith("str"))
]
NUM_COLS = [c for c in train.columns if c != TARGET and c not in CAT_COLS]
NUM_FEATS = NUM_COLS + ["pdays_never", "log_campaign"]


def add_features(X):
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    X["pdays"] = X["pdays"].replace(999, -1)
    X["log_campaign"] = np.log1p(X["campaign"].clip(lower=0))
    return X[CAT_COLS + NUM_FEATS]


pre = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), NUM_FEATS),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            CAT_COLS,
        ),
    ]
)

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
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

X_train = add_features(train.drop(columns=[TARGET]))
y_train = train[TARGET]
model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame of raw feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    return model.predict(add_features(X))


X_val = valid.drop(columns=[TARGET])
preds = predict(X_val)
acc = accuracy_score(valid[TARGET], preds)
print(f"Validation accuracy: {acc:.4f}")
