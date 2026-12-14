import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

SEED = 102

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
X_train = train.drop(columns=[target])
y_train = train[target]
X_val = val.drop(columns=[target])
y_val = val[target]


def add_features(X):
    """Add light engineered features; returns a new DataFrame."""
    X = X.copy()
    X["pdays_contacted"] = (X["pdays"] != 999).astype(int)
    return X


X_train_f = add_features(X_train)
X_val_f = add_features(X_val)

cat_cols = [
    c
    for c in X_train_f.columns
    if X_train_f[c].dtype == object
    or str(X_train_f[c].dtype) in ("str", "string", "category")
]
num_cols = [c for c in X_train_f.columns if c not in cat_cols]

preprocessor = ColumnTransformer(
    [
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat_cols,
        ),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ]
)

model = Pipeline(
    [
        ("prep", preprocessor),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=5,
                max_features="sqrt",
                criterion="entropy",
                n_jobs=-1,
                random_state=SEED,
            ),
        ),
    ]
)

model.fit(X_train_f, y_train)


def predict(X):
    """Predict labels ('yes'/'no') for a pandas DataFrame of raw feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    return np.asarray(model.predict(add_features(X)))


val_pred = predict(X_val)
acc = accuracy_score(y_val, val_pred)
print(f"Validation accuracy: {acc:.4f}")
