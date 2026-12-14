import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
target = "class"

X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]

num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]


def _log_amount(X):
    X = X.copy()
    X["credit_amount"] = np.log1p(X["credit_amount"].clip(lower=0))
    return X


num_pipe = Pipeline(
    [
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]
)
cat_pipe = Pipeline(
    [
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]
)
pre = ColumnTransformer(
    [
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ]
)

from sklearn.preprocessing import FunctionTransformer

model = Pipeline(
    [
        ("log", FunctionTransformer(_log_amount)),
        ("pre", pre),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
    ]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict class labels ('good'/'bad') for a pandas DataFrame X of feature
    columns (same columns as training, without 'class'). Returns a 1-D numpy array."""
    X = X.drop(columns=[target], errors="ignore")
    return np.asarray(model.predict(X))


preds = predict(X_val)
print("Validation accuracy:", accuracy_score(y_val, preds))
