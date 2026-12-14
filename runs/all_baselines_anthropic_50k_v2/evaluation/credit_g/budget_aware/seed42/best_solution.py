import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "class"
X_train = train.drop(columns=[target])
y_train = train[target]
X_val = val.drop(columns=[target])
y_val = val[target]

cat_cols = [
    c
    for c in X_train.columns
    if X_train[c].dtype == object
    or str(X_train[c].dtype) in ("str", "string", "category")
]
num_cols = [c for c in X_train.columns if c not in cat_cols]
log_cols = [c for c in ["credit_amount", "duration"] if c in num_cols]
plain_num = [c for c in num_cols if c not in log_cols]

log_pipe = Pipeline(
    [
        ("imp", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p)),
        ("sc", StandardScaler()),
    ]
)
num_pipe = Pipeline(
    [
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]
)
cat_pipe = Pipeline(
    [
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ]
)

pre = ColumnTransformer(
    [
        ("log", log_pipe, log_cols),
        ("num", num_pipe, plain_num),
        ("cat", cat_pipe, cat_cols),
    ]
)

model = Pipeline(
    [
        ("pre", pre),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
    ]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict class labels.

    X: pandas DataFrame with the feature columns (no 'class' column).
    Returns: 1-D numpy array of predicted labels ('good'/'bad').
    """
    X = X.drop(columns=[target], errors="ignore")
    return np.asarray(model.predict(X)).ravel()


preds = predict(X_val)
acc = accuracy_score(y_val, preds)
print(f"Validation accuracy: {acc:.4f}")
