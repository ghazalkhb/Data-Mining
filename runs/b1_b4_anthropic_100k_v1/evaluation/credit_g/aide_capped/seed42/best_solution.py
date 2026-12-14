import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "class"
X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]

num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]
log_cols = [c for c in num_cols if c in ("credit_amount", "duration")]
plain_num = [c for c in num_cols if c not in log_cols]


def safe_log1p(x):
    return np.log1p(np.clip(x, 0, None))


pre = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
            ),
            plain_num,
        ),
        (
            "lognum",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("log", FunctionTransformer(safe_log1p)),
                    ("sc", StandardScaler()),
                ]
            ),
            log_cols,
        ),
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
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
    ]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict class labels ('good'/'bad') for a pandas DataFrame of feature columns.

    X: pd.DataFrame with the same feature columns as training (without 'class').
    Returns: 1-D numpy array of predicted labels.
    """
    X = X.reindex(columns=X_train.columns)
    return model.predict(X)


preds = predict(X_val)
acc = accuracy_score(y_val, preds)
print(f"Validation accuracy: {acc:.4f}")

test_path = "./input/test.csv"
if os.path.exists(test_path):
    test = pd.read_csv(test_path)
    Xt = test.drop(columns=[target], errors="ignore")
    os.makedirs("./working", exist_ok=True)
    pd.DataFrame({"class": predict(Xt)}).to_csv("./working/submission.csv", index=False)
