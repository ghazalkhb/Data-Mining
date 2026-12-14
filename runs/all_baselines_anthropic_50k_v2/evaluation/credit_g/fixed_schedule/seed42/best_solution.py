import os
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

preprocessor = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                ]
            ),
            num_cols,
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
        ("prep", preprocessor),
        ("clf", LogisticRegression(C=0.3, max_iter=2000, random_state=42)),
    ]
)
model.fit(X_train, y_train)


def predict(X: pd.DataFrame) -> np.ndarray:
    """Predict class labels for a DataFrame of feature columns (without 'class').
    Returns a 1-D numpy array of labels ('good'/'bad')."""
    X = X.drop(columns=[target], errors="ignore")
    X = X.reindex(columns=X_train.columns)
    return model.predict(X)


val_pred = predict(X_val)
print("Validation accuracy:", accuracy_score(y_val, val_pred))

test_path = "./input/test.csv"
if os.path.exists(test_path):
    os.makedirs("./working", exist_ok=True)
    test = pd.read_csv(test_path)
    pd.DataFrame({"class": predict(test)}).to_csv(
        "./working/submission.csv", index=False
    )
