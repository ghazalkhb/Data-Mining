import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "class"
X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]

num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]


def make_cat():
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def log_cols(X):
    X = np.array(X, dtype=float)
    return np.log1p(np.clip(X, 0, None))


# Pipeline for gradient boosting
prep_gb = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", make_cat(), cat_cols),
    ]
)
gb = Pipeline(
    [
        ("prep", prep_gb),
        (
            "clf",
            HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_iter=150,
                max_depth=3,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ]
)

# Pipeline for logistic regression
log_targets = [c for c in ["credit_amount"] if c in num_cols]
other_num = [c for c in num_cols if c not in log_targets]
prep_lr = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
            ),
            other_num,
        ),
        (
            "lognum",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("log", FunctionTransformer(log_cols)),
                    ("sc", StandardScaler()),
                ]
            ),
            log_targets,
        ),
        ("cat", make_cat(), cat_cols),
    ]
)
lr = Pipeline(
    [
        ("prep", prep_lr),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
    ]
)

model = VotingClassifier(
    estimators=[("gb", gb), ("lr", lr)], voting="soft", weights=[1, 1]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict class labels.

    X: pandas DataFrame with the feature columns (no 'class' column).
    Returns a 1-D numpy array of predicted labels.
    """
    X = X.drop(columns=[target], errors="ignore")
    X = X.reindex(columns=X_train.columns)
    return model.predict(X)


val_pred = predict(X_val)
acc = accuracy_score(y_val, val_pred)
print(f"Validation accuracy: {acc:.4f}")
