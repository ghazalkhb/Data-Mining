import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OrdinalEncoder,
    KBinsDiscretizer,
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer,
)
from sklearn.naive_bayes import CategoricalNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "class"
X_train = train.drop(columns=[target])
y_train = train[target]
X_val = val.drop(columns=[target])
y_val = val[target]

cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X_train.columns if c not in cat_cols]


# ---------- Model 1: CategoricalNB on binned/ordinal features ----------
class ShiftAndClip:
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float) + 1
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float) + 1
        X = np.clip(X, 0, self.max_ + 1)
        return X.astype(int)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


nb_pre = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "bin",
                        KBinsDiscretizer(
                            n_bins=5, encode="ordinal", strategy="quantile"
                        ),
                    ),
                ]
            ),
            num_cols,
        ),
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
nb_model = Pipeline(
    [
        ("pre", nb_pre),
        ("shift", ShiftAndClip()),
        ("nb", CategoricalNB(alpha=1.0, min_categories=8)),
    ]
)


# ---------- Model 2: Logistic regression with log transforms ----------
def log_amounts(df):
    df = df.copy()
    for c in ["credit_amount", "duration"]:
        if c in df.columns:
            df[c] = np.log1p(pd.to_numeric(df[c], errors="coerce").clip(lower=0))
    return df


lr_pre = ColumnTransformer(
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
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            cat_cols,
        ),
    ]
)
lr_model = Pipeline(
    [
        ("log", FunctionTransformer(log_amounts)),
        ("pre", lr_pre),
        ("lr", LogisticRegression(C=0.3, max_iter=2000, random_state=42)),
    ]
)


# ---------- Model 3: HistGradientBoosting ----------
gb_pre = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            cat_cols,
        ),
    ]
)
gb_model = Pipeline(
    [
        ("pre", gb_pre),
        (
            "gb",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=3,
                max_iter=150,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ]
)

models = [nb_model, lr_model, gb_model]
for m in models:
    m.fit(X_train, y_train)

classes = (
    models[0].classes_
    if hasattr(models[0], "classes_")
    else models[0].named_steps["nb"].classes_
)


def _proba(X):
    X = X[X_train.columns]
    return np.mean([m.predict_proba(X) for m in models], axis=0)


for name, m in zip(["NB", "LR", "HGB"], models):
    print(f"{name} validation accuracy: {accuracy_score(y_val, m.predict(X_val)):.4f}")

ens_pred = classes[np.argmax(_proba(X_val), axis=1)]
acc = accuracy_score(y_val, ens_pred)
print(f"Validation accuracy: {acc:.4f}")


def predict(X):
    """Predict class labels with a soft-voting ensemble (NB + LR + HGB).

    Parameters
    ----------
    X : pandas.DataFrame
        Feature columns (same as training, without 'class').
    Returns
    -------
    numpy.ndarray of shape (n_samples,) with original labels ('good'/'bad').
    """
    return classes[np.argmax(_proba(X), axis=1)]
