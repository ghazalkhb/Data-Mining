import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "class"

X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_val, y_val = val.drop(columns=[TARGET]), val[TARGET]


def add_features(df):
    df = df.copy()
    df["log_amount"] = np.log1p(df["credit_amount"])
    df["monthly_payment"] = df["credit_amount"] / df["duration"].replace(0, np.nan)
    df["amount_per_age"] = df["credit_amount"] / df["age"].replace(0, np.nan)
    df["payment_burden"] = df["monthly_payment"] * df["installment_commitment"]
    return df


X_train_f = add_features(X_train)
cat_cols = [
    c
    for c in X_train_f.columns
    if X_train_f[c].dtype == object
    or str(X_train_f[c].dtype) in ("str", "string", "category")
]
num_cols = [c for c in X_train_f.columns if c not in cat_cols]
cat_mask = [False] * len(num_cols) + [True] * len(cat_cols)


def build(max_iter):
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ord",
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
    return Pipeline(
        [
            ("feat", FunctionTransformer(add_features)),
            ("pre", pre),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=3,
                    max_iter=max_iter,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    categorical_features=cat_mask,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_it, best_score = None, -1
for it in [40, 60, 80, 100, 150, 200, 300]:
    s = cross_val_score(build(it), X_train, y_train, cv=skf, scoring="accuracy").mean()
    print(f"max_iter={it} CV acc={s:.4f}")
    if s > best_score:
        best_it, best_score = it, s
print("Chosen max_iter:", best_it)

model = build(best_it)
model.fit(X_train, y_train)


def predict(X):
    """Predict class labels ('good'/'bad') for a pandas DataFrame of feature columns."""
    X = X.drop(columns=[TARGET], errors="ignore")
    return np.asarray(model.predict(X))


preds = predict(X_val)
print("Validation accuracy:", accuracy_score(y_val, preds))
