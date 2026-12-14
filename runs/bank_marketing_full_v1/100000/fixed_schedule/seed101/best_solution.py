import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

TARGET = "y"


def add_features(X):
    """Idempotent feature engineering (does not modify original columns)."""
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    X["log_campaign"] = np.log1p(X["campaign"].clip(lower=0))
    X["prev_flag"] = (X["previous"] > 0).astype(int)
    return X


y_train = (train[TARGET] == "yes").astype(int).values
y_val = (val[TARGET] == "yes").astype(int).values
X_train_raw = train.drop(columns=[TARGET])
X_val_raw = val.drop(columns=[TARGET])
X_train = add_features(X_train_raw)

cat_cols = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
num_cols = [c for c in X_train.columns if c not in cat_cols]

pre = ColumnTransformer(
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
Xt_train = pre.fit_transform(X_train)

N_MODELS = 5
models = []
for i in range(N_MODELS):
    m = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=101 + i,
    )
    m.fit(Xt_train, y_train)
    models.append(m)


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X of raw feature columns.
    Averages probabilities of the seed ensemble and thresholds at 0.5."""
    X = X.drop(columns=[TARGET], errors="ignore")
    X = add_features(X)
    Xt = pre.transform(X)
    p = np.mean([m.predict_proba(Xt)[:, 1] for m in models], axis=0)
    return np.where(p >= 0.5, "yes", "no")


preds = predict(X_val_raw)
acc = accuracy_score(val[TARGET].values, preds)
print("Majority baseline:", max(y_val.mean(), 1 - y_val.mean()))
print("Validation accuracy:", acc)
