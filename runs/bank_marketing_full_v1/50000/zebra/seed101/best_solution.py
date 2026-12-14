import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "y"


def add_features(X):
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != 999, np.nan)
    X["rate_diff"] = X["euribor3m"] - X["emp.var.rate"]
    X["age_bucket"] = pd.cut(
        X["age"], [0, 25, 35, 45, 55, 65, 120], labels=False
    ).astype(float)
    return X


X_train = add_features(train.drop(columns=[TARGET]))
y_train = (train[TARGET] == "yes").astype(int).values
X_val = add_features(val.drop(columns=[TARGET]))
y_val = (val[TARGET] == "yes").astype(int).values

cat_cols = [
    c
    for c in X_train.columns
    if X_train[c].dtype == object or str(X_train[c].dtype).startswith("str")
]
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

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=500,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=30,
                random_state=101,
            ),
        ),
    ]
)

# Out-of-fold probabilities on train only to choose the decision threshold
oof = np.zeros(len(X_train))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=101)
for tr_idx, te_idx in skf.split(X_train, y_train):
    m = clone(model)
    m.fit(X_train.iloc[tr_idx], y_train[tr_idx])
    oof[te_idx] = m.predict_proba(X_train.iloc[te_idx])[:, 1]

thresholds = np.arange(0.25, 0.70, 0.01)
accs = [accuracy_score(y_train, (oof >= t).astype(int)) for t in thresholds]
# smooth accuracy curve to avoid picking a noisy spike
smooth = np.convolve(accs, np.ones(5) / 5, mode="same")
smooth[:2] = -1
smooth[-2:] = -1
THRESH = float(thresholds[int(np.argmax(smooth))])
print(f"OOF acc at 0.5: {accuracy_score(y_train, (oof >= 0.5).astype(int)):.4f}")
print(f"Chosen threshold: {THRESH:.2f}, OOF acc: {max(accs):.4f}")

model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of raw feature columns
    (same columns as train.csv without 'y'). Uses a threshold tuned via OOF
    predictions on training data. Returns a 1-D numpy array of strings."""
    X = add_features(X.drop(columns=[TARGET], errors="ignore"))
    X = X[X_train.columns]
    p = model.predict_proba(X)[:, 1]
    return np.where(p >= THRESH, "yes", "no")


pred = predict(val)
acc = accuracy_score(val[TARGET].values, pred)
print(f"Validation accuracy: {acc:.4f}")

os.makedirs("./working", exist_ok=True)
test_path = "./input/test.csv"
if os.path.exists(test_path):
    test = pd.read_csv(test_path)
    pd.DataFrame({"y": predict(test)}).to_csv("./working/submission.csv", index=False)
