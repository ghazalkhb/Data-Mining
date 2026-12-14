import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

TARGET = "defects"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

FEATURES = [c for c in train.columns if c != TARGET]


def to_label(s):
    if s.dtype == bool:
        return s.astype(int)
    return s.map(
        lambda v: 1 if str(v).strip().lower() in ("true", "1", "yes") else 0
    ).astype(int)


def prep(X):
    """Coerce to numeric, align to training feature columns, replace inf."""
    X = X.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)


y_train = to_label(train[TARGET]).values
y_val = to_label(val[TARGET]).values

Xtr = prep(train[FEATURES])
imp_cv = None

MAX_IT = 400
LR = 0.03


def make(max_iter):
    return HistGradientBoostingClassifier(
        learning_rate=LR,
        max_iter=max_iter,
        max_depth=4,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )


# choose number of iterations by OOF accuracy on train only
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
checkpoints = list(range(25, MAX_IT + 1, 25))
accs = np.zeros(len(checkpoints))
for tr_idx, va_idx in skf.split(Xtr, y_train):
    imp = SimpleImputer(strategy="median")
    A = imp.fit_transform(Xtr.iloc[tr_idx])
    B = imp.transform(Xtr.iloc[va_idx])
    m = make(MAX_IT).fit(A, y_train[tr_idx])
    for i, pred in enumerate(m.staged_predict(B), start=1):
        if i in checkpoints:
            accs[checkpoints.index(i)] += (pred == y_train[va_idx]).sum()
accs /= len(y_train)
best_it = checkpoints[int(np.argmax(accs))]
print(f"OOF accuracy by iterations: {dict(zip(checkpoints, np.round(accs, 4)))}")
print(f"Chosen max_iter: {best_it}")

model = Pipeline(
    [("imputer", SimpleImputer(strategy="median")), ("clf", make(best_it))]
)
model.fit(Xtr, y_train)


def predict(X: pd.DataFrame) -> np.ndarray:
    """Predict defect labels (bool) for a DataFrame containing the feature columns.

    X: pandas DataFrame with the same feature columns as train.csv
       (the target column is ignored if present).
    Returns a 1-D numpy array of booleans (True = defect).
    """
    return model.predict(prep(X)).astype(bool)


val_pred = predict(val[FEATURES])
acc = accuracy_score(y_val.astype(bool), val_pred)
print(f"Validation accuracy: {acc:.4f}")

test_path = "./input/test.csv"
if os.path.exists(test_path):
    test = pd.read_csv(test_path)
    os.makedirs("./working", exist_ok=True)
    pd.DataFrame({TARGET: predict(test)}).to_csv(
        "./working/submission.csv", index=False
    )
