import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
target = "defects"
features = [c for c in train.columns if c != target]


def prep(X):
    """Coerce to numeric, align columns to training features, log1p-transform nonnegative values."""
    X = X.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    return np.log1p(X.clip(lower=0))


y_train = train[target].astype(int)
y_val = val[target].astype(int)

model = Pipeline(
    [
        ("imp", SimpleImputer(strategy="median")),
        (
            "et",
            ExtraTreesClassifier(
                n_estimators=400,
                min_samples_leaf=5,
                max_features=0.5,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
model.fit(prep(train[features]), y_train)


def predict(X):
    """X: pandas DataFrame of feature columns. Returns 1-D numpy array of bool labels (defects)."""
    return model.predict(prep(X)).astype(bool)


preds = predict(val[features])
print("Validation accuracy:", accuracy_score(y_val.astype(bool), preds))
