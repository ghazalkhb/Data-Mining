import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

TARGET = "defects"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

FEATURES = [c for c in train.columns if c != TARGET]


def to_numeric(X):
    """Align columns to training features and coerce to numeric (inf -> NaN)."""
    X = X.reindex(columns=FEATURES)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)


y_train = train[TARGET].astype(int).values
y_val = val[TARGET].astype(int).values

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(to_numeric(train[FEATURES]))
X_val = imputer.transform(to_numeric(val[FEATURES]))

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    max_depth=4,
    min_samples_leaf=20,
    l2_regularization=1.0,
    random_state=42,
)
model.fit(X_train, y_train)


def predict(X: pd.DataFrame) -> np.ndarray:
    """Predict defect labels (bool) for a DataFrame of feature columns.

    Missing columns/values and unseen values are handled via column alignment
    and the training-fitted median imputer.
    """
    Xp = imputer.transform(to_numeric(X))
    return model.predict(Xp).astype(bool)


val_pred = predict(val[FEATURES])
acc = accuracy_score(y_val.astype(bool), val_pred)
print(f"Validation accuracy: {acc:.4f}")

# Optional test predictions if a test file exists
for name in ["test.csv"]:
    p = os.path.join("./input", name)
    if os.path.exists(p):
        test = pd.read_csv(p)
        os.makedirs("./working", exist_ok=True)
        pd.DataFrame({TARGET: predict(test)}).to_csv(
            "./working/submission.csv", index=False
        )
