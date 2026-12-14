import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)

TARGET = "defects"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

FEATURES = [c for c in train.columns if c != TARGET]


def _to_numeric(X):
    X = X.reindex(columns=FEATURES)
    return X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


y_train = train[TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).values
y_val = val[TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).values

# Preprocessing fitted on training data only
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(_to_numeric(train[FEATURES]))
X_val = imputer.transform(_to_numeric(val[FEATURES]))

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
    """Predict defect labels (bool array, 1-D) for a DataFrame of feature columns."""
    Xp = imputer.transform(_to_numeric(X))
    return model.predict(Xp).astype(bool)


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
