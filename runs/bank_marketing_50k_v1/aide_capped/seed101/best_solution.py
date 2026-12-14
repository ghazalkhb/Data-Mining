import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
feature_cols = [c for c in train.columns if c != target]


def add_features(X):
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    X["pdays"] = X["pdays"].replace(999, np.nan)
    return X


X_train = add_features(train[feature_cols])
y_train = (train[target] == "yes").astype(int).values
X_val = add_features(val[feature_cols])
y_val = (val[target] == "yes").astype(int).values

cat_cols = [
    c
    for c in X_train.columns
    if X_train[c].dtype == object or str(X_train[c].dtype).startswith("str")
]
num_cols = [c for c in X_train.columns if c not in cat_cols]

pre = ColumnTransformer(
    [
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            cat_cols,
        ),
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols),
    ]
)
# pdays NaN is meaningful; keep via pdays_never flag (median imputation is fine for trees)

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=101,
            ),
        ),
    ]
)
model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of feature columns
    (same columns as train.csv without 'y'). Returns a 1-D numpy array."""
    X = add_features(X[feature_cols])
    pred = model.predict(X)
    return np.where(pred == 1, "yes", "no")


val_pred = predict(val[feature_cols])
acc = accuracy_score(val[target].values, val_pred)
print(f"Validation accuracy: {acc:.4f}")
