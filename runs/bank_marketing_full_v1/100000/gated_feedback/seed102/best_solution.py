import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
feature_cols = [c for c in train.columns if c != target]


def add_features(X):
    X = X.copy()
    X["pdays_contacted"] = (X["pdays"] != 999).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != 999, -1)
    return X


X_train = add_features(train[feature_cols])
y_train = (train[target] == "yes").astype(int)
X_val = add_features(val[feature_cols])
y_val = (val[target] == "yes").astype(int)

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
                    ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    (
                        "ord",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=np.nan,
                            encoded_missing_value=np.nan,
                        ),
                    ),
                ]
            ),
            cat_cols,
        ),
    ]
)

n_num = len(num_cols)
cat_mask = [False] * n_num + [True] * len(cat_cols)

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=1.0,
                categorical_features=cat_mask,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=102,
            ),
        ),
    ]
)

model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X of feature columns."""
    X = add_features(X[feature_cols])
    pred = model.predict(X)
    return np.where(pred == 1, "yes", "no")


val_pred = predict(val[feature_cols])
acc = accuracy_score(val[target], val_pred)
print(f"Validation accuracy: {acc:.4f}")

if os.path.exists("./input/test.csv"):
    test = pd.read_csv("./input/test.csv")
    os.makedirs("./working", exist_ok=True)
    pd.DataFrame({"y": predict(test[feature_cols])}).to_csv(
        "./working/submission.csv", index=False
    )
