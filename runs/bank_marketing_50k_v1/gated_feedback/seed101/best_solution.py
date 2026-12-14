import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

SEED = 101
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
cat_cols = [
    c
    for c in train.columns
    if c != target and train[c].dtype == object or str(train[c].dtype).startswith("str")
]
cat_cols = [c for c in cat_cols if c != target]
num_cols_base = [c for c in train.columns if c != target and c not in cat_cols]
extra = ["pdays_never", "log_campaign", "prev_pos", "euri_x_nr"]
num_cols = num_cols_base + extra


def add_features(X):
    X = X.copy()
    X["pdays_never"] = (X["pdays"] == 999).astype(int)
    X["log_campaign"] = np.log1p(X["campaign"].astype(float).clip(lower=0))
    X["prev_pos"] = (X["previous"] > 0).astype(int)
    X["euri_x_nr"] = X["euribor3m"] * X["nr.employed"] / 1000.0
    return X


pre = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
            ),
            num_cols,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore")),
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
            GradientBoostingClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                min_samples_leaf=20,
                random_state=SEED,
            ),
        ),
    ]
)

X_train = add_features(train.drop(columns=[target]))
y_train = train[target]
model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('yes'/'no') for a pandas DataFrame of raw feature columns."""
    X = add_features(pd.DataFrame(X))
    return model.predict(X)


preds = predict(val.drop(columns=[target]))
acc = accuracy_score(val[target], preds)
print("Validation accuracy:", acc)
