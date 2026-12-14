import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

SEED = 101
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
X_train, y_train = train.drop(columns=[target]), train[target]
X_val, y_val = val.drop(columns=[target]), val[target]

cat_cols = [
    c
    for c in X_train.columns
    if X_train[c].dtype == object or str(X_train[c].dtype) in ("str", "category")
]
num_cols = [c for c in X_train.columns if c not in cat_cols]


def add_features(df):
    df = df.copy()
    df["pdays_contacted"] = (df["pdays"] != 999).astype(int)
    df["prev_flag"] = (df["previous"] > 0).astype(int)
    df["euribor_x_nr"] = df["euribor3m"] * df["nr.employed"] / 1000.0
    df["pdays"] = df["pdays"].where(df["pdays"] != 999, np.nan)
    return df


extra_num = ["pdays_contacted", "prev_flag", "euribor_x_nr"]
all_num = num_cols + extra_num

pre = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), all_num),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("oh", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat_cols,
        ),
    ]
)

model = Pipeline(
    [
        ("fe", FunctionTransformer(add_features)),
        ("pre", pre),
        (
            "clf",
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=SEED,
            ),
        ),
    ]
)

model.fit(X_train, y_train)


def predict(X):
    """Predict labels ('no'/'yes') for a pandas DataFrame X containing the feature columns
    (without 'y'). Returns a 1-D numpy array of predicted labels."""
    X = X.drop(columns=[target], errors="ignore")
    return model.predict(X)


pred = predict(X_val)
acc = accuracy_score(y_val, pred)
print(f"Validation accuracy: {acc:.4f}")

test_path = "./input/test.csv"
if os.path.exists(test_path):
    test = pd.read_csv(test_path)
    os.makedirs("./working", exist_ok=True)
    out = pd.DataFrame({"prediction": predict(test)})
    if "id" in test.columns:
        out.insert(0, "id", test["id"])
    out.to_csv("./working/submission.csv", index=False)
