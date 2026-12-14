import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import os

os.makedirs("./working", exist_ok=True)

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

TARGET = "y"
cat_cols = [
    "contact",
    "day_of_week",
    "default",
    "education",
    "housing",
    "loan",
    "marital",
    "poutcome",
]
if "job" in train.columns:
    cat_cols.append("job")
num_cols = [
    "age",
    "campaign",
    "cons.conf.idx",
    "cons.price.idx",
    "emp.var.rate",
    "euribor3m",
    "nr.employed",
    "pdays",
    "previous",
    "not_contacted",
    "was_contacted",
    "euri_x_emp",
]


def add_features(df):
    df = df.copy()
    df["not_contacted"] = (df["pdays"] == 999).astype(int)
    df["was_contacted"] = (df["previous"] > 0).astype(int)
    df["euri_x_emp"] = df["euribor3m"] * df["nr.employed"]
    return df


X_train = add_features(train.drop(columns=[TARGET]))
y_train = (train[TARGET] == "yes").astype(int).values
X_val = add_features(val.drop(columns=[TARGET]))
y_val = (val[TARGET] == "yes").astype(int).values

pre = ColumnTransformer(
    [
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    (
                        "enc",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value", unknown_value=-1
                        ),
                    ),
                ]
            ),
            cat_cols,
        ),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ]
)

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=101
            ),
        ),
    ]
)
model.fit(X_train, y_train)

LABELS = np.array(["no", "yes"])


def predict(X):
    """Predict labels ('no'/'yes') for a DataFrame X of raw feature columns.

    X: pandas DataFrame with the same feature columns as train.csv (without y).
    Returns a 1-D numpy array of string labels.
    """
    Xf = add_features(X.drop(columns=[TARGET], errors="ignore"))
    return LABELS[model.predict(Xf)]


preds = predict(val.drop(columns=[TARGET]))
acc = accuracy_score(val[TARGET].values, preds)
pd.DataFrame({"pred": preds}).to_csv("./working/val_predictions.csv", index=False)
print(f"Validation accuracy: {acc:.5f}")
