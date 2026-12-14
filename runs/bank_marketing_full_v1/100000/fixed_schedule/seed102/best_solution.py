import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score

SEED = 102
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

target = "y"
feature_cols = [c for c in train.columns if c != target]
cat_cols = [
    c
    for c in feature_cols
    if train[c].dtype == object or str(train[c].dtype).startswith("str")
]
num_cols = [c for c in feature_cols if c not in cat_cols]

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=np.nan,
    encoded_missing_value=np.nan,
)
encoder.fit(train[cat_cols])


def preprocess(X):
    """Convert raw feature DataFrame to model-ready numpy array."""
    X = X.copy()
    num = X[num_cols].apply(pd.to_numeric, errors="coerce").copy()
    if "pdays" in num:
        num["pdays_never"] = (num["pdays"] == 999).astype(float)
    else:
        num["pdays_never"] = 0.0
    extra = pd.DataFrame(index=num.index)
    if "poutcome" in X.columns:
        extra["pout_success"] = (X["poutcome"] == "success").astype(float)
    else:
        extra["pout_success"] = 0.0
    if "euribor3m" in num and "nr.employed" in num:
        extra["eur_per_emp"] = num["euribor3m"] / num["nr.employed"]
    else:
        extra["eur_per_emp"] = np.nan
    if "emp.var.rate" in num and "cons.conf.idx" in num:
        extra["evr_minus_cci"] = num["emp.var.rate"] - num["cons.conf.idx"]
    else:
        extra["evr_minus_cci"] = np.nan
    if "age" in num and "campaign" in num:
        extra["age_x_camp"] = num["age"] * num["campaign"]
    else:
        extra["age_x_camp"] = np.nan
    cats = encoder.transform(X[cat_cols].astype(object))
    return np.hstack([num.values.astype(float), extra.values.astype(float), cats])


Xtr = preprocess(train[feature_cols])
ytr = (train[target] == "yes").astype(int).values
Xva = preprocess(val[feature_cols])
yva = (val[target] == "yes").astype(int).values

n_nonCat = len(num_cols) + 1 + 4
cat_mask = np.array([False] * n_nonCat + [True] * len(cat_cols))

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=300,
    max_leaf_nodes=15,
    min_samples_leaf=40,
    l2_regularization=1.0,
    categorical_features=cat_mask,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=SEED,
)
model.fit(Xtr, ytr)


def predict(X: pd.DataFrame):
    """Predict labels ('no'/'yes') for a DataFrame of feature columns."""
    p = model.predict(preprocess(X[feature_cols]))
    return np.where(p == 1, "yes", "no")


pred = predict(val[feature_cols])
print("Validation accuracy:", accuracy_score(val[target].values, pred))
