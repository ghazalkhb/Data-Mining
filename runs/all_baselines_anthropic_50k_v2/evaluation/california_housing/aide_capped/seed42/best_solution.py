import os
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error

os.makedirs("./working", exist_ok=True)
TARGET = "MedHouseVal"
BASE_COLS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

CITIES = {
    "la": (34.05, -118.25),
    "sf": (37.77, -122.42),
    "sd": (32.72, -117.16),
    "sj": (37.34, -121.89),
    "sac": (38.58, -121.49),
}


def make_features(X):
    X = X.copy()
    for c in BASE_COLS:
        if c not in X.columns:
            X[c] = np.nan
    df = X[BASE_COLS].astype(float).copy()
    df["bed_ratio"] = df["AveBedrms"] / df["AveRooms"]
    df["rooms_per_occ"] = df["AveRooms"] / df["AveOccup"]
    df["log_pop"] = np.log1p(df["Population"].clip(lower=0))
    df["log_occup"] = np.log1p(df["AveOccup"].clip(lower=0))
    dists = []
    for k, (la, lo) in CITIES.items():
        d = np.sqrt((df["Latitude"] - la) ** 2 + (df["Longitude"] - lo) ** 2)
        df["dist_" + k] = d
        dists.append(d)
    df["dist_min"] = np.min(np.vstack(dists), axis=0)
    df["rot1"] = df["Latitude"] + df["Longitude"]
    df["rot2"] = df["Latitude"] - df["Longitude"]
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

X_train = make_features(train.drop(columns=[TARGET]))
y_train = train[TARGET].values
X_val = make_features(val.drop(columns=[TARGET]))
y_val = val[TARGET].values

imputer = SimpleImputer(strategy="median")
Xtr = imputer.fit_transform(X_train)
Xva = imputer.transform(X_val)

model = GradientBoostingRegressor(
    loss="huber",
    n_estimators=600,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    min_samples_leaf=5,
    max_features=0.7,
    random_state=42,
)
model.fit(Xtr, y_train)

hgb = HistGradientBoostingRegressor(
    learning_rate=0.04,
    max_iter=800,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42,
)
hgb.fit(Xtr, y_train)

et = ExtraTreesRegressor(
    n_estimators=500,
    min_samples_leaf=2,
    max_features=0.7,
    n_jobs=-1,
    random_state=42,
)
et.fit(Xtr, y_train)

W_GBR, W_HGB, W_ET = 0.45, 0.35, 0.20

m1 = np.sqrt(mean_squared_error(y_val, model.predict(Xva)))
m2 = np.sqrt(mean_squared_error(y_val, hgb.predict(Xva)))
m3 = np.sqrt(mean_squared_error(y_val, et.predict(Xva)))
print(f"GBR RMSE: {m1:.5f}, HGB RMSE: {m2:.5f}, ET RMSE: {m3:.5f}")


def predict(X):
    """Predict MedHouseVal.
    X: pandas DataFrame with the feature columns (MedInc, HouseAge, AveRooms,
    AveBedrms, Population, AveOccup, Latitude, Longitude).
    Returns a 1-D numpy array of blended predictions
    (0.45 Huber GBR + 0.35 HGB + 0.20 ExtraTrees)."""
    F = make_features(X)
    A = imputer.transform(F)
    p = W_GBR * model.predict(A) + W_HGB * hgb.predict(A) + W_ET * et.predict(A)
    return np.asarray(p).ravel()


pred = predict(val.drop(columns=[TARGET]))
rmse = np.sqrt(mean_squared_error(y_val, pred))
print(f"Validation RMSE: {rmse:.5f}")

pd.DataFrame({"MedHouseVal": pred}).to_csv("./working/submission.csv", index=False)
