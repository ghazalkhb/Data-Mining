import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

RS = 42
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "MedHouseVal"
FEATS = [c for c in train.columns if c != TARGET]

CITIES = {
    "la": (34.05, -118.25),
    "sf": (37.77, -122.42),
    "sd": (32.72, -117.16),
    "sj": (37.34, -121.89),
    "sac": (38.58, -121.49),
}
KS = [10, 50]
lat_med = train["Latitude"].median()
lon_med = train["Longitude"].median()


def coords(X):
    return np.column_stack(
        [
            X["Latitude"].fillna(lat_med).values,
            X["Longitude"].fillna(lon_med).values,
        ]
    )


def make_features(X):
    X = X[FEATS].copy()
    out = X.copy()
    for n, (la, lo) in CITIES.items():
        out["d_" + n] = np.sqrt((X["Latitude"] - la) ** 2 + (X["Longitude"] - lo) ** 2)
    out["d_min"] = out[["d_" + n for n in CITIES]].min(axis=1)
    out["rot1"] = X["Latitude"] * 0.866 + X["Longitude"] * 0.5
    out["rot2"] = X["Longitude"] * 0.866 - X["Latitude"] * 0.5
    out["bed_ratio"] = X["AveBedrms"] / X["AveRooms"].replace(0, np.nan)
    out["log_pop"] = np.log1p(X["Population"])
    out["log_occ"] = np.log1p(X["AveOccup"])
    out["inc_per_room"] = X["MedInc"] / X["AveRooms"].replace(0, np.nan)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


ytr = train[TARGET].values
Ctr = coords(train)

# Out-of-fold KNN target encodings for train
oof = np.zeros((len(train), len(KS)))
kf = KFold(n_splits=5, shuffle=True, random_state=RS)
for tr_idx, va_idx in kf.split(Ctr):
    for j, k in enumerate(KS):
        knn = KNeighborsRegressor(n_neighbors=k, weights="distance")
        knn.fit(Ctr[tr_idx], ytr[tr_idx])
        oof[va_idx, j] = knn.predict(Ctr[va_idx])

# Full-train KNN models for new data
knns = [
    KNeighborsRegressor(n_neighbors=k, weights="distance").fit(Ctr, ytr) for k in KS
]


def add_knn(F, knn_vals):
    F = F.copy()
    for j, k in enumerate(KS):
        F[f"knn{k}"] = knn_vals[:, j]
    return F


Xtr = add_knn(make_features(train), oof)
imputer = SimpleImputer(strategy="median").fit(Xtr)
Xtr_i = imputer.transform(Xtr)

model = GradientBoostingRegressor(
    loss="huber",
    alpha=0.95,
    n_estimators=1500,
    learning_rate=0.02,
    max_depth=7,
    subsample=0.8,
    min_samples_leaf=10,
    max_features=0.6,
    random_state=RS,
)
model.fit(Xtr_i, ytr)


def predict(X):
    """Predict MedHouseVal.
    X: pandas DataFrame with the feature columns (AveBedrms, AveOccup, AveRooms,
    HouseAge, Latitude, Longitude, MedInc, Population).
    Returns a 1-D numpy array of predicted values."""
    C = coords(X)
    kv = np.column_stack([m.predict(C) for m in knns])
    F = add_knn(make_features(X), kv)
    return model.predict(imputer.transform(F)).ravel()


pred = predict(val)
rmse = np.sqrt(mean_squared_error(val[TARGET].values, pred))
print(f"Validation RMSE: {rmse:.5f}")
