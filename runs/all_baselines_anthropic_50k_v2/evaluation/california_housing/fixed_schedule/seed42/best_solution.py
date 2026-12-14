import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold

SEED = 42
np.random.seed(SEED)
os.makedirs("./working", exist_ok=True)

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "MedHouseVal"
BASE = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
CITIES = [
    (34.05, -118.25),
    (37.77, -122.42),
    (32.72, -117.16),
    (36.74, -119.78),
    (38.58, -121.49),
    (37.34, -121.89),
    (33.68, -117.83),
]
KS = [5, 20, 50]
KMAX = max(KS)

imputer = SimpleImputer(strategy="median")
imputer.fit(train[BASE])


def clean(X):
    X = X.reindex(columns=BASE).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame(imputer.transform(X), columns=BASE, index=X.index)


def fe(D):
    F = D.copy()
    F["BedRatio"] = F["AveBedrms"] / F["AveRooms"].clip(lower=0.1)
    F["LogPop"] = np.log1p(F["Population"])
    F["LogOcc"] = np.log1p(F["AveOccup"])
    F["RoomsPerInc"] = F["MedInc"] / F["AveRooms"].clip(lower=0.1)
    lat, lon = F["Latitude"], F["Longitude"]
    for ang in (30, 60):
        a = np.deg2rad(ang)
        F[f"rot{ang}_x"] = np.cos(a) * lon + np.sin(a) * lat
        F[f"rot{ang}_y"] = -np.sin(a) * lon + np.cos(a) * lat
    dmin = None
    for i, (clat, clon) in enumerate(CITIES):
        d = np.sqrt((lat - clat) ** 2 + (lon - clon) ** 2)
        dmin = d if dmin is None else np.minimum(dmin, d)
        if i < 3:
            F[f"dist_{i}"] = d
    F["log_dmin"] = np.log(dmin + 1e-3)
    return F


def knn_feats(nbr_y, nbr_inc, query_inc, dist):
    """nbr_y, nbr_inc: (n, KMAX) neighbor targets/incomes sorted by distance."""
    out = {}
    for k in KS:
        out[f"knn_y_{k}"] = nbr_y[:, :k].mean(axis=1)
        out[f"knn_ymed_{k}"] = np.median(nbr_y[:, :k], axis=1)
    out["knn_y_std20"] = nbr_y[:, :20].std(axis=1)
    out["knn_inc_diff"] = query_inc - nbr_inc[:, :20].mean(axis=1)
    out["knn_dist5"] = dist[:, :5].mean(axis=1)
    return pd.DataFrame(out)


Xtr_c = clean(train)
ytr = train[TARGET].values
coords_tr = Xtr_c[["Latitude", "Longitude"]].values
inc_tr = Xtr_c["MedInc"].values

# Out-of-fold KNN encodings for train
oof = [None] * len(train)
parts = []
idx_all = []
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
for tr_i, te_i in kf.split(coords_tr):
    nn = NearestNeighbors(n_neighbors=KMAX).fit(coords_tr[tr_i])
    dist, ind = nn.kneighbors(coords_tr[te_i])
    f = knn_feats(ytr[tr_i][ind], inc_tr[tr_i][ind], inc_tr[te_i], dist)
    f.index = te_i
    parts.append(f)
knn_train = pd.concat(parts).sort_index()

nn_full = NearestNeighbors(n_neighbors=KMAX).fit(coords_tr)


def build(X):
    C = clean(X)
    F = fe(C).reset_index(drop=True)
    dist, ind = nn_full.kneighbors(C[["Latitude", "Longitude"]].values)
    K = knn_feats(ytr[ind], inc_tr[ind], C["MedInc"].values, dist)
    return pd.concat([F, K], axis=1)


Ftr = pd.concat(
    [fe(Xtr_c).reset_index(drop=True), knn_train.reset_index(drop=True)], axis=1
)
FEATS = list(Ftr.columns)

model = HistGradientBoostingRegressor(
    learning_rate=0.04,
    max_iter=1500,
    max_leaf_nodes=24,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=50,
    random_state=SEED,
)
model.fit(Ftr[FEATS], ytr)


def predict(X):
    """X: pandas DataFrame with the feature columns (MedInc, HouseAge, AveRooms, AveBedrms,
    Population, AveOccup, Latitude, Longitude). Returns 1-D numpy array of predicted MedHouseVal.
    """
    F = build(X)
    return np.asarray(model.predict(F[FEATS])).ravel()


pred = predict(val.drop(columns=[TARGET]))
rmse = float(np.sqrt(np.mean((val[TARGET].values - pred) ** 2)))
print(f"Validation RMSE: {rmse:.5f}")
pd.DataFrame({"MedHouseVal": pred}).to_csv("./working/submission.csv", index=False)
