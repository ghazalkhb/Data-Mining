import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

SEED = 42
TARGET = "MedHouseVal"
KS = [5, 20, 50]
N_FOLDS = 20

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

feat_cols = [c for c in train.columns if c != TARGET]


def base_features(X):
    X = X[feat_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    d = pd.DataFrame(index=X.index)
    for c in feat_cols:
        d[c] = X[c]
    d["LogPop"] = np.log1p(X["Population"].clip(lower=0))
    d["LogOccup"] = np.log1p(X["AveOccup"].clip(lower=0))
    d["LogRooms"] = np.log1p(X["AveRooms"].clip(lower=0))
    d["BedRatio"] = X["AveBedrms"] / X["AveRooms"]
    d["IncPerRoom"] = X["MedInc"] / X["AveRooms"]
    for ang in (15, 30, 45, 60):
        a = np.deg2rad(ang)
        d[f"rot{ang}_a"] = X["Longitude"] * np.cos(a) + X["Latitude"] * np.sin(a)
        d[f"rot{ang}_b"] = X["Latitude"] * np.cos(a) - X["Longitude"] * np.sin(a)
    cities = {
        "LA": (34.05, -118.25),
        "SF": (37.77, -122.42),
        "SD": (32.72, -117.16),
        "SJ": (37.34, -121.89),
        "SAC": (38.58, -121.49),
    }
    for n, (la, lo) in cities.items():
        d[f"dist_{n}"] = np.sqrt((X["Latitude"] - la) ** 2 + (X["Longitude"] - lo) ** 2)
    return d


def coords(X):
    return X[["Latitude", "Longitude"]].values


def knn_feats(ref_xy, ref_y, ref_inc, q_xy):
    nn = NearestNeighbors(n_neighbors=max(KS)).fit(ref_xy)
    dist, idx = nn.kneighbors(q_xy)
    out = []
    for k in KS:
        out.append(ref_y[idx[:, :k]].mean(axis=1))
    out.append(ref_y[idx[:, :20]].std(axis=1))
    out.append(dist[:, :20].mean(axis=1))
    out.append(ref_y[idx[:, :20]].mean(axis=1))
    out.append(ref_inc[idx[:, :20]].mean(axis=1))
    return np.column_stack(out)


ytr = train[TARGET].values
xy_tr = coords(train)
inc_tr = train["MedInc"].values

oof = None
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for tr_i, te_i in kf.split(train):
    f = knn_feats(xy_tr[tr_i], ytr[tr_i], inc_tr[tr_i], xy_tr[te_i])
    if oof is None:
        oof = np.zeros((len(train), f.shape[1]))
    oof[te_i] = f

imputer = SimpleImputer(strategy="median")
Btr = base_features(train)
Xtr = np.hstack([Btr.values, oof])
Xtr = imputer.fit_transform(Xtr)

model = HistGradientBoostingRegressor(
    learning_rate=0.05,
    max_iter=600,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED,
)
model.fit(Xtr, ytr)


def _build(X):
    B = base_features(X)
    K = knn_feats(xy_tr, ytr, inc_tr, coords(X))
    return imputer.transform(np.hstack([B.values, K]))


def predict(X):
    """X: pandas DataFrame with the feature columns (MedHouseVal optional).
    Returns 1-D numpy array of predicted MedHouseVal."""
    return np.asarray(model.predict(_build(X))).ravel()


pred = predict(val)
rmse = np.sqrt(mean_squared_error(val[TARGET].values, pred))
print(f"Validation RMSE: {rmse:.5f}")
