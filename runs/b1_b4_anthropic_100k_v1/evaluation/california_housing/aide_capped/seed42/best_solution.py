import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error

RS = 42
TARGET = "MedHouseVal"
train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
BASE = [c for c in train.columns if c != TARGET]
KS = [5, 20, 80]
N_FOLDS = 20
KI = 20

CITIES = [
    (34.05, -118.25),
    (37.77, -122.42),
    (32.72, -117.16),
    (36.75, -119.77),
    (38.58, -121.49),
]


def fe(X):
    X = X[BASE].copy()
    out = pd.DataFrame(index=X.index)
    for c in BASE:
        out[c] = X[c].astype(float)
    out["LogPop"] = np.log1p(X["Population"].clip(lower=0))
    out["LogOccup"] = np.log1p(X["AveOccup"].clip(lower=0))
    out["LogRooms"] = np.log1p(X["AveRooms"].clip(lower=0))
    out["BedRatio"] = X["AveBedrms"] / X["AveRooms"].replace(0, np.nan)
    out["IncPerRoom"] = X["MedInc"] / X["AveRooms"].replace(0, np.nan)
    for i, (la, lo) in enumerate(CITIES):
        out[f"dist{i}"] = np.sqrt(
            (X["Latitude"] - la) ** 2 + (X["Longitude"] - lo) ** 2
        )
    out["rot1"] = X["Latitude"] + X["Longitude"]
    out["rot2"] = X["Latitude"] - X["Longitude"]
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def knn_feats(train_xy, train_y, query_xy):
    kmax = max(KS)
    nn = NearestNeighbors(n_neighbors=kmax).fit(train_xy)
    d, idx = nn.kneighbors(query_xy)
    yv = train_y[idx]
    feats = []
    for k in KS:
        feats += [yv[:, :k].mean(1), np.median(yv[:, :k], axis=1), d[:, :k].mean(1)]
    feats.append(yv.std(1))
    feats.append(yv[:, :5].mean(1) - yv.mean(1))
    return np.column_stack(feats)


imputer = SimpleImputer(strategy="median")
Ftr = fe(train)
Ftr_imp = imputer.fit_transform(Ftr)
cols = list(Ftr.columns)
xy_tr = train[["Latitude", "Longitude"]].values
y_tr = train[TARGET].values
inc_tr = Ftr_imp[:, cols.index("MedInc")]

# neighbour-income features (no target involved)
nn_inc = NearestNeighbors(n_neighbors=KI + 1).fit(xy_tr)


def inc_feats(xy, inc, is_train):
    d, idx = nn_inc.kneighbors(xy)
    if is_train:
        idx = idx[:, 1:]
    else:
        idx = idx[:, :KI]
    m = inc_tr[idx].mean(1)
    return np.column_stack([m, inc - m])


nf = 3 * len(KS) + 2
oof = np.zeros((len(train), nf))
for tr_i, va_i in KFold(N_FOLDS, shuffle=True, random_state=RS).split(xy_tr):
    oof[va_i] = knn_feats(xy_tr[tr_i], y_tr[tr_i], xy_tr[va_i])

Xtr = np.hstack([Ftr_imp, oof, inc_feats(xy_tr, inc_tr, True)])

params = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    min_samples_leaf=10,
    max_features=0.7,
    random_state=RS,
)
model_huber = GradientBoostingRegressor(loss="huber", **params)
model_huber.fit(Xtr, y_tr)
model_sq = GradientBoostingRegressor(loss="squared_error", **params)
model_sq.fit(Xtr, y_tr)
model = (model_huber, model_sq)


def predict(X):
    """X: pandas DataFrame with feature columns (as in train.csv, target optional).
    Returns 1-D numpy array of predicted MedHouseVal (average of Huber and
    squared-error gradient boosting models)."""
    F = imputer.transform(fe(X)[cols])
    xy = X[["Latitude", "Longitude"]].values
    kf = knn_feats(xy_tr, y_tr, xy)
    inf_ = inc_feats(xy, F[:, cols.index("MedInc")], False)
    Z = np.hstack([F, kf, inf_])
    return 0.5 * model_huber.predict(Z) + 0.5 * model_sq.predict(Z)


pred = predict(val)
rmse = float(np.sqrt(mean_squared_error(val[TARGET], pred)))
print(f"Validation RMSE: {rmse:.5f}")

if os.path.exists("./input/test.csv"):
    test = pd.read_csv("./input/test.csv")
    os.makedirs("./working", exist_ok=True)
    pd.DataFrame({"MedHouseVal": predict(test)}).to_csv(
        "./working/submission.csv", index=False
    )
