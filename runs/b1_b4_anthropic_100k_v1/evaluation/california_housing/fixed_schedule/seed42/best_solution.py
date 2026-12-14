import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

SEED = 42
train = pd.read_csv("./input/train.csv")
valid = pd.read_csv("./input/validation.csv")
TARGET = "MedHouseVal"
feat_cols = [c for c in train.columns if c != TARGET]

K_LIST = (10, 30)
N_SPLITS = 20


def coords(df):
    return np.c_[df["Latitude"].values, df["Longitude"].values * 0.8]


def lin_x(inc):
    return np.log(np.clip(inc, 0.5, None)).reshape(-1, 1)


def nbr_feats(ref_xy, ref_y, ref_inc, query_xy, query_inc):
    kmax = max(K_LIST)
    nn = NearestNeighbors(n_neighbors=kmax).fit(ref_xy)
    d, idx = nn.kneighbors(query_xy)
    ys = ref_y[idx]
    out = []
    for k in K_LIST:
        out.append(ys[:, :k].mean(1))
        out.append(np.median(ys[:, :k], axis=1))
        out.append(ys[:, :k].std(1))
    out.append(d[:, :10].mean(1))
    out.append(d[:, 0])
    w = 1.0 / (d[:, :10] + 1e-3)
    out.append((w * ys[:, :10]).sum(1) / w.sum(1))
    inc = np.clip(ref_inc[idx], 0.5, None)
    ratio = ys / inc
    r10 = ratio[:, :10].mean(1)
    r30 = ratio[:, :30].mean(1)
    out.append(r10)
    out.append(r30)
    out.append(r10 * np.clip(query_inc, 0.5, None))
    out.append(r30 * np.clip(query_inc, 0.5, None))
    # residual-from-income-trend neighbor features
    lr = LinearRegression().fit(lin_x(ref_inc), ref_y)
    ref_res = ref_y - lr.predict(lin_x(ref_inc))
    rs = ref_res[idx]
    q_lin = lr.predict(lin_x(query_inc))
    res10 = rs[:, :10].mean(1)
    res30 = rs[:, :30].mean(1)
    out.append(res10)
    out.append(res30)
    out.append(q_lin)
    out.append(q_lin + res10)
    out.append(q_lin + res30)
    return np.column_stack(out)


def base_feats(df):
    X = df[feat_cols].copy()
    X["RoomsPerOcc"] = X["AveRooms"] / X["AveOccup"]
    X["BedRatio"] = X["AveBedrms"] / X["AveRooms"]
    X["LogPop"] = np.log1p(X["Population"])
    X["LogOccup"] = np.log1p(X["AveOccup"])
    X["Rot1"] = X["Latitude"] + X["Longitude"]
    X["Rot2"] = X["Latitude"] - X["Longitude"]
    cities = {
        "LA": (34.05, -118.25),
        "SF": (37.77, -122.42),
        "SD": (32.72, -117.16),
        "SJ": (37.34, -121.89),
        "SAC": (38.58, -121.49),
    }
    for n, (la, lo) in cities.items():
        X["d_" + n] = np.hypot(X["Latitude"] - la, X["Longitude"] - lo)
    X["IncPerRoom"] = X["MedInc"] / X["AveRooms"]
    return X.replace([np.inf, -np.inf], np.nan)


ytr = train[TARGET].values
inc_tr = train["MedInc"].values
xy_tr = coords(train)

n_nb = 3 * len(K_LIST) + 2 + 1 + 4 + 5
oof = np.zeros((len(train), n_nb))
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
for tr_i, va_i in kf.split(train):
    oof[va_i] = nbr_feats(
        xy_tr[tr_i], ytr[tr_i], inc_tr[tr_i], xy_tr[va_i], inc_tr[va_i]
    )
nbr_cols = [f"nb{i}" for i in range(oof.shape[1])]

Xtr = pd.concat(
    [base_feats(train).reset_index(drop=True), pd.DataFrame(oof, columns=nbr_cols)],
    axis=1,
)

imputer = SimpleImputer(strategy="median").fit(Xtr)
Xtr_imp = imputer.transform(Xtr)

configs = [
    (SEED, 31, 0.10),
    (SEED + 1, 24, 0.12),
    (SEED + 2, 40, 0.10),
    (SEED + 3, 31, 0.15),
    (SEED + 4, 20, 0.10),
]
models = []
for rs_, leaves, vf in configs:
    m = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=leaves,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=vf,
        n_iter_no_change=30,
        random_state=rs_,
    )
    m.fit(Xtr_imp, ytr)
    models.append(m)
model = models


def predict(X):
    """Predict MedHouseVal for a DataFrame X containing the original feature columns
    (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude).
    Neighbor-price features are computed from the training set. Returns a 1-D numpy array
    (average of the seed-bagged gradient boosting models).
    """
    X = X.reset_index(drop=True)
    nb = nbr_feats(xy_tr, ytr, inc_tr, coords(X), X["MedInc"].values)
    F = pd.concat([base_feats(X), pd.DataFrame(nb, columns=nbr_cols)], axis=1)
    F = F[Xtr.columns]
    Fi = imputer.transform(F)
    return np.mean([m.predict(Fi) for m in models], axis=0)


pred = predict(valid[feat_cols])
rmse = float(np.sqrt(mean_squared_error(valid[TARGET].values, pred)))
print(f"Validation RMSE: {rmse:.5f}")

os.makedirs("./working", exist_ok=True)
pd.DataFrame({"MedHouseVal": pred}).to_csv("./working/submission.csv", index=False)
