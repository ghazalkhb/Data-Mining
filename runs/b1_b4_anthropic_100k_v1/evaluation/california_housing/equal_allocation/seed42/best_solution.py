import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

RS = 42
TARGET = "MedHouseVal"
KS = [5, 20, 60]
KMAX = max(KS)

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")

BASE_COLS = [c for c in train.columns if c != TARGET]


def base_features(X):
    X = X[BASE_COLS].copy()
    df = pd.DataFrame(index=X.index)
    for c in BASE_COLS:
        df[c] = X[c].astype(float)
    df["bed_ratio"] = X["AveBedrms"] / X["AveRooms"]
    df["log_pop"] = np.log1p(X["Population"].clip(lower=0))
    df["log_occup"] = np.log(X["AveOccup"].clip(lower=1e-3))
    df["inc_rooms"] = X["MedInc"] * X["AveRooms"]
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


Xtr_base = base_features(train)
FEAT_COLS = list(Xtr_base.columns)
imputer = SimpleImputer(strategy="median").fit(Xtr_base)
coord_imp = SimpleImputer(strategy="median").fit(train[["Latitude", "Longitude"]])

ytr = train[TARGET].values
coords_tr = coord_imp.transform(train[["Latitude", "Longitude"]])
Xtr_imp = imputer.transform(Xtr_base)
inc_idx = FEAT_COLS.index("MedInc")
age_idx = FEAT_COLS.index("HouseAge")
inc_tr = Xtr_imp[:, inc_idx]
age_tr = Xtr_imp[:, age_idx]


def feats_from(dist, idx, ysrc, inc_src, age_src, own_inc, own_age):
    out = []
    for k in KS:
        out.append(ysrc[idx[:, :k]].mean(axis=1))
    out.append(ysrc[idx[:, :20]].std(axis=1))
    out.append(dist[:, :20].mean(axis=1))
    ninc = inc_src[idx[:, :20]].mean(axis=1)
    out.append(ninc)
    out.append(own_inc - ninc)
    nage = age_src[idx[:, :20]].mean(axis=1)
    out.append(own_age - nage)
    ninc5 = inc_src[idx[:, :5]].mean(axis=1)
    out.append(own_inc - ninc5)
    return np.column_stack(out)


NF = len(KS) + 6
oof = np.zeros((len(train), NF))
kf = KFold(n_splits=5, shuffle=True, random_state=RS)
fold_nns = []  # (nn index, fold train indices)
for tr_i, te_i in kf.split(coords_tr):
    nn_f = NearestNeighbors(n_neighbors=KMAX).fit(coords_tr[tr_i])
    fold_nns.append((nn_f, tr_i))
    d, i = nn_f.kneighbors(coords_tr[te_i])
    oof[te_i] = feats_from(
        d, i, ytr[tr_i], inc_tr[tr_i], age_tr[tr_i], inc_tr[te_i], age_tr[te_i]
    )


def build(X, oof_feats=None):
    b = imputer.transform(base_features(X))
    if oof_feats is None:
        c = coord_imp.transform(X[["Latitude", "Longitude"]])
        acc = np.zeros((len(X), NF))
        for nn_f, tr_i in fold_nns:
            d, i = nn_f.kneighbors(c)
            acc += feats_from(
                d,
                i,
                ytr[tr_i],
                inc_tr[tr_i],
                age_tr[tr_i],
                b[:, inc_idx],
                b[:, age_idx],
            )
        oof_feats = acc / len(fold_nns)
    return np.hstack([b, oof_feats])


Xtr = build(train, oof)
Xva = build(val)

model = GradientBoostingRegressor(
    loss="huber",
    n_estimators=600,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    min_samples_leaf=10,
    random_state=RS,
)
model.fit(Xtr, ytr)


def predict(X):
    """X: pandas DataFrame with feature columns (AveBedrms, AveOccup, AveRooms,
    HouseAge, Latitude, Longitude, MedInc, Population). Returns 1-D numpy array
    of predicted MedHouseVal."""
    return np.asarray(model.predict(build(X))).ravel()


pred = predict(val.drop(columns=[TARGET]))
rmse = np.sqrt(mean_squared_error(val[TARGET], pred))
print(f"Validation RMSE: {rmse:.5f}")
