import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error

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

CITIES = {
    "la": (34.05, -118.24),
    "sf": (37.77, -122.42),
    "sd": (32.72, -117.16),
    "sj": (37.34, -121.89),
    "sac": (38.58, -121.49),
}


def make_features(X):
    """Build engineered features from a DataFrame with the raw feature columns."""
    X = X.copy()
    for c in BASE:
        if c not in X.columns:
            X[c] = np.nan
    df = (
        X[BASE].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    )
    lat, lon = df["Latitude"], df["Longitude"]
    for ang in (15, 30, 45, 60):
        t = np.deg2rad(ang)
        df[f"rot_x_{ang}"] = lon * np.cos(t) + lat * np.sin(t)
        df[f"rot_y_{ang}"] = lat * np.cos(t) - lon * np.sin(t)
    dmin = None
    for name, (clat, clon) in CITIES.items():
        d = np.sqrt((lat - clat) ** 2 + (lon - clon) ** 2)
        df[f"dist_{name}"] = d
        dmin = d if dmin is None else np.minimum(dmin, d)
    df["dist_min_city"] = dmin
    df["bed_ratio"] = df["AveBedrms"] / df["AveRooms"]
    df["log_pop"] = np.log1p(df["Population"].clip(lower=0))
    df["log_occup"] = np.log1p(df["AveOccup"].clip(lower=0))
    df["log_inc"] = np.log1p(df["MedInc"].clip(lower=0))
    df["rooms_per_person"] = df["AveRooms"] / df["AveOccup"]
    return df


X_train = make_features(train.drop(columns=[TARGET]))
y_train = train[TARGET].values
X_val = make_features(val.drop(columns=[TARGET]))
y_val = val[TARGET].values

imputer = SimpleImputer(strategy="median")
Xtr = imputer.fit_transform(X_train)
Xva = imputer.transform(X_val)
feature_names = list(X_train.columns)

model = ExtraTreesRegressor(
    n_estimators=400, min_samples_leaf=2, max_features=0.6, n_jobs=-1, random_state=42
)
model.fit(Xtr, y_train)


def predict(X):
    """Predict MedHouseVal for a pandas DataFrame of raw feature columns.

    Returns a 1-D numpy array of predicted values."""
    F = make_features(X)[feature_names]
    return model.predict(imputer.transform(F))


pred = predict(val.drop(columns=[TARGET]))
rmse = np.sqrt(mean_squared_error(y_val, pred))
print(f"Validation RMSE: {rmse:.5f}")
