import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

train = pd.read_csv("./input/train.csv")
val = pd.read_csv("./input/validation.csv")
TARGET = "MedHouseVal"
BASE_FEATS = [c for c in train.columns if c != TARGET]

CITIES = {
    "la": (34.05, -118.25),
    "sf": (37.77, -122.42),
    "sd": (32.72, -117.16),
    "sj": (37.34, -121.89),
}

# Fitted preprocessing: medians from the training data only
medians = train[BASE_FEATS].median()


def make_features(X):
    X = X.copy()
    for c in BASE_FEATS:
        if c not in X.columns:
            X[c] = np.nan
    X = X[BASE_FEATS].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(medians)
    F = X.copy()
    F["BedRoomRatio"] = X["AveBedrms"] / X["AveRooms"].clip(lower=0.1)
    F["LogPop"] = np.log1p(X["Population"])
    F["LogOccup"] = np.log1p(X["AveOccup"])
    F["RoomsPerPerson"] = X["AveRooms"] / X["AveOccup"].clip(lower=0.1)
    for name, (la, lo) in CITIES.items():
        F["dist_" + name] = np.sqrt(
            (X["Latitude"] - la) ** 2 + (X["Longitude"] - lo) ** 2
        )
    F["rot1"] = X["Latitude"] + X["Longitude"]
    F["rot2"] = X["Latitude"] - X["Longitude"]
    return F


model = HistGradientBoostingRegressor(
    learning_rate=0.06,
    max_iter=600,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    random_state=42,
)
model.fit(make_features(train[BASE_FEATS]), train[TARGET])


def predict(X):
    """Predict MedHouseVal.
    X: pandas DataFrame with the feature columns (MedInc, HouseAge, AveRooms,
    AveBedrms, Population, AveOccup, Latitude, Longitude).
    Returns a 1-D numpy array of predicted values."""
    return model.predict(make_features(X))


pred = predict(val)
rmse = np.sqrt(mean_squared_error(val[TARGET], pred))
print(f"Validation RMSE: {rmse:.5f}")

# Write test predictions if a test file is available
for p in ["./input/test.csv"]:
    if os.path.exists(p):
        test = pd.read_csv(p)
        os.makedirs("./working", exist_ok=True)
        pd.DataFrame({TARGET: predict(test)}).to_csv(
            "./working/submission.csv", index=False
        )
