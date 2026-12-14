import os
import json
import numpy as np
import pandas as pd

base = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/100000/sela/seed102/datasets/bank_marketing"
out_dir = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/100000/sela/seed102/workspace/bank_marketing"
os.makedirs(out_dir, exist_ok=True)

train = pd.read_csv(f"{base}/split_train.csv")
dev = pd.read_csv(f"{base}/split_dev.csv")
test = pd.read_csv(f"{base}/split_test_wo_target.csv")

with open(f"{base}/dataset_info.json") as f:
    info = json.load(f)
print("Dataset info:")
print(json.dumps(info, indent=2)[:3000])

print("\nShapes: train", train.shape, "dev", dev.shape, "test", test.shape)
print("\nColumns in train:", list(train.columns))
print("Columns in test not in train:", set(test.columns) - set(train.columns))
print("Columns in train not in test:", set(train.columns) - set(test.columns))

print("\nDtypes:")
print(train.dtypes)

print("\nMissing values (train/dev/test):")
print(pd.DataFrame({"train": train.isnull().sum(), "dev": dev.isnull().sum(), "test": test.isnull().sum()}))

print("\nTarget distribution (train):")
print(train["y"].value_counts(dropna=False))
print(train["y"].value_counts(normalize=True))
print("\nTarget distribution (dev):")
print(dev["y"].value_counts(normalize=True))

feat_train = train.drop(columns=["y"])
num_cols = feat_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = feat_train.select_dtypes(exclude=[np.number]).columns.tolist()
print("\nNumeric columns:", num_cols)
print("Categorical columns:", cat_cols)

print("\nNumeric summary:")
print(train[num_cols].describe().T)

print("\nCategorical summary:")
for c in cat_cols:
    print(f"\n-- {c} (nunique={train[c].nunique()})")
    print(train[c].value_counts(dropna=False))
    print("Target rate by category:")
    print(train.groupby(c)["y"].apply(lambda s: (s.astype(str).isin(["yes", "1", "True"])).mean()).round(3))

# Special values
if "pdays" in train.columns:
    print("\npdays == -1 or 999 share:", (train["pdays"].isin([-1, 999])).mean())
if "duration" in train.columns:
    print("duration present (note: potential leakage-like feature, known only after call)")

# Numeric correlations with the target
y_bin = train["y"].astype(str).isin(["yes", "1", "True"]).astype(int)
print("\nCorrelation of numeric features with target:")
print(train[num_cols].corrwith(y_bin).sort_values(ascending=False))
print("\nDuplicate rows in train:", train.duplicated().sum())


# ---- next task ----

from sklearn.preprocessing import StandardScaler

# Target kept separate and only mapped to 0/1 for modelling (original column untouched)
y_train = (train["y"] == "yes").astype(int).values
y_dev = (dev["y"] == "yes").astype(int).values

edu_map = {"illiterate": 0, "basic.4y": 1, "basic.6y": 2, "basic.9y": 3,
           "high.school": 4, "professional.course": 5, "university.degree": 6}
month_map = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul",
                                         "aug", "sep", "oct", "nov", "dec"], start=1)}
dow_map = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5}
tri_map = {"no": 0, "yes": 1, "unknown": -1}
nominal_cols = ["job", "marital", "poutcome"]

# Statistics learned from TRAIN only (features only, no target)
edu_median = pd.Series(train["education"].map(edu_map)).median()
freq_maps = {c: train[c].value_counts(normalize=True).to_dict() for c in nominal_cols}
cat_code_maps = {c: {v: i for i, v in enumerate(sorted(train[c].unique()))} for c in nominal_cols}

def preprocess(df):
    d = df.drop(columns=["y"], errors="ignore").copy()
    f = pd.DataFrame(index=d.index)

    # Count of 'unknown' values across categorical columns
    cat_all = d.select_dtypes(exclude=[np.number])
    f["n_unknown"] = (cat_all == "unknown").sum(axis=1)

    # Ordinal / binary encodings
    f["education_ord"] = d["education"].map(edu_map)
    f["education_unknown"] = f["education_ord"].isnull().astype(int)
    f["education_ord"] = f["education_ord"].fillna(edu_median)
    f["month_num"] = d["month"].map(month_map)
    f["dow_num"] = d["day_of_week"].map(dow_map)
    for c in ["default", "housing", "loan"]:
        f[c] = d[c].map(tri_map).fillna(-1).astype(int)
    f["contact_cellular"] = (d["contact"] == "cellular").astype(int)

    # Nominal: frequency + integer code (unseen -> 0 / -1), no one-hot
    for c in nominal_cols:
        f[c + "_freq"] = d[c].map(freq_maps[c]).fillna(0.0)
        f[c + "_code"] = d[c].map(cat_code_maps[c]).fillna(-1).astype(int)

    # Numeric and engineered features
    f["age"] = d["age"]
    f["age_bin"] = pd.cut(d["age"], bins=[0, 24, 34, 44, 54, 64, 200], labels=False).astype(int)
    f["is_senior"] = (d["age"] >= 60).astype(int)
    f["campaign_log"] = np.log1p(d["campaign"])
    f["campaign_high"] = (d["campaign"] > 5).astype(int)
    f["prev_contacted"] = (d["pdays"] != 999).astype(int)
    f["pdays_clean"] = d["pdays"].where(d["pdays"] != 999, 30)  # sentinel -> cap beyond observed range
    f["previous"] = d["previous"]
    f["previous_log"] = np.log1p(d["previous"])
    f["prev_success"] = (d["poutcome"] == "success").astype(int)
    for c in ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]:
        f[c] = d[c]
    f["euribor_x_emp"] = d["euribor3m"] * d["emp.var.rate"]
    f["is_spring_autumn"] = d["month"].isin(["mar", "sep", "oct", "dec"]).astype(int)
    return f

X_train = preprocess(train)
X_dev = preprocess(dev)
X_test = preprocess(test)

# Scale only continuous columns; scaler fit on train
scale_cols = ["age", "campaign_log", "pdays_clean", "previous", "previous_log", "education_ord",
              "month_num", "dow_num", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
              "euribor3m", "nr.employed", "euribor_x_emp", "job_freq", "marital_freq",
              "poutcome_freq", "n_unknown"]
scaler = StandardScaler().fit(X_train[scale_cols])
for X in (X_train, X_dev, X_test):
    X[scale_cols] = scaler.transform(X[scale_cols])

print("Shapes:", X_train.shape, X_dev.shape, X_test.shape)
print("Columns identical:", list(X_train.columns) == list(X_dev.columns) == list(X_test.columns))
print("Remaining NaNs:", X_train.isnull().sum().sum(), X_dev.isnull().sum().sum(), X_test.isnull().sum().sum())
print("Target not in features:", "y" not in X_train.columns)
print(X_train.head())


# ---- next task ----

import time
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

models = {
    "LogisticRegression": LogisticRegression(C=1.0, max_iter=2000),
    "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, max_features="sqrt",
                                           n_jobs=-1, random_state=42),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                   subsample=0.8, random_state=42),
    "HistGB": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=4,
                                             min_samples_leaf=30, l2_regularization=1.0,
                                             early_stopping=True, validation_fraction=0.1,
                                             random_state=42),
}

results = {}
fitted = {}
for name, m in models.items():
    t0 = time.time()
    m.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, m.predict(X_train))
    dv_acc = accuracy_score(y_dev, m.predict(X_dev))
    results[name] = (tr_acc, dv_acc)
    fitted[name] = m
    print(f"{name:20s} train={tr_acc:.4f} dev={dv_acc:.4f} ({time.time()-t0:.1f}s)")

# Tune HistGB a bit
best_hgb, best_hgb_acc = None, 0
for lr in [0.03, 0.05]:
    for depth in [3, 4, 6]:
        for leaf in [20, 50]:
            m = HistGradientBoostingClassifier(learning_rate=lr, max_iter=500, max_depth=depth,
                                               min_samples_leaf=leaf, l2_regularization=1.0,
                                               early_stopping=True, validation_fraction=0.15,
                                               n_iter_no_change=30, random_state=42)
            m.fit(X_train, y_train)
            acc = accuracy_score(y_dev, m.predict(X_dev))
            if acc > best_hgb_acc:
                best_hgb, best_hgb_acc = m, acc
                best_cfg = (lr, depth, leaf)
print("Best tuned HistGB cfg:", best_cfg, "dev acc:", round(best_hgb_acc, 4))
fitted["HistGB_tuned"] = best_hgb
results["HistGB_tuned"] = (accuracy_score(y_train, best_hgb.predict(X_train)), best_hgb_acc)

# Soft-voting ensemble of probability models
ens_names = ["RandomForest", "GradientBoosting", "HistGB_tuned", "LogisticRegression"]
def ens_proba(X):
    return np.mean([fitted[n].predict_proba(X)[:, 1] for n in ens_names], axis=0)
ens_tr = accuracy_score(y_train, (ens_proba(X_train) > 0.5).astype(int))
ens_dv = accuracy_score(y_dev, (ens_proba(X_dev) > 0.5).astype(int))
results["Ensemble"] = (ens_tr, ens_dv)
print(f"Ensemble train={ens_tr:.4f} dev={ens_dv:.4f}")

best_name = max(results, key=lambda k: results[k][1])
print("\nBest model:", best_name)

def predict_labels(X):
    if best_name == "Ensemble":
        p = (ens_proba(X) > 0.5).astype(int)
    else:
        p = fitted[best_name].predict(X)
    return np.where(p == 1, "yes", "no")

dev_pred = predict_labels(X_dev)
test_pred = predict_labels(X_test)
pd.DataFrame({"target": dev_pred}).to_csv(f"{out_dir}/dev_predictions.csv", index=False)
pd.DataFrame({"target": test_pred}).to_csv(f"{out_dir}/test_predictions.csv", index=False)

train_pred = predict_labels(X_train)
print(f"Final train accuracy: {accuracy_score(train['y'], train_pred):.4f}")
print(f"Final dev accuracy:   {accuracy_score(dev['y'], dev_pred):.4f}")
print("Saved:", len(dev_pred), "dev preds,", len(test_pred), "test preds")
print("Test pred distribution:", pd.Series(test_pred).value_counts(normalize=True).round(3).to_dict())
