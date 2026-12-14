import os
import json
import numpy as np
import pandas as pd

base = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/50000/sela/seed101/datasets/bank_marketing"
out_dir = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/50000/sela/seed101/workspace/bank_marketing"
os.makedirs(out_dir, exist_ok=True)

train = pd.read_csv(f"{base}/split_train.csv")
dev = pd.read_csv(f"{base}/split_dev.csv")
test = pd.read_csv(f"{base}/split_test_wo_target.csv")

with open(f"{base}/dataset_info.json") as f:
    info = json.load(f)
print("Dataset info:")
print(json.dumps(info, indent=2)[:3000])

print("\nShapes: train", train.shape, "dev", dev.shape, "test", test.shape)
print("\nColumns in train but not test:", set(train.columns) - set(test.columns))
print("Columns in test but not train:", set(test.columns) - set(train.columns))

print("\nDtypes:")
print(train.dtypes)

print("\nMissing values (train/dev/test):")
print(pd.DataFrame({"train": train.isna().sum(), "dev": dev.isna().sum(), "test": test.isna().sum()}))

print("\nTarget distribution (train):")
print(train["y"].value_counts(dropna=False))
print(train["y"].value_counts(normalize=True))
print("\nTarget distribution (dev):")
print(dev["y"].value_counts(normalize=True))

feat_cols = [c for c in train.columns if c != "y"]
cat_cols = train[feat_cols].select_dtypes(include=["object", "category", "bool"]).columns.tolist()
num_cols = train[feat_cols].select_dtypes(include=[np.number]).columns.tolist()
print("\nCategorical columns:", cat_cols)
print("Numeric columns:", num_cols)

print("\nCategorical cardinality and top values:")
for c in cat_cols:
    print(f"- {c}: {train[c].nunique()} unique; unseen in test: {set(test[c].dropna()) - set(train[c].dropna())}")
    print(train[c].value_counts().head(12).to_dict())

print("\nNumeric summary:")
print(train[num_cols].describe().T)

print("\nSpecial value checks:")
if "pdays" in train.columns:
    print("pdays == -1 share:", (train["pdays"] == -1).mean())
if "previous" in train.columns:
    print("previous == 0 share:", (train["previous"] == 0).mean())
if "duration" in train.columns:
    print("duration == 0 count:", (train["duration"] == 0).sum())

print("\nCorrelation of numeric features with binary target:")
y_bin = (train["y"] == train["y"].value_counts().index[-1]).astype(int)
print("Positive (minority) class:", train["y"].value_counts().index[-1])
print(train[num_cols].corrwith(y_bin).sort_values(ascending=False))

print("\nDuplicate rows in train:", train.duplicated().sum())


# ---- next task ----

from sklearn.preprocessing import StandardScaler

target_col = "y"

# Fixed ordinal mappings (no dependence on data -> consistent across splits)
edu_order = {"illiterate": 0, "basic.4y": 1, "basic.6y": 2, "basic.9y": 3, "high.school": 4,
             "professional.course": 5, "university.degree": 6}
month_map = {m: i for i, m in enumerate(["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"], 1)}
dow_map = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5}
yn_map = {"no": 0, "yes": 1}            # 'unknown' -> -1
pout_map = {"failure": 0, "nonexistent": 1, "success": 2}

# Fit category-level info on TRAIN features only (no target used)
nominal_cols = ["job", "marital"]
cat_levels = {c: sorted(train[c].fillna("unknown").unique()) for c in nominal_cols}
freq_maps = {c: train[c].fillna("unknown").value_counts(normalize=True).to_dict() for c in nominal_cols}

def preprocess(df):
    d = df.copy()
    if target_col in d.columns:
        d = d.drop(columns=[target_col])   # target handled separately, never transformed
    d = d.replace("unknown", np.nan)

    # Unknown-count feature
    d["n_unknown"] = d[["job", "marital", "education", "default", "housing", "loan"]].isna().sum(axis=1)

    # Ordinal / binary encodings (unknown -> -1)
    d["education"] = d["education"].map(edu_order).fillna(-1)
    for c in ["default", "housing", "loan"]:
        d[c] = d[c].map(yn_map).fillna(-1)
    d["contact"] = d["contact"].map({"cellular": 1, "telephone": 0}).fillna(-1)
    d["month"] = d["month"].map(month_map).fillna(-1)
    d["day_of_week"] = d["day_of_week"].map(dow_map).fillna(-1)
    d["poutcome"] = d["poutcome"].map(pout_map).fillna(1)

    # Nominal: category code (from train levels) + frequency encoding
    for c in nominal_cols:
        s = d[c].fillna("unknown")
        lvl = {v: i for i, v in enumerate(cat_levels[c])}
        d[c + "_code"] = s.map(lvl).fillna(-1).astype(int)
        d[c + "_freq"] = s.map(freq_maps[c]).fillna(0.0)
        d = d.drop(columns=[c])

    # pdays engineering
    d["was_contacted_before"] = (d["pdays"] != 999).astype(int)
    d["pdays_clean"] = d["pdays"].where(d["pdays"] != 999, -1)
    d = d.drop(columns=["pdays"])
    d["prev_contacted_flag"] = (d["previous"] > 0).astype(int)

    # Age bins (ordinal) and other simple features
    d["age_bin"] = pd.cut(d["age"], bins=[0, 25, 35, 45, 55, 65, 120], labels=False).astype(int)
    d["is_senior"] = (d["age"] >= 60).astype(int)
    d["campaign_log"] = np.log1p(d["campaign"])
    d["campaign_high"] = (d["campaign"] > 5).astype(int)
    d["month_quarter"] = ((d["month"] - 1) // 3).where(d["month"] > 0, -1)
    d["euribor_x_emp"] = d["euribor3m"] * d["emp.var.rate"]
    return d

X_train = preprocess(train)
X_dev = preprocess(dev)
X_test = preprocess(test)
y_train = train[target_col].copy()
y_dev = dev[target_col].copy()

# Align columns
X_dev = X_dev[X_train.columns]
X_test = X_test[X_train.columns]

# Scaled copies for linear models (fit on train only; only continuous columns)
scale_cols = ["age", "campaign", "campaign_log", "pdays_clean", "previous", "emp.var.rate",
              "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "euribor_x_emp"]
scaler = StandardScaler().fit(X_train[scale_cols])
X_train_s, X_dev_s, X_test_s = X_train.copy(), X_dev.copy(), X_test.copy()
for X_s in (X_train_s, X_dev_s, X_test_s):
    X_s[scale_cols] = scaler.transform(X_s[scale_cols])

print("Shapes:", X_train.shape, X_dev.shape, X_test.shape)
print("Features:", X_train.columns.tolist())
print("Remaining NaNs (train/dev/test):", X_train.isna().sum().sum(), X_dev.isna().sum().sum(), X_test.isna().sum().sum())
print("Non-numeric columns:", X_train.select_dtypes(exclude=[np.number]).columns.tolist())
print("Target in features?", target_col in X_train.columns)
print("y_train distribution:", y_train.value_counts().to_dict())


# ---- next task ----

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import time

models = {
    "hgb": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, random_state=0),
    "hgb_shallow": HistGradientBoostingClassifier(learning_rate=0.03, max_iter=600, max_depth=4, min_samples_leaf=50,
                                                  l2_regularization=2.0, early_stopping=True, validation_fraction=0.1,
                                                  n_iter_no_change=40, random_state=1),
    "rf": RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features=0.4, n_jobs=-1, random_state=0),
    "et": ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0),
    "lr": LogisticRegression(C=1.0, max_iter=2000),
}

results = {}
fitted = {}
for name, m in models.items():
    t = time.time()
    if name == "lr":
        m.fit(X_train_s, y_train)
        tr, dv = m.predict(X_train_s), m.predict(X_dev_s)
    else:
        m.fit(X_train, y_train)
        tr, dv = m.predict(X_train), m.predict(X_dev)
    results[name] = (accuracy_score(y_train, tr), accuracy_score(y_dev, dv))
    fitted[name] = m
    print(f"{name}: train acc={results[name][0]:.4f}, dev acc={results[name][1]:.4f} ({time.time()-t:.1f}s)")

# Soft-voting ensemble of probability outputs
classes = fitted["hgb"].classes_
def proba(name, Xt, Xs):
    return fitted[name].predict_proba(Xs if name == "lr" else Xt)
ens_names = ["hgb", "hgb_shallow", "rf", "et"]
P_dev = np.mean([proba(n, X_dev, X_dev_s) for n in ens_names], axis=0)
P_train = np.mean([proba(n, X_train, X_train_s) for n in ens_names], axis=0)
pos_idx = list(classes).index("yes")

# Tune decision threshold on dev for accuracy (mild; check vs 0.5)
best_t, best_acc = 0.5, 0
for th in np.arange(0.3, 0.65, 0.01):
    pred = np.where(P_dev[:, pos_idx] >= th, "yes", "no")
    a = accuracy_score(y_dev, pred)
    if a > best_acc:
        best_acc, best_t = a, th
acc_05 = accuracy_score(y_dev, np.where(P_dev[:, pos_idx] >= 0.5, "yes", "no"))
print(f"\nEnsemble dev acc @0.5: {acc_05:.4f}; best threshold {best_t:.2f} -> {best_acc:.4f}")

# Choose final: ensemble vs best single; use threshold only if gain is meaningful
best_single = max(results, key=lambda k: results[k][1])
print("Best single:", best_single, results[best_single][1])
th_final = best_t if best_acc - acc_05 > 0.002 else 0.5
# Shrink threshold toward 0.5 to limit dev overfitting
th_final = 0.5 + 0.5 * (th_final - 0.5)
ens_dev_acc = accuracy_score(y_dev, np.where(P_dev[:, pos_idx] >= th_final, "yes", "no"))
print(f"Ensemble threshold used: {th_final:.3f}, dev acc: {ens_dev_acc:.4f}")

P_test = np.mean([proba(n, X_test, X_test_s) for n in ens_names], axis=0)
if ens_dev_acc >= results[best_single][1]:
    final = "ensemble"
    dev_pred = np.where(P_dev[:, pos_idx] >= th_final, "yes", "no")
    test_pred = np.where(P_test[:, pos_idx] >= th_final, "yes", "no")
    train_pred = np.where(P_train[:, pos_idx] >= th_final, "yes", "no")
else:
    final = best_single
    Xd, Xt_, Xtr = (X_dev_s, X_test_s, X_train_s) if final == "lr" else (X_dev, X_test, X_train)
    dev_pred, test_pred, train_pred = fitted[final].predict(Xd), fitted[final].predict(Xt_), fitted[final].predict(Xtr)

pd.DataFrame({"target": dev_pred}).to_csv(f"{out_dir}/dev_predictions.csv", index=False)
pd.DataFrame({"target": test_pred}).to_csv(f"{out_dir}/test_predictions.csv", index=False)

print(f"\nFinal model: {final}")
print(f"Train accuracy: {accuracy_score(y_train, train_pred):.4f}")
print(f"Dev accuracy: {accuracy_score(y_dev, dev_pred):.4f}")
print("Saved:", len(dev_pred), "dev preds,", len(test_pred), "test preds; label values:", np.unique(test_pred))
