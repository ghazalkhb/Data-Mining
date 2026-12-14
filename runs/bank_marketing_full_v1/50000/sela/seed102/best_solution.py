import os
import json
import numpy as np
import pandas as pd

base = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/50000/sela/seed102/datasets/bank_marketing"
out_dir = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/50000/sela/seed102/workspace/bank_marketing"
os.makedirs(out_dir, exist_ok=True)

train = pd.read_csv(f"{base}/split_train.csv")
dev = pd.read_csv(f"{base}/split_dev.csv")
test = pd.read_csv(f"{base}/split_test_wo_target.csv")

with open(f"{base}/dataset_info.json") as f:
    info = json.load(f)
print("Dataset info:")
print(json.dumps(info, indent=2)[:3000])

print("\nShapes: train", train.shape, "dev", dev.shape, "test", test.shape)
print("\nColumns match (train vs test, excluding y):", [c for c in train.columns if c != 'y'] == list(test.columns))
print("\nDtypes:\n", train.dtypes)
print("\nHead:\n", train.head())

print("\nMissing values (train/dev/test):")
print(pd.concat([train.isnull().sum(), dev.isnull().sum(), test.isnull().sum()], axis=1, keys=['train', 'dev', 'test']))

target = 'y'
print("\nTarget distribution (train):\n", train[target].value_counts(dropna=False))
print("\nTarget distribution (train, normalized):\n", train[target].value_counts(normalize=True))
print("\nTarget distribution (dev, normalized):\n", dev[target].value_counts(normalize=True))

cat_cols = train.drop(columns=[target]).select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = train.drop(columns=[target]).select_dtypes(include=[np.number]).columns.tolist()
print("\nCategorical columns:", cat_cols)
print("Numerical columns:", num_cols)

print("\n'unknown' counts per categorical column (train):")
for c in cat_cols:
    n_unk = (train[c] == 'unknown').sum()
    print(f"  {c}: nunique={train[c].nunique()}, unknown={n_unk} ({n_unk/len(train):.2%})")

# Target-rate by category
y_bin = train[target].astype(str).str.lower().isin(['yes', '1', 'true']).astype(int)
print("\nPositive rate by category:")
for c in cat_cols:
    print(f"\n-- {c}")
    print(y_bin.groupby(train[c]).agg(['mean', 'count']).sort_values('mean', ascending=False).round(3))

print("\nNumeric describe:\n", train[num_cols].describe().T)
print("\nNumeric means by target:\n", train[num_cols].groupby(train[target]).mean().T)
print("\nCorrelation of numeric features with binary target:")
print(train[num_cols].corrwith(y_bin).sort_values(ascending=False))

if 'pdays' in train.columns:
    print("\npdays == -1 / 999 share:", (train['pdays'] == -1).mean(), (train['pdays'] == 999).mean())
if 'duration' in train.columns:
    print("Note: 'duration' is only known after the call; check dataset_info for guidance.")


# ---- next task ----

from sklearn.preprocessing import StandardScaler

target = 'y'

# Target label mapping (kept so predictions can be returned in the original format)
classes = sorted(train[target].unique())
pos_label = 'yes' if 'yes' in classes else classes[-1]
neg_label = [c for c in classes if c != pos_label][0]
label_map = {neg_label: 0, pos_label: 1}
inv_label_map = {v: k for k, v in label_map.items()}

edu_order = {'illiterate': 0, 'basic.4y': 1, 'basic.6y': 2, 'basic.9y': 3, 'high.school': 4,
             'professional.course': 5, 'university.degree': 6, 'unknown': np.nan}
month_map = {m: i for i, m in enumerate(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'], 1)}
dow_map = {d: i for i, d in enumerate(['mon','tue','wed','thu','fri'], 1)}
age_edges = [0, 25, 35, 45, 55, 65, 120]
age_labels = ['<=25', '26-35', '36-45', '46-55', '56-65', '65+']


def _engineer(df, edu_fill):
    """Row-wise (non-fitted) feature creation. Operates on a copy; no target used."""
    df = df.copy()
    cat_base = ['job', 'marital', 'education', 'default', 'housing', 'loan']
    # 'unknown' handling: flags + count (unknown also retained as its own category for one-hot)
    for c in ['job', 'marital', 'education', 'default', 'housing', 'loan']:
        df[f'{c}_unk'] = (df[c] == 'unknown').astype(int)
    df['n_unknown'] = df[[f'{c}_unk' for c in cat_base]].sum(axis=1)

    # Ordinal education (unknown filled with train median)
    df['education_ord'] = df['education'].map(edu_order).fillna(edu_fill)

    # Previous contact features
    df['prev_contacted'] = (df['pdays'] != 999).astype(int)
    df['pdays_clean'] = np.where(df['pdays'] == 999, -1, df['pdays'])
    df['prev_any'] = (df['previous'] > 0).astype(int)
    df['poutcome_success'] = (df['poutcome'] == 'success').astype(int)

    # Campaign
    df['campaign_log'] = np.log1p(df['campaign'])
    df['campaign_capped'] = df['campaign'].clip(upper=10)

    # Age bins (fixed edges, no label info)
    df['age_bin'] = pd.cut(df['age'], bins=age_edges, labels=age_labels).astype(str)
    df['age_sq'] = df['age'] ** 2

    # Time features
    df['month_num'] = df['month'].map(month_map)
    df['dow_num'] = df['day_of_week'].map(dow_map)
    df['month_sin'] = np.sin(2 * np.pi * df['month_num'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month_num'] / 12)

    # Contact / loan flags
    df['contact_cell'] = (df['contact'] == 'cellular').astype(int)
    df['has_loan_any'] = ((df['housing'] == 'yes') | (df['loan'] == 'yes')).astype(int)

    # Economic interactions
    df['euribor_x_emp'] = df['euribor3m'] * df['emp.var.rate']
    df['conf_minus_price'] = df['cons.conf.idx'] - df['cons.price.idx']
    return df


def preprocess_all(train_df, dev_df, test_df, target='y'):
    # Separate target first so it never enters transformations
    y_tr = train_df[target].map(label_map).values
    y_dv = dev_df[target].map(label_map).values
    tr = train_df.drop(columns=[target]).copy()
    dv = dev_df.drop(columns=[target]).copy()
    te = test_df.copy()

    # Statistic fit on train only
    edu_fill = pd.Series(tr['education'].map(edu_order)).median()

    tr, dv, te = [_engineer(d, edu_fill) for d in (tr, dv, te)]

    # One-hot for categoricals: categories learned from train only
    ohe_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan',
                'contact', 'month', 'day_of_week', 'poutcome', 'age_bin']
    tr_oh = pd.get_dummies(tr[ohe_cols], prefix=ohe_cols, dtype=int)
    ohe_columns = tr_oh.columns
    dv_oh = pd.get_dummies(dv[ohe_cols], prefix=ohe_cols, dtype=int).reindex(columns=ohe_columns, fill_value=0)
    te_oh = pd.get_dummies(te[ohe_cols], prefix=ohe_cols, dtype=int).reindex(columns=ohe_columns, fill_value=0)

    num_feats = [c for c in tr.columns if c not in ohe_cols]
    X_tr = pd.concat([tr[num_feats], tr_oh], axis=1)
    X_dv = pd.concat([dv[num_feats], dv_oh], axis=1)
    X_te = pd.concat([te[num_feats], te_oh], axis=1)

    # Scaled version (scaler fit on train features only) for linear models
    cont_cols = ['age', 'campaign', 'pdays_clean', 'previous', 'emp.var.rate', 'cons.price.idx',
                 'cons.conf.idx', 'euribor3m', 'nr.employed', 'education_ord', 'campaign_log',
                 'campaign_capped', 'age_sq', 'month_num', 'dow_num', 'euribor_x_emp',
                 'conf_minus_price', 'n_unknown']
    scaler = StandardScaler().fit(X_tr[cont_cols])
    X_tr_s, X_dv_s, X_te_s = X_tr.copy(), X_dv.copy(), X_te.copy()
    for Xs in (X_tr_s, X_dv_s, X_te_s):
        Xs[cont_cols] = scaler.transform(Xs[cont_cols])

    return (X_tr, y_tr, X_dv, y_dv, X_te), (X_tr_s, X_dv_s, X_te_s)


(X_train, y_train, X_dev, y_dev, X_test), (X_train_s, X_dev_s, X_test_s) = preprocess_all(train, dev, test, target)

print("Label mapping:", label_map)
print("Shapes:", X_train.shape, X_dev.shape, X_test.shape)
print("Columns aligned:", list(X_train.columns) == list(X_dev.columns) == list(X_test.columns))
print("Target in features:", target in X_train.columns)
print("Remaining NaNs (train/dev/test):", X_train.isnull().sum().sum(), X_dev.isnull().sum().sum(), X_test.isnull().sum().sum())
print("Train positive rate:", y_train.mean().round(4), "| Dev positive rate:", y_dev.mean().round(4))
print("New engineered feature sample:\n", X_train[['prev_contacted', 'pdays_clean', 'n_unknown', 'education_ord',
                                                  'campaign_log', 'month_num', 'euribor_x_emp']].head())


# ---- next task ----

import time
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

# Candidate models, tuned using the dev set (target never used in features)
candidates = {}

hgb_grid = [
    dict(learning_rate=lr, max_leaf_nodes=ml, min_samples_leaf=msl, l2_regularization=l2, max_iter=mi)
    for lr, ml, msl, l2, mi in [
        (0.05, 15, 40, 1.0, 200),
        (0.05, 31, 40, 1.0, 150),
        (0.03, 15, 60, 1.0, 300),
        (0.03, 8, 40, 0.5, 400),
        (0.1, 8, 50, 1.0, 100),
        (0.05, 8, 30, 1.0, 250),
    ]
]
t0 = time.time()
for i, p in enumerate(hgb_grid):
    m = HistGradientBoostingClassifier(random_state=42, early_stopping=False, **p).fit(X_train, y_train)
    candidates[f'hgb_{i}'] = (m, accuracy_score(y_dev, m.predict(X_dev)), accuracy_score(y_train, m.predict(X_train)))

gb_grid = [
    dict(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, min_samples_leaf=20),
    dict(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, min_samples_leaf=30),
]
for i, p in enumerate(gb_grid):
    m = GradientBoostingClassifier(random_state=42, **p).fit(X_train, y_train)
    candidates[f'gb_{i}'] = (m, accuracy_score(y_dev, m.predict(X_dev)), accuracy_score(y_train, m.predict(X_train)))

rf_grid = [
    dict(n_estimators=400, max_depth=12, min_samples_leaf=3, max_features='sqrt'),
    dict(n_estimators=400, max_depth=None, min_samples_leaf=5, max_features=0.3),
]
for i, p in enumerate(rf_grid):
    m = RandomForestClassifier(random_state=42, n_jobs=-1, **p).fit(X_train, y_train)
    candidates[f'rf_{i}'] = (m, accuracy_score(y_dev, m.predict(X_dev)), accuracy_score(y_train, m.predict(X_train)))

print(f"Tuning time: {time.time()-t0:.1f}s")
for k, (m, dv_acc, tr_acc) in candidates.items():
    print(f"{k}: train={tr_acc:.4f} dev={dv_acc:.4f}")

best_name = max(candidates, key=lambda k: candidates[k][1])
best_model = candidates[best_name][0]
print("\nBest model:", best_name)

# Final predictions
pred_train = best_model.predict(X_train)
pred_dev = best_model.predict(X_dev)
pred_test = best_model.predict(X_test)

print(f"Train accuracy: {accuracy_score(y_train, pred_train):.4f}")
print(f"Dev accuracy:   {accuracy_score(y_dev, pred_dev):.4f}")

pd.DataFrame({'target': [inv_label_map[i] for i in pred_dev]}).to_csv(f"{out_dir}/dev_predictions.csv", index=False)
pd.DataFrame({'target': [inv_label_map[i] for i in pred_test]}).to_csv(f"{out_dir}/test_predictions.csv", index=False)
print("Saved predictions to", out_dir)
print(pd.read_csv(f"{out_dir}/test_predictions.csv")['target'].value_counts())
