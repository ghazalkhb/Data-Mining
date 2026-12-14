import os
import json
import numpy as np
import pandas as pd

base = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/100000/sela/seed101/datasets/bank_marketing"
train_path = f"{base}/split_train.csv"
dev_path = f"{base}/split_dev.csv"
test_path = f"{base}/split_test_wo_target.csv"
info_path = f"{base}/dataset_info.json"
out_dir = "/Users/ghazal/Desktop/Data Minig/Sara/feedback_only_work/Data-Mining-final/runs/bank_marketing_full_v1/100000/sela/seed101/workspace/bank_marketing"
os.makedirs(out_dir, exist_ok=True)

train = pd.read_csv(train_path)
dev = pd.read_csv(dev_path)
test = pd.read_csv(test_path)
with open(info_path) as f:
    info = json.load(f)

print("Dataset info:")
print(json.dumps(info, indent=2)[:3000])

print("\nShapes:", "train", train.shape, "dev", dev.shape, "test", test.shape)
print("\nColumns match (train vs test, excluding y):",
      list(train.drop(columns=['y']).columns) == list(test.columns))
print("\nDtypes:\n", train.dtypes)

print("\nMissing values (train):\n", train.isnull().sum()[train.isnull().sum() > 0])
print("Missing values (dev):", dev.isnull().sum().sum(), " (test):", test.isnull().sum().sum())

print("\nTarget distribution (train):\n", train['y'].value_counts())
print(train['y'].value_counts(normalize=True).round(4))
print("\nTarget distribution (dev):\n", dev['y'].value_counts(normalize=True).round(4))

num_cols = train.drop(columns=['y']).select_dtypes(include=np.number).columns.tolist()
cat_cols = train.drop(columns=['y']).select_dtypes(exclude=np.number).columns.tolist()
print("\nNumeric columns:", num_cols)
print("Categorical columns:", cat_cols)

print("\nNumeric summary:\n", train[num_cols].describe().T)

print("\nCategorical summaries:")
for c in cat_cols:
    vc = train[c].value_counts()
    print(f"\n{c} (nunique={train[c].nunique()}):")
    print(vc.to_string())
    if 'unknown' in vc.index:
        print(f"  -> 'unknown' share: {vc['unknown']/len(train):.4f}")

print("\nUnknown counts per categorical col (train):")
print({c: int((train[c] == 'unknown').sum()) for c in cat_cols})

# Leakage-prone columns
if 'duration' in train.columns:
    print("\n'duration' is only known after the call; it is leakage-prone for realistic prediction.")
    print(train.groupby('y')['duration'].describe())
if 'pdays' in train.columns:
    print("\npdays == 999 share:", (train['pdays'] == 999).mean().round(4))
    print("pdays value counts (top):\n", train['pdays'].value_counts().head())

# Correlation of numeric features with binary target
y_bin = (train['y'].astype(str).str.lower().isin(['yes', '1', 'true'])).astype(int)
print("\nCorrelation of numeric features with target:")
print(train[num_cols].corrwith(y_bin).sort_values(ascending=False).round(4))


# ---- next task ----

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

TARGET = 'y'

def preprocess(train_df, dev_df, test_df, target=TARGET, smooth=20, n_splits=5, seed=42):
    tr, dv, te = train_df.copy(), dev_df.copy(), test_df.copy()
    y_tr = tr[target].copy()
    y_dv = dev_df[target].copy() if target in dv.columns else None
    tr = tr.drop(columns=[target])
    if target in dv.columns:
        dv = dv.drop(columns=[target])
    y_tr_bin = (y_tr.astype(str).str.lower() == 'yes').astype(int).values

    edu_map = {'illiterate': 0, 'basic.4y': 1, 'basic.6y': 2, 'basic.9y': 3, 'high.school': 4,
               'professional.course': 5, 'university.degree': 6, 'unknown': -1}
    month_map = {m: i for i, m in enumerate(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'], 1)}
    dow_map = {'mon': 1, 'tue': 2, 'wed': 3, 'thu': 4, 'fri': 5}
    yn_map = {'no': 0, 'yes': 1, 'unknown': -1}
    pout_map = {'failure': 0, 'nonexistent': 1, 'success': 2}
    contact_map = {'telephone': 0, 'cellular': 1}

    def deterministic(df):
        df['n_unknown'] = (df[['job','marital','education','default','housing','loan']] == 'unknown').sum(axis=1)
        df['education'] = df['education'].map(edu_map).fillna(-1)
        df['month'] = df['month'].map(month_map).fillna(0)
        df['day_of_week'] = df['day_of_week'].map(dow_map).fillna(0)
        for c in ['default', 'housing', 'loan']:
            df[c] = df[c].map(yn_map).fillna(-1)
        df['poutcome'] = df['poutcome'].map(pout_map).fillna(1)
        df['contact'] = df['contact'].map(contact_map).fillna(0)
        # engineered features
        df['pdays_contacted'] = (df['pdays'] != 999).astype(int)
        df['pdays_clean'] = df['pdays'].where(df['pdays'] != 999, 0)
        df['prev_contacted'] = (df['previous'] > 0).astype(int)
        df['log_campaign'] = np.log1p(df['campaign'])
        df['age_bin'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 200], labels=False).astype(int)
        df['is_senior_or_young'] = ((df['age'] < 25) | (df['age'] > 60)).astype(int)
        df['econ_idx'] = df['euribor3m'] * df['nr.employed'] / 1e4
        df['rate_x_emp'] = df['emp.var.rate'] * df['cons.conf.idx']
        return df

    tr, dv, te = deterministic(tr), deterministic(dv), deterministic(te)

    # Smoothed target encoding for job / marital (OOF on train, full-train mapping for dev/test)
    prior = y_tr_bin.mean()
    def fit_map(col_vals, y):
        s = pd.DataFrame({'c': col_vals.values, 'y': y}).groupby('c')['y'].agg(['sum', 'count'])
        return (s['sum'] + smooth * prior) / (s['count'] + smooth)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for c in ['job', 'marital']:
        oof = np.full(len(tr), prior, dtype=float)
        for a, b in kf.split(tr):
            m = fit_map(tr[c].iloc[a], y_tr_bin[a])
            oof[b] = tr[c].iloc[b].map(m).fillna(prior).values
        full_map = fit_map(tr[c], y_tr_bin)
        dv[c + '_te'] = dv[c].map(full_map).fillna(prior)
        te[c + '_te'] = te[c].map(full_map).fillna(prior)
        tr[c + '_te'] = oof
        # frequency encoding too (label-free)
        freq = tr[c].value_counts(normalize=True)
        for d in (tr, dv, te):
            d[c + '_freq'] = d[c].map(freq).fillna(0)
        for d in (tr, dv, te):
            d.drop(columns=[c], inplace=True)

    # Missing data: fill numerics with train median
    med = tr.median(numeric_only=True)
    tr, dv, te = tr.fillna(med), dv.fillna(med), te.fillna(med)

    # Scale continuous columns only (fit on train)
    scale_cols = ['age', 'campaign', 'pdays_clean', 'previous', 'emp.var.rate', 'cons.price.idx',
                  'cons.conf.idx', 'euribor3m', 'nr.employed', 'log_campaign', 'econ_idx', 'rate_x_emp']
    scaler = StandardScaler().fit(tr[scale_cols])
    for d in (tr, dv, te):
        d[scale_cols] = scaler.transform(d[scale_cols])

    te = te[tr.columns]; dv = dv[tr.columns]
    return tr, dv, te, y_tr, y_dv

X_train, X_dev, X_test, y_train, y_dev = preprocess(train, dev, test)
print("Shapes:", X_train.shape, X_dev.shape, X_test.shape)
print("Columns:", X_train.columns.tolist())
print("Any NaN:", X_train.isnull().any().any(), X_dev.isnull().any().any(), X_test.isnull().any().any())
print("Dtypes non-numeric:", [c for c in X_train.columns if not np.issubdtype(X_train[c].dtype, np.number)])
print("Target unchanged:", y_train.value_counts().to_dict(), y_dev.value_counts().to_dict())
print(X_train.head(3).T)


# ---- next task ----

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from itertools import product
import warnings
warnings.filterwarnings("ignore")

# ---------- 1. Multicollinearity analysis (train only, raw values) ----------
macro = ['emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
M = train[macro].astype(float)
print("Correlation matrix (train):\n", M.corr().round(3))

def vif_table(df):
    out = {}
    for c in df.columns:
        others = df.drop(columns=[c])
        r2 = LinearRegression().fit(others, df[c]).score(others, df[c])
        out[c] = 1.0 / (1.0 - r2) if r2 < 1 else np.inf
    return pd.Series(out)

print("\nVIF (train):\n", vif_table(M).round(2))
corr = M.corr().abs()
print("\nPairs with |corr| > 0.9:",
      [(a, b, round(corr.loc[a, b], 3)) for i, a in enumerate(macro) for b in macro[i+1:] if corr.loc[a, b] > 0.9])
M2 = train[['cons.price.idx', 'cons.conf.idx', 'euribor3m']].astype(float)
print("\nVIF after dropping emp.var.rate & nr.employed:\n", vif_table(M2).round(2))

# ---------- 2. Feature variants (fit on train only) ----------
derived_macro = ['econ_idx', 'rate_x_emp']   # built from the redundant columns
red = ['emp.var.rate', 'nr.employed']
pca_cols = ['emp.var.rate', 'euribor3m', 'nr.employed']
pca = PCA(n_components=1, random_state=0).fit(X_train[pca_cols])  # columns already standardized with train stats
print("\nPCA PC1 explained variance ratio (train):", pca.explained_variance_ratio_.round(4))

def make_variant(X, variant):
    X = X.copy().drop(columns=['pdays'])  # raw 999-coded; pdays_clean/pdays_contacted retained
    if variant == 'full':
        return X
    if variant == 'drop':
        return X.drop(columns=red + derived_macro)
    if variant == 'pca':
        X['macro_pc1'] = pca.transform(X[pca_cols]).ravel()
        return X.drop(columns=pca_cols + derived_macro)

def make_linear(X):
    X = X.copy()
    for m in range(1, 13):
        X[f'month_{m}'] = (X['month'] == m).astype(int)
    for p in (0, 1, 2):
        X[f'pout_{p}'] = (X['poutcome'] == p).astype(int)
    return X

y_tr = (y_train == 'yes').astype(int).values
y_dv = (y_dev == 'yes').astype(int).values

variants = {v: tuple(make_variant(X, v) for X in (X_train, X_dev, X_test)) for v in ['full', 'drop', 'pca']}
lin_variants = {}
for v, (a, b, c) in variants.items():
    a, b, c = make_linear(a), make_linear(b), make_linear(c)
    sc_cols = [col for col in a.columns if a[col].nunique() > 2]
    sc = StandardScaler().fit(a[sc_cols])          # fit on train only
    for d in (a, b, c):
        d[sc_cols] = sc.transform(d[sc_cols])
    lin_variants[v] = (a, b, c)

# ---------- 3. Model tuning on dev ----------
results = []
def record(name, variant, params, model, Xa, Xb):
    model.fit(Xa, y_tr)
    tr_acc = accuracy_score(y_tr, model.predict(Xa))
    dv_acc = accuracy_score(y_dv, model.predict(Xb))
    results.append(dict(model=name, variant=variant, params=params,
                        train_acc=tr_acc, dev_acc=dv_acc, fitted=model))

for v in ['full', 'drop', 'pca']:
    Xa, Xb, _ = lin_variants[v]
    for pen, C in product(['l1', 'l2'], [0.01, 0.03, 0.1, 0.3, 1, 10]):
        record('LogReg', v, dict(penalty=pen, C=C),
               LogisticRegression(penalty=pen, C=C, solver='liblinear', max_iter=1000), Xa, Xb)

    Xa, Xb, _ = variants[v]
    for ne, lr, md in product([150, 300], [0.03, 0.08], [2, 3, 4]):
        record('GradBoost', v, dict(n_estimators=ne, learning_rate=lr, max_depth=md),
               GradientBoostingClassifier(n_estimators=ne, learning_rate=lr, max_depth=md,
                                          subsample=0.8, random_state=0), Xa, Xb)
    for md, msl in product([6, 10, None], [3, 8]):
        record('RandForest', v, dict(max_depth=md, min_samples_leaf=msl),
               RandomForestClassifier(n_estimators=400, max_depth=md, min_samples_leaf=msl,
                                      n_jobs=-1, random_state=0), Xa, Xb)
    for lr, ml, l2 in product([0.03, 0.06], [8, 15, 31], [0.0, 1.0]):
        record('HistGB', v, dict(learning_rate=lr, max_leaf_nodes=ml, l2_regularization=l2),
               HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=ml, l2_regularization=l2,
                                              max_iter=250, random_state=0), Xa, Xb)

res_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'fitted'} for r in results])
best_per = res_df.loc[res_df.groupby(['model', 'variant'])['dev_acc'].idxmax()]
print("\nBest config per model x macro-variant (by dev accuracy):")
print(best_per[['model', 'variant', 'train_acc', 'dev_acc', 'params']]
      .sort_values('dev_acc', ascending=False).to_string(index=False))

# ---------- 4. Select the final model ----------
best_idx = int(res_df['dev_acc'].idxmax())
best = results[best_idx]
print(f"\nSelected: {best['model']} | macro variant = {best['variant']} | params = {best['params']}")
vtype = {'full': 'all five macro features kept',
         'drop': 'emp.var.rate & nr.employed (and their derived interactions) dropped',
         'pca': 'euribor3m/emp.var.rate/nr.employed collapsed into one PCA component'}[best['variant']]
print("Macro handling:", vtype)
if best['model'] == 'LogReg':
    print("Why: a linear model is sensitive to collinearity (VIFs are very high for euribor3m, emp.var.rate, "
          "nr.employed), so removing/combining the redundant macro columns stabilizes coefficients.")
else:
    print("Why: tree ensembles split on one of the near-duplicate macro columns and are largely insensitive "
          "to collinearity (only predictions matter, not coefficients); " +
          ("so keeping the columns costs little." if best['variant'] == 'full'
           else "removing the redundant ones reduces noise and gives equal/better dev accuracy."))

# ---------- 5. Final evaluation & saving ----------
final = best['fitted']
if best['model'] == 'LogReg':
    Xa, Xb, Xc = lin_variants[best['variant']]
else:
    Xa, Xb, Xc = variants[best['variant']]

tr_pred = final.predict(Xa)
dv_pred = final.predict(Xb)
te_pred = final.predict(Xc)

print(f"\nFinal model train accuracy: {accuracy_score(y_tr, tr_pred):.4f}")
print(f"Final model dev accuracy:   {accuracy_score(y_dv, dv_pred):.4f}")

label_map = {1: 'yes', 0: 'no'}
dev_out = pd.DataFrame({'target': pd.Series(dv_pred).map(label_map).values})
test_out = pd.DataFrame({'target': pd.Series(te_pred).map(label_map).values})
dev_out.to_csv(os.path.join(out_dir, 'dev_predictions.csv'), index=False)
test_out.to_csv(os.path.join(out_dir, 'test_predictions.csv'), index=False)
print("Saved:", os.path.join(out_dir, 'dev_predictions.csv'), dev_out.shape,
      "|", os.path.join(out_dir, 'test_predictions.csv'), test_out.shape)
print("Prediction label values:", sorted(test_out['target'].unique()))
