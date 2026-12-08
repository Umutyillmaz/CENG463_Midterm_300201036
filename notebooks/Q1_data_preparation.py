# %% [markdown]
# # Q1 – Data Preparation, Leakage and Experimental Design
# Dataset: UCI Adult (Census Income), target = income >50K (binary).
# All randomness uses `SEED = 42` from `src/common.py`.

# %%
import sys, time, platform
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from src.common import *

print("python", platform.python_version(), "| sklearn", sklearn.__version__,
      "| pandas", pd.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## (a) Dataset description and audit

# %%
raw = load_adult_raw()
print("raw shape:", raw.shape)
print(raw["income"].value_counts(), "\n", raw["income"].value_counts(normalize=True).round(4))

# %%
# Column-level audit table
rows = []
for c in raw.columns:
    s = raw[c]
    num = pd.api.types.is_numeric_dtype(s)
    rows.append({
        "column": c,
        "type": "numeric" if num else "categorical",
        "n_missing": int(s.isna().sum()),
        "pct_missing": round(100 * s.isna().mean(), 2),
        "n_unique": int(s.nunique()),
        "min": s.min() if num else "",
        "max": s.max() if num else "",
        "rarest_category (count)": "" if num else f"{s.value_counts().idxmin()} ({s.value_counts().min()})",
    })
audit = pd.DataFrame(rows).set_index("column")
notes = {
    "fnlwgt": "census sampling weight, not a personal attribute -> dropped",
    "education": "1:1 redundant with education_num -> dropped",
    "capital_gain": "value 99999 is a top-code (sentinel)",
    "hours_per_week": "value 99 likely a top-code",
    "native_country": "highly skewed; singleton category",
    "workclass": "'?' encoded missing",
    "occupation": "'?' encoded missing",
    "race": "sensitive attribute (fairness concern)",
    "sex": "sensitive attribute (fairness concern)",
    "income": "TARGET",
}
audit["note"] = pd.Series(notes)
audit = audit.fillna("")
save_table(audit, "q1_audit_table")
audit

# %%
n_dup = raw.duplicated().sum()
n_dup_nofw = raw.drop(columns="fnlwgt").duplicated().sum()
print(f"exact duplicate rows: {n_dup}")
print(f"duplicates if fnlwgt ignored: {n_dup_nofw} (different people with identical attributes, kept)")
print("capital_gain == 99999:", (raw.capital_gain == 99999).sum())
print("hours_per_week == 99:", (raw.hours_per_week == 99).sum())
print("education <-> education_num one-to-one:",
      (pd.crosstab(raw.education, raw.education_num) > 0).sum(axis=1).max() == 1)
print("rows with any missing:", raw.isna().any(axis=1).sum())
# Missingness vs target: is missingness informative?
miss_tab = raw.assign(occ_missing=raw.occupation.isna()).groupby("occ_missing")["income"] \
    .apply(lambda s: (s == ">50K").mean()).rename("P(>50K)")
print(miss_tab)
save_table(miss_tab.to_frame(), "q1_missingness_vs_target")

# %%
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, c in zip(axes.ravel(), ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss"]):
    for lab, g in raw.groupby("income"):
        ax.hist(g[c], bins=40, alpha=0.6, label=lab, log=c.startswith("capital"))
    ax.set_title(c)
axes[0, 0].legend()
raw["income"].value_counts().plot.bar(ax=axes[1, 2], color=["tab:blue", "tab:orange"])
axes[1, 2].set_title("class distribution")
plt.tight_layout(); plt.savefig(FIG / "q1_feature_distributions.png", dpi=150); plt.close()

# %%
X, y = load_adult()
print("after cleaning:", X.shape, "positive rate:", round(y.mean(), 4))

# %% [markdown]
# ## (b) Partitions: stratified vs ordinary random sampling
# Design: 60% train / 20% validation / 20% test, stratified on the target.
# Hyperparameters are tuned with 5-fold stratified CV on train and/or on validation;
# the test split is not touched until Q5(e).

# %%
idx_tr, idx_va, idx_te = adult_split(X, y)
p = y.mean()
part = pd.DataFrame({
    "n": [len(idx_tr), len(idx_va), len(idx_te), len(y)],
    "n_pos": [y.iloc[i].sum() for i in (idx_tr, idx_va, idx_te)] + [y.sum()],
    "pos_rate": [y.iloc[i].mean() for i in (idx_tr, idx_va, idx_te)] + [p],
}, index=["train", "validation", "test", "total"])
save_table(part, "q1_partition_sizes")
part

# %%
# Quantify class-proportion deviation over many seeds, at several dataset sizes.
# Small sizes show where plain random sampling becomes unreliable.
def deviation(n_sub, stratify, reps=200):
    rng = np.random.RandomState(SEED)
    devs = []
    for r in range(reps):
        sub = rng.choice(len(y), n_sub, replace=False) if n_sub < len(y) else np.arange(len(y))
        ys = y.iloc[sub]
        _, te = train_test_split(np.arange(n_sub), test_size=0.2, random_state=r,
                                 stratify=ys if stratify else None)
        devs.append(abs(ys.iloc[te].mean() - ys.mean()))
    return np.array(devs)

res = []
for n_sub in [100, 500, 2000, len(y)]:
    for strat in [False, True]:
        d = deviation(n_sub, strat)
        res.append({"n": n_sub, "sampling": "stratified" if strat else "random",
                    "mean_abs_dev_pp": 100 * d.mean(), "max_abs_dev_pp": 100 * d.max(),
                    "p95_abs_dev_pp": 100 * np.percentile(d, 95)})
split_cmp = pd.DataFrame(res)
save_table(split_cmp, "q1_stratified_vs_random", index=False)
split_cmp

# %%
fig, ax = plt.subplots(figsize=(6, 4))
for s, g in split_cmp.groupby("sampling"):
    ax.plot(g["n"], g["p95_abs_dev_pp"], "o-", label=s)
ax.set_xscale("log"); ax.set_xlabel("dataset size (log)")
ax.set_ylabel("95th pct |test pos-rate − overall| (pp)")
ax.set_title("Class-proportion deviation of a 20% test split (200 seeds)")
ax.legend(); plt.tight_layout(); plt.savefig(FIG / "q1_stratified_vs_random.png", dpi=150); plt.close()

# %% [markdown]
# ## (c) Leakage-safe preprocessing pipeline
# `make_preprocessor()` (see `src/common.py`): numeric → median imputation → StandardScaler;
# categorical → most-frequent imputation → one-hot (`handle_unknown="infrequent_if_exist"`,
# `min_frequency=10`). It is always placed *inside* a `Pipeline`, so it is fitted only on
# the training data or the training fold during CV.

# %%
X_tr, X_va, X_te, y_tr, y_va, y_te = get_adult_splits()
pre = make_preprocessor()
pre.fit(X_tr)                             # fit on TRAIN only
Z_va = pre.transform(X_va)                # validation transformed with train statistics
print("encoded dimension:", Z_va.shape[1])
print("imputer medians (learned on train):",
      dict(zip(ADULT_NUM, pre.named_transformers_["num"]["impute"].statistics_)))
# Unknown / rare category handling
oh = pre.named_transformers_["cat"]["onehot"]
print("infrequent categories merged per column:",
      {c: list(v) if v is not None else [] for c, v in zip(ADULT_CAT, oh.infrequent_categories_)})
demo = X_va.iloc[[0]].copy(); demo["native_country"] = "Atlantis"
print("unseen category 'Atlantis' transforms without error:", pre.transform(demo).shape)

# %%
# Which transformations matter for which model family (used later in Q2/Q4)
fam = pd.DataFrame({
    "imputation": ["required", "required", "required", "optional (sklearn>=1.4 trees/RF accept NaN; imputed here for one uniform pipeline)"],
    "scaling": ["needed (regularisation penalty, solver)", "not needed (Gaussian) / n.a. (Categorical/Bernoulli)",
                "essential (distance-based)", "not needed (split thresholds are scale-invariant)"],
    "one-hot": ["needed", "depends on variant", "needed", "needed in sklearn (ordinal also works for trees)"],
}, index=["Logistic Regression", "Naive Bayes", "k-NN", "Decision tree / ensembles"])
save_table(fam, "q1_transformations_by_model")
fam

# %% [markdown]
# ## (d) Controlled leakage demonstration
# **INVALID procedures are labelled explicitly and used ONLY to demonstrate the problem.**
# All experiments use 5-fold stratified CV on the training split only.
#
# * Demo A – preprocessing (imputation+scaling+encoding) fitted on all training rows before CV.
# * Demo B – supervised feature selection fitted on all rows before CV, on data where
#   500 pure-noise features are appended to the real features.
# * Demo C – same as B but with ONLY noise features (true signal = 0, so honest AUC ≈ 0.5).

# %%
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
lr = lambda: LogisticRegression(max_iter=2000)

# Demo A
valid_A = Pipeline([("pre", make_preprocessor()), ("clf", lr())])
sA_valid = cross_val_score(valid_A, X_tr, y_tr, cv=cv, scoring="roc_auc")
Z_all = make_preprocessor().fit_transform(X_tr)          # INVALID: fitted on all training rows
sA_invalid = cross_val_score(lr(), Z_all, y_tr, cv=cv, scoring="roc_auc")

# Demo B / C (subsample to 1,000 rows: high-dimensional, few samples = where leakage bites hardest)
rng = np.random.RandomState(SEED)
sub = rng.choice(len(y_tr), 1000, replace=False)
Zs = make_preprocessor(dense=True).fit_transform(X_tr.iloc[sub])
ys = y_tr.iloc[sub].values
noise = rng.normal(size=(1000, 500))
results = {}
for name, M in [("B_real+noise", np.hstack([Zs, noise])), ("C_noise_only", noise)]:
    k = 10
    valid = Pipeline([("sel", SelectKBest(f_classif, k=k)), ("clf", lr())])
    s_valid = cross_val_score(valid, M, ys, cv=cv, scoring="roc_auc")
    sel_all = SelectKBest(f_classif, k=k).fit(M, ys)            # INVALID: sees every label
    s_invalid = cross_val_score(lr(), sel_all.transform(M), ys, cv=cv, scoring="roc_auc")
    results[name] = (s_valid, s_invalid)

leak = pd.DataFrame([
    {"demo": "A: global preprocessing", "procedure": "VALID (in-fold)", "auc_mean": sA_valid.mean(), "auc_std": sA_valid.std()},
    {"demo": "A: global preprocessing", "procedure": "INVALID (fit on all rows)", "auc_mean": sA_invalid.mean(), "auc_std": sA_invalid.std()},
] + [
    {"demo": f"{k}: SelectKBest k=10", "procedure": proc, "auc_mean": s.mean(), "auc_std": s.std()}
    for k, (sv, si) in results.items() for proc, s in [("VALID (in-fold)", sv), ("INVALID (fit on all rows)", si)]
])
save_table(leak, "q1_leakage_demo", index=False)
leak

# %%
fig, ax = plt.subplots(figsize=(7, 4))
lab = leak["demo"].str.split(":").str[0] + "\n" + leak["procedure"].str.split(" ").str[0]
ax.bar(range(len(leak)), leak["auc_mean"], yerr=leak["auc_std"],
       color=["tab:green" if p.startswith("VALID") else "tab:red" for p in leak["procedure"]])
ax.set_xticks(range(len(leak))); ax.set_xticklabels(lab, fontsize=8)
ax.axhline(0.5, ls="--", c="k", lw=0.8); ax.set_ylabel("5-fold CV ROC-AUC")
ax.set_title("Leakage demonstration (red = INVALID, for illustration only)")
plt.tight_layout(); plt.savefig(FIG / "q1_leakage_demo.png", dpi=150); plt.close()

# %% [markdown]
# ## (e) Experimental-protocol diagram

# %%
fig, ax = plt.subplots(figsize=(12, 5.5)); ax.axis("off")
def box(x, y, w, h, t, c):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="k")); ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=8.5)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->"))
box(0.0, 0.42, 0.13, 0.16, "Raw Adult\n48,842 rows", "#ddd")
box(0.17, 0.42, 0.15, 0.16, "Row-wise cleaning\n−52 duplicates\ndrop fnlwgt, education", "#ddd")
box(0.36, 0.42, 0.13, 0.16, "Stratified split\nseed=42", "#ffd")
box(0.53, 0.72, 0.15, 0.14, "Train 60%", "#cfe")
box(0.53, 0.43, 0.15, 0.14, "Validation 20%", "#cef")
box(0.53, 0.10, 0.15, 0.14, "Test 20%\n(locked)", "#fcc")
box(0.72, 0.72, 0.27, 0.14, "5-fold CV: Pipeline(preprocess→model)\nfit inside each training fold\n→ hyperparameter selection", "#cfe")
box(0.72, 0.43, 0.27, 0.14, "Validation: model comparison,\nerror analysis, robustness,\nbootstrap, multi-criteria selection", "#cef")
box(0.72, 0.10, 0.27, 0.14, "Single final evaluation of\nFROZEN candidates (Q5e)", "#fcc")
arr(0.13, 0.5, 0.17, 0.5); arr(0.32, 0.5, 0.36, 0.5)
for yy in (0.79, 0.5, 0.17): arr(0.49, 0.5, 0.53, yy)
for yy in (0.79, 0.5, 0.17): arr(0.68, yy, 0.72, yy)
arr(0.855, 0.72, 0.855, 0.57); arr(0.855, 0.43, 0.855, 0.24)
ax.text(0.86, 0.31, "freeze hyperparameters\n& selection rule", fontsize=8)
plt.savefig(FIG / "q1_protocol_diagram.png", dpi=150, bbox_inches="tight"); plt.close()
print("done")
