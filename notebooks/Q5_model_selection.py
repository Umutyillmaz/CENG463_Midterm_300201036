# %% [markdown]
# # Q5 – Robustness, Statistical Comparison and Model Selection
# Candidates are the tuned pipelines saved by Q2 and Q4 (hyperparameters already frozen).
# Everything up to (d) uses TRAIN (CV) and VALIDATION only. The TEST split is opened once, in (e).

# %%
import sys, time, json, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score, average_precision_score,
                             confusion_matrix, classification_report)
from src.common import *

X_tr, X_va, X_te, y_tr, y_va, y_te = get_adult_splits()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
MODELS = ROOT / "results" / "models"
CANDS = {  # name -> saved pipeline (fitted on train with the CV-selected hyperparameters)
    "LogReg": "q2_LogReg.joblib",            # linear / probabilistic
    "kNN": "q2_kNN.joblib",                  # instance-based
    "DecisionTree": "q4_DecisionTree.joblib",
    "RandomForest": "q4_RandomForest.joblib",  # bagging ensemble
    "GradBoost": "q4_GradBoost.joblib",        # boosting ensemble
}
models = {n: joblib.load(MODELS / f) for n, f in CANDS.items()}
for n, m in models.items():
    print(n, {k: v for k, v in m[-1].get_params().items() if k in
              ("C", "class_weight", "n_neighbors", "weights", "max_depth", "min_samples_leaf", "criterion",
               "ccp_alpha", "n_estimators", "max_features", "learning_rate")})

# %% [markdown]
# ## (a) Cross-validation comparison (5 folds on train, same folds for every model)

# %%
cv_rows, fold_scores = {}, {}
for n, m in models.items():
    r = cross_validate(clone(m), X_tr, y_tr, cv=cv, scoring=["f1_macro", "accuracy", "roc_auc"], n_jobs=-1)
    fold_scores[n] = r["test_f1_macro"]
    cv_rows[n] = {"Macro-F1 mean": r["test_f1_macro"].mean(), "Macro-F1 std": r["test_f1_macro"].std(ddof=1),
                  "Accuracy mean": r["test_accuracy"].mean(), "Accuracy std": r["test_accuracy"].std(ddof=1),
                  "ROC-AUC mean": r["test_roc_auc"].mean(), "ROC-AUC std": r["test_roc_auc"].std(ddof=1)}
cv_tab = pd.DataFrame(cv_rows).T
save_table(cv_tab, "q5_cv_comparison")
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot(list(fold_scores.values()), tick_labels=list(fold_scores))
for i, s in enumerate(fold_scores.values(), 1):
    ax.scatter(np.full(5, i), s, s=12, c="k", zorder=3)
ax.set_ylabel("Macro-F1 per fold"); ax.set_title("5-fold CV on train (identical folds)")
plt.tight_layout(); plt.savefig(FIG / "q5_cv_folds.png", dpi=150); plt.close()
pd.DataFrame(fold_scores).to_csv(TAB / "q5_cv_fold_scores.csv")
cv_tab.round(4)

# %% [markdown]
# ## (b) Robustness: missing-feature rate (survey non-response) on validation
# Each cell of the validation feature matrix is independently set to missing with probability r.
# The SAME masks (3 repetitions, fixed seeds) are applied to every model. Models handle NaN
# through the imputers fitted on (clean) training data.
# Secondary scenario: additive Gaussian noise on numeric features (σ = s × train std).

# %%
severities = [0.0, 0.1, 0.25, 0.5]
REPS = 3
masks = {(r, k): np.random.RandomState(1000 + k).rand(*X_va.shape) < r for r in severities for k in range(REPS)}
def corrupt_missing(r, k):
    Xc = X_va.copy()
    return Xc.mask(masks[(r, k)])
noise_sev = [0.0, 0.25, 0.5, 1.0]
train_std = X_tr[ADULT_NUM].std()
def corrupt_noise(s, k):
    Xc = X_va.copy()
    e = np.random.RandomState(2000 + k).normal(size=(len(Xc), len(ADULT_NUM))) * train_std.values * s
    Xc[ADULT_NUM] = Xc[ADULT_NUM].values + e
    return Xc
rob = []
for scen, sevs, fn in [("missing rate", severities, corrupt_missing), ("numeric noise (σ/std)", noise_sev, corrupt_noise)]:
    for s in sevs:
        for k in range(REPS):
            Xc = fn(s, k)
            for n, m in models.items():
                rob.append({"scenario": scen, "severity": s, "rep": k, "model": n,
                            "Macro-F1": f1_score(y_va, m.predict(Xc), average="macro")})
rob = pd.DataFrame(rob)
rob_sum = rob.groupby(["scenario", "model", "severity"])["Macro-F1"].agg(["mean", "std"]).reset_index()
save_table(rob_sum, "q5_robustness", index=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, scen in zip(axes, ["missing rate", "numeric noise (σ/std)"]):
    for n, g in rob_sum[rob_sum.scenario == scen].groupby("model"):
        ax.errorbar(g.severity, g["mean"], yerr=g["std"], marker="o", capsize=3, label=n)
    ax.set_xlabel(scen); ax.set_ylabel("validation Macro-F1"); ax.set_title(f"Robustness: {scen}"); ax.grid(alpha=.3)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "q5_robustness.png", dpi=150); plt.close()
piv = rob_sum[rob_sum.scenario == "missing rate"].pivot(index="model", columns="severity", values="mean")
piv["drop 0→0.5"] = piv[0.0] - piv[0.5]
piv["mean over severities"] = piv[severities].mean(1)
save_table(piv, "q5_robustness_missing_pivot")
piv.round(4)

# %% [markdown]
# ## (c) Paired bootstrap CI for a difference in Macro-F1 (validation)
# Sampling unit: one validation example (row). Both models are scored on the SAME resampled
# rows in every replicate (paired). B = 2,000 resamples, percentile 95% interval.

# %%
B = 2000
val_pred = {n: m.predict(X_va) for n, m in models.items()}
yv = y_va.values
def paired_bootstrap(a, b, B=B, seed=SEED):
    rng = np.random.RandomState(seed); n = len(yv)
    diffs = np.empty(B)
    for i in range(B):
        idx = rng.randint(0, n, n)
        diffs[i] = f1_score(yv[idx], val_pred[a][idx], average="macro") - f1_score(yv[idx], val_pred[b][idx], average="macro")
    obs = f1_score(yv, val_pred[a], average="macro") - f1_score(yv, val_pred[b], average="macro")
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"A": a, "B": b, "observed diff (A−B)": obs, "CI low": lo, "CI high": hi,
            "P(diff≤0) in bootstrap": (diffs <= 0).mean(), "resamples": B, "unit": "validation row"}, diffs
order = cv_tab["Macro-F1 mean"].sort_values(ascending=False).index.tolist()
pairs = [(order[0], order[1]), (order[0], "LogReg") if order[0] != "LogReg" else (order[0], order[2]), ("RandomForest", "GradBoost")]
pairs = list(dict.fromkeys(pairs))
boot_rows, boot_draws = [], {}
for a, b in pairs:
    row, d = paired_bootstrap(a, b); boot_rows.append(row); boot_draws[f"{a} − {b}"] = d
boot_tab = pd.DataFrame(boot_rows)
save_table(boot_tab, "q5_paired_bootstrap", index=False)
fig, ax = plt.subplots(figsize=(7, 4))
for k, d in boot_draws.items():
    ax.hist(d, bins=50, alpha=.5, label=k)
ax.axvline(0, c="k", ls="--"); ax.set_xlabel("Δ Macro-F1 (bootstrap replicates)"); ax.legend(fontsize=8)
ax.set_title(f"Paired bootstrap on validation (B={B})")
plt.tight_layout(); plt.savefig(FIG / "q5_paired_bootstrap.png", dpi=150); plt.close()
boot_tab.round(4)

# %% [markdown]
# ## (d) Multi-criteria selection
# Measured criteria: validation Macro-F1, robustness (mean Macro-F1 over missing-rate severities),
# training time (refit on train), inference time (validation set).
# Ordinal criteria (1 = worst, 5 = best), assigned before looking at the ranking:
# * interpretability – LogReg 5 (signed coefficients), DecisionTree 4 (readable paths, but depth>4 is long),
#   kNN 2 (only example-based explanations), RandomForest 2, GradBoost 2 (need post-hoc tools).
# * implementation simplicity – LogReg 5, DecisionTree 5, kNN 4 (must store the full training set),
#   RandomForest 3, GradBoost 3 (more hyperparameters, sequential training).

# %%
cost = {}
for n, m in models.items():
    mm = clone(m); t0 = time.time(); mm.fit(X_tr, y_tr); t_fit = time.time() - t0
    t0 = time.time(); mm.predict(X_va); t_inf = time.time() - t0
    cost[n] = (t_fit, t_inf)
crit = pd.DataFrame({
    "val Macro-F1": {n: f1_score(y_va, val_pred[n], average="macro") for n in models},
    "robustness (mean F1, missing)": piv["mean over severities"],
    "interpretability (1-5)": {"LogReg": 5, "DecisionTree": 4, "kNN": 2, "RandomForest": 2, "GradBoost": 2},
    "train time s": {n: c[0] for n, c in cost.items()},
    "inference time s": {n: c[1] for n, c in cost.items()},
    "implementation simplicity (1-5)": {"LogReg": 5, "DecisionTree": 5, "kNN": 4, "RandomForest": 3, "GradBoost": 3},
}).loc[list(models)]
benefit = {"val Macro-F1": True, "robustness (mean F1, missing)": True, "interpretability (1-5)": True,
           "train time s": False, "inference time s": False, "implementation simplicity (1-5)": True}
def normalise(df):
    out = pd.DataFrame(index=df.index)
    for c in df:
        v = np.log10(df[c]) if c.endswith("time s") else df[c]   # times span orders of magnitude
        s = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else v * 0 + 1
        out[c] = s if benefit[c] else 1 - s
    return out
norm = normalise(crit)
W0 = pd.Series({"val Macro-F1": 0.35, "robustness (mean F1, missing)": 0.20, "interpretability (1-5)": 0.15,
                "train time s": 0.10, "inference time s": 0.10, "implementation simplicity (1-5)": 0.10})
score0 = norm.mul(W0).sum(1).sort_values(ascending=False)
mcda = crit.assign(**{"weighted score": score0}).sort_values("weighted score", ascending=False)
save_table(mcda, "q5_mcda_table")
save_table(norm.round(3), "q5_mcda_normalised")
print("baseline weights:", W0.to_dict()); print("selected (baseline weights):", score0.index[0])
mcda.round(4)

# %%
# Sensitivity analysis
# (i) one-at-a-time: each weight ×0.5 and ×2 (others renormalised)
sens = []
for c in W0.index:
    for f in [0, 0.5, 2, 3]:
        w = W0.copy(); w[c] *= f; w /= w.sum()
        s = norm.mul(w).sum(1)
        sens.append({"criterion changed": c, "factor": f, "winner": s.idxmax(), "runner-up": s.nlargest(2).index[1],
                     "margin": s.max() - s.nlargest(2).iloc[1]})
sens = pd.DataFrame(sens); save_table(sens, "q5_mcda_sensitivity_oat", index=False)
# (ii) random weights from a Dirichlet(1,...,1) = uniform over all weightings
rng = np.random.RandomState(SEED)
Wr = rng.dirichlet(np.ones(len(W0)), 10000)
win_idx = (norm.values @ Wr.T).argmax(0)
win_share = pd.Series(norm.index[win_idx]).value_counts(normalize=True).rename("share of 10,000 random weightings won")
# (iii) only performance + robustness matter
w_perf = pd.Series(0.0, index=W0.index); w_perf[["val Macro-F1", "robustness (mean F1, missing)"]] = [0.7, 0.3]
print("winner if only performance (0.7) + robustness (0.3):", norm.mul(w_perf).sum(1).idxmax())
save_table(win_share.to_frame(), "q5_mcda_sensitivity_dirichlet")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
pv = sens.pivot(index="criterion changed", columns="factor", values="winner")
axes[0].axis("off"); tb = axes[0].table(cellText=pv.values, rowLabels=pv.index, colLabels=[f"×{c}" for c in pv.columns], loc="center")
tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.4); axes[0].set_title("Winner when one weight is scaled")
win_share.plot.bar(ax=axes[1], color="tab:green"); axes[1].set_ylabel("share of wins"); axes[1].set_title("Dirichlet random weights")
plt.tight_layout(); plt.savefig(FIG / "q5_mcda_sensitivity.png", dpi=150); plt.close()
print(win_share); pv

# %% [markdown]
# ## (e) Freeze, then ONE final evaluation on the untouched test set

# %%
selected = score0.index[0]
frozen = {"selection rule": "highest weighted multi-criteria score with baseline weights (validation-based)",
          "weights": W0.to_dict(), "selected model": selected, "decision threshold": 0.5,
          "candidates": {n: {k: str(v) for k, v in m[-1].get_params().items()} for n, m in models.items()},
          "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(frozen, open(TAB / "q5_frozen_config.json", "w"), indent=2)
print("FROZEN. selected:", selected)

# %%
# ---- TEST SET OPENED HERE (single pass, no further tuning) ----
test_rows, test_pred = {}, {}
for n, m in models.items():
    p = m.predict(X_te); s = m.predict_proba(X_te)[:, 1]; test_pred[n] = p
    rep = classification_report(y_te, p, output_dict=True)
    test_rows[n] = {"Macro-F1": f1_score(y_te, p, average="macro"), "Accuracy": accuracy_score(y_te, p),
                    "ROC-AUC": roc_auc_score(y_te, s), "PR-AUC": average_precision_score(y_te, s),
                    "R(>50K)": rep["1"]["recall"], "P(>50K)": rep["1"]["precision"],
                    "val Macro-F1": crit.loc[n, "val Macro-F1"]}
test_tab = pd.DataFrame(test_rows).T
test_tab["test − val (Macro-F1)"] = test_tab["Macro-F1"] - test_tab["val Macro-F1"]
save_table(test_tab, "q5_test_results")
# Bootstrap CI of the selected model's test Macro-F1 (unit: test row, B=2000)
rng = np.random.RandomState(SEED); yt = y_te.values; ps = test_pred[selected]
bs = [f1_score(yt[i], ps[i], average="macro") for i in (rng.randint(0, len(yt), len(yt)) for _ in range(B))]
print(f"selected = {selected}; test Macro-F1 = {f1_score(yt, ps, average='macro'):.4f} "
      f"(95% bootstrap CI {np.percentile(bs, 2.5):.4f} – {np.percentile(bs, 97.5):.4f})")
print("confusion matrix (selected, test):\n", confusion_matrix(y_te, ps))
test_tab.round(4)
