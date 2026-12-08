# %% [markdown]
# # Q4 – Decision Trees, Bagging and Boosting
# Same Adult split and protocol as Q2: 5-fold stratified CV on TRAIN (Macro-F1) for tuning,
# VALIDATION for reporting/curves. Test split untouched.

# %%
import sys, time, json, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score
from src.common import *

X_tr, X_va, X_te, y_tr, y_va, y_te = get_adult_splits()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
MODELS = ROOT / "results" / "models"
tree_pre = lambda: make_preprocessor(scale=False, dense=True)   # trees: no scaling needed

def val_metrics(m, X=X_va, y=y_va):
    p = m.predict(X); s = m.predict_proba(X)[:, 1]
    return {"Macro-F1": f1_score(y, p, average="macro"), "Accuracy": accuracy_score(y, p),
            "ROC-AUC": roc_auc_score(y, s), "PR-AUC": average_precision_score(y, s)}

# %% [markdown]
# ## (b) Single decision tree: criterion and complexity controls

# %%
dt_grid = {"clf__criterion": ["gini", "entropy", "log_loss"], "clf__max_depth": [4, 6, 8, 10, 14, None],
           "clf__min_samples_leaf": [1, 10, 50], "clf__ccp_alpha": [0.0, 1e-4, 1e-3]}
dt = Pipeline([("pre", tree_pre()), ("clf", DecisionTreeClassifier(random_state=SEED))])
t0 = time.time()
gs_dt = GridSearchCV(dt, dt_grid, scoring="f1_macro", cv=cv, n_jobs=-1, return_train_score=True).fit(X_tr, y_tr)
print(f"DT best {gs_dt.best_params_}  CV Macro-F1={gs_dt.best_score_:.4f} ({time.time()-t0:.0f}s)")
r = pd.DataFrame(gs_dt.cv_results_)
crit = r.groupby("param_clf__criterion").apply(lambda g: g.loc[g.mean_test_score.idxmax(),
        ["mean_test_score", "std_test_score", "mean_train_score", "param_clf__max_depth", "param_clf__min_samples_leaf", "param_clf__ccp_alpha"]])
save_table(crit, "q4_dt_criterion_comparison")
print("note: in sklearn 'entropy' and 'log_loss' are the same criterion (Shannon information gain)")
crit

# %%
# Effect of each complexity control (others at best value)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
best = gs_dt.best_params_
for ax, p in zip(axes, ["clf__max_depth", "clf__min_samples_leaf", "clf__ccp_alpha"]):
    def same(col, v):  # None is stored as NaN by pandas; compare None/NaN and numbers safely
        if v is None:
            return col.isna().values
        if isinstance(v, str):
            return (col.astype(str) == v).values
        return (pd.to_numeric(col, errors="coerce") == v).values
    mask = np.ones(len(r), bool)
    for q in ["clf__criterion", "clf__max_depth", "clf__min_samples_leaf", "clf__ccp_alpha"]:
        if q != p:
            mask &= same(r["param_" + q], best[q])
    g = r[mask]
    xs = [str(v) for v in g["param_" + p]]
    ax.plot(xs, g.mean_train_score, "o-", label="train (CV folds)"); ax.plot(xs, g.mean_test_score, "o-", label="CV validation")
    ax.set_xlabel(p.split("__")[1]); ax.set_ylabel("Macro-F1"); ax.legend(); ax.grid(alpha=.3)
plt.suptitle("Decision tree complexity controls"); plt.tight_layout(); plt.savefig(FIG / "q4_dt_complexity.png", dpi=150); plt.close()

# %%
# Small, interpretable tree (depth 3) for visualisation of decision paths
small = Pipeline([("pre", tree_pre()), ("clf", DecisionTreeClassifier(max_depth=3, criterion=best["clf__criterion"], random_state=SEED))]).fit(X_tr, y_tr)
fn = [n.replace("num__", "").replace("cat__", "") for n in small[0].get_feature_names_out()]
fig = plt.figure(figsize=(22, 9))
plot_tree(small[-1], feature_names=fn, class_names=["<=50K", ">50K"], filled=True, rounded=True, fontsize=9, proportion=True)
plt.savefig(FIG / "q4_small_tree.png", dpi=130, bbox_inches="tight"); plt.close()
rules = export_text(small[-1], feature_names=fn, show_weights=True)
(TAB / "q4_small_tree_rules.txt").write_text(rules)
print(rules)
print("small tree validation:", {k: round(v, 4) for k, v in val_metrics(small).items()})
# Leaf summary on VALIDATION data: n, P(>50K)
leaf = small[-1].apply(small[0].transform(X_va))
leaf_tab = pd.DataFrame({"leaf": leaf, "y": y_va}).groupby("leaf").agg(n_val=("y", "size"), pos_rate_val=("y", "mean"))
save_table(leaf_tab, "q4_small_tree_leaves")
leaf_tab

# %% [markdown]
# ## (c) Random forest

# %%
rf = Pipeline([("pre", tree_pre()), ("clf", RandomForestClassifier(n_jobs=-1, random_state=SEED))])
rf_grid = {"clf__n_estimators": [100, 300], "clf__max_depth": [10, 20, None], "clf__max_features": ["sqrt", 0.5]}
t0 = time.time()
gs_rf = GridSearchCV(rf, rf_grid, scoring="f1_macro", cv=cv, n_jobs=1, return_train_score=True).fit(X_tr, y_tr)
print(f"RF best {gs_rf.best_params_}  CV Macro-F1={gs_rf.best_score_:.4f} ({time.time()-t0:.0f}s)")
rf_tab = pd.DataFrame(gs_rf.cv_results_)[["param_clf__n_estimators", "param_clf__max_depth", "param_clf__max_features",
                                           "mean_train_score", "mean_test_score", "std_test_score"]]
save_table(rf_tab, "q4_rf_grid", index=False)
rf_tab.sort_values("mean_test_score", ascending=False)

# %%
# Train/validation behaviour vs number of trees, depth and max_features (fit on train, score on validation)
pre_fit = tree_pre().fit(X_tr); Ztr, Zva = pre_fit.transform(X_tr), pre_fit.transform(X_va)
rows = []
for mf in ["sqrt", 0.5, 1.0]:           # 1.0 = plain bagging of trees (no feature randomisation)
    for depth in [10, None]:
        m = RandomForestClassifier(n_estimators=1, warm_start=True, max_features=mf, max_depth=depth, n_jobs=-1, random_state=SEED)
        for n in [1, 5, 10, 25, 50, 100, 200, 300]:
            m.set_params(n_estimators=n); m.fit(Ztr, y_tr)
            rows.append({"max_features": str(mf), "max_depth": str(depth), "n_trees": n,
                         "train Macro-F1": f1_score(y_tr, m.predict(Ztr), average="macro"),
                         "val Macro-F1": f1_score(y_va, m.predict(Zva), average="macro"),
                         "val ROC-AUC": roc_auc_score(y_va, m.predict_proba(Zva)[:, 1])})
        # tree diversity: mean pairwise correlation of individual trees' P(>50K) on validation
        P = np.array([t.predict_proba(Zva)[:, 1] for t in m.estimators_[:60]])
        C = np.corrcoef(P); rows[-1]["mean tree corr"] = C[np.triu_indices_from(C, 1)].mean()
        rows[-1]["single-tree val Macro-F1 (mean)"] = np.mean([f1_score(y_va, (p > .5), average="macro") for p in P])
rf_curve = pd.DataFrame(rows)
save_table(rf_curve, "q4_rf_curves", index=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for (mf, d), g in rf_curve.groupby(["max_features", "max_depth"]):
    l, = axes[0].plot(g.n_trees, g["val Macro-F1"], "o-", label=f"max_features={mf}, depth={d}")
    axes[0].plot(g.n_trees, g["train Macro-F1"], ":", c=l.get_color())
axes[0].set_xscale("log"); axes[0].set_xlabel("number of trees"); axes[0].set_ylabel("Macro-F1 (solid=val, dotted=train)")
axes[0].legend(fontsize=7); axes[0].set_title("Random forest: trees, depth, max_features")
div = rf_curve.dropna(subset=["mean tree corr"])
axes[1].bar(range(len(div)), div["mean tree corr"], color="tab:purple")
axes[1].set_xticks(range(len(div))); axes[1].set_xticklabels([f"mf={a}\nd={b}" for a, b in zip(div.max_features, div.max_depth)], fontsize=8)
axes[1].set_ylabel("mean pairwise correlation of tree outputs"); axes[1].set_title("Tree correlation (validation)")
plt.tight_layout(); plt.savefig(FIG / "q4_rf_behaviour.png", dpi=150); plt.close()
div[["max_features", "max_depth", "mean tree corr", "single-tree val Macro-F1 (mean)", "val Macro-F1"]]

# %% [markdown]
# ## (d) Boosting: AdaBoost and Gradient Boosting

# %%
ada = Pipeline([("pre", tree_pre()), ("clf", AdaBoostClassifier(random_state=SEED))])  # base learner: depth-1 stump
gs_ada = GridSearchCV(ada, {"clf__n_estimators": [100, 300, 600], "clf__learning_rate": [0.1, 0.5, 1.0]},
                      scoring="f1_macro", cv=cv, n_jobs=-1, return_train_score=True)
t0 = time.time(); gs_ada.fit(X_tr, y_tr)
print(f"AdaBoost best {gs_ada.best_params_}  CV Macro-F1={gs_ada.best_score_:.4f} ({time.time()-t0:.0f}s)")
gb = Pipeline([("pre", tree_pre()), ("clf", GradientBoostingClassifier(max_depth=3, random_state=SEED))])
gs_gb = GridSearchCV(gb, {"clf__n_estimators": [100, 300, 600, 1000], "clf__learning_rate": [0.05, 0.1, 0.3]},
                     scoring="f1_macro", cv=cv, n_jobs=-1, return_train_score=True)
t0 = time.time(); gs_gb.fit(X_tr, y_tr)
print(f"GradBoost best {gs_gb.best_params_}  CV Macro-F1={gs_gb.best_score_:.4f} ({time.time()-t0:.0f}s)")
boost_tab = pd.concat([pd.DataFrame(g.cv_results_).assign(model=n) for n, g in [("AdaBoost", gs_ada), ("GradBoost", gs_gb)]])[
    ["model", "param_clf__n_estimators", "param_clf__learning_rate", "mean_train_score", "mean_test_score", "std_test_score"]]
save_table(boost_tab, "q4_boosting_grid", index=False)
boost_tab

# %%
# Performance vs number of boosting stages (staged predictions; fit on train, scored on train & validation)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
stage_rows = []
for ax, (name, cls, lrs, extra) in zip(axes, [("AdaBoost", AdaBoostClassifier, [0.1, 0.5, 1.0], {}),
                                             ("GradBoost", GradientBoostingClassifier, [0.05, 0.1, 0.3], {"max_depth": 3})]):
    for lr in lrs:
        m = cls(n_estimators=1000, learning_rate=lr, random_state=SEED, **extra).fit(Ztr, y_tr)
        tr = [f1_score(y_tr, p, average="macro") for p in m.staged_predict(Ztr)]
        va = [f1_score(y_va, p, average="macro") for p in m.staged_predict(Zva)]
        l, = ax.plot(range(1, len(va) + 1), va, label=f"lr={lr} val")
        ax.plot(range(1, len(tr) + 1), tr, ":", c=l.get_color())
        stage_rows.append({"model": name, "lr": lr, "best stage (val)": int(np.argmax(va)) + 1, "val Macro-F1 at best": max(va),
                           "val Macro-F1 @1000": va[-1], "train Macro-F1 @1000": tr[-1]})
    ax.set_xscale("log"); ax.set_xlabel("number of estimators"); ax.set_ylabel("Macro-F1 (solid=val, dotted=train)")
    ax.set_title(name); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "q4_boosting_stages.png", dpi=150); plt.close()
stage_tab = pd.DataFrame(stage_rows); save_table(stage_tab, "q4_boosting_stages", index=False)
stage_tab

# %% [markdown]
# ## (e) Comparison: performance, cost, importance

# %%
cands = {"DecisionTree": gs_dt.best_estimator_, "RandomForest": gs_rf.best_estimator_,
         "AdaBoost": gs_ada.best_estimator_, "GradBoost": gs_gb.best_estimator_,
         "LogReg (Q2 ref)": joblib.load(MODELS / "q2_LogReg.joblib")}
cv_scores = {"DecisionTree": gs_dt, "RandomForest": gs_rf, "AdaBoost": gs_ada, "GradBoost": gs_gb}
comp = {}
for name, m in cands.items():
    m = clone(m); t0 = time.time(); m.fit(X_tr, y_tr); t_fit = time.time() - t0
    t0 = time.time(); m.predict_proba(X_va); t_inf = time.time() - t0
    comp[name] = {**val_metrics(m), "train time s": t_fit, "inference time s (9,758 rows)": t_inf}
    if name in cv_scores:
        g = cv_scores[name]; comp[name]["CV Macro-F1"] = g.best_score_; comp[name]["CV std"] = g.cv_results_["std_test_score"][g.best_index_]
    cands[name] = m
    joblib.dump(m, MODELS / f"q4_{name.split(' ')[0]}.joblib", compress=3)
comp_tab = pd.DataFrame(comp).T
save_table(comp_tab, "q4_comparison")
json.dump({n: {k: str(v) for k, v in g.best_params_.items()} for n, g in cv_scores.items()}, open(TAB / "q4_best_params.json", "w"), indent=2)
comp_tab

# %%
# Built-in (impurity) importance aggregated back to original columns vs permutation importance on VALIDATION
def builtin_importance(m):
    names = m[0].get_feature_names_out()
    imp = pd.Series(m[-1].feature_importances_, index=names)
    orig = [next(c for c in ADULT_NUM + ADULT_CAT if n.split("__")[1].startswith(c)) for n in names]
    return imp.groupby(orig).sum()
imp_rows = {}
for name in ["RandomForest", "GradBoost"]:
    m = cands[name]
    imp_rows[(name, "impurity")] = builtin_importance(m)
    pi = permutation_importance(m, X_va, y_va, scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp_rows[(name, "permutation mean")] = pd.Series(pi.importances_mean, index=X_va.columns)
    imp_rows[(name, "permutation std")] = pd.Series(pi.importances_std, index=X_va.columns)
imp_tab = pd.DataFrame(imp_rows)
save_table(imp_tab, "q4_feature_importance")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, name in zip(axes, ["RandomForest", "GradBoost"]):
    t = imp_tab[name].sort_values("permutation mean")
    yy = np.arange(len(t))
    ax.barh(yy - .2, t["impurity"] / t["impurity"].sum(), .4, label="impurity (normalised)")
    ax.barh(yy + .2, t["permutation mean"] / t["permutation mean"].clip(lower=0).sum(), .4, xerr=t["permutation std"] / t["permutation mean"].clip(lower=0).sum(), label="permutation on validation (normalised)")
    ax.set_yticks(yy); ax.set_yticklabels(t.index); ax.set_title(name); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "q4_feature_importance.png", dpi=150); plt.close()
imp_tab.round(4)

# %%
# Misleading-importance demonstration: append a pure-noise continuous column and a pure-noise
# high-cardinality ID-like column; neither carries information about the target.
rng = np.random.RandomState(SEED)
Xn_tr = X_tr.assign(noise_continuous=rng.normal(size=len(X_tr)), noise_id=rng.randint(0, 5000, len(X_tr)))
Xn_va = X_va.assign(noise_continuous=rng.normal(size=len(X_va)), noise_id=rng.randint(0, 5000, len(X_va)))
num_n = ADULT_NUM + ["noise_continuous", "noise_id"]
rf_n = Pipeline([("pre", make_preprocessor(scale=False, dense=True, num_cols=num_n)),
                 ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED))]).fit(Xn_tr, y_tr)
names = rf_n[0].get_feature_names_out()
imp = pd.Series(rf_n[-1].feature_importances_, index=names)
orig = [next(c for c in num_n + ADULT_CAT if n.split("__")[1].startswith(c)) for n in names]
imp = imp.groupby(orig).sum()
pi = permutation_importance(rf_n, Xn_va, y_va, scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=-1)
noise_tab = pd.DataFrame({"impurity importance": imp, "impurity rank": imp.rank(ascending=False),
                          "permutation (val)": pd.Series(pi.importances_mean, index=Xn_va.columns)}).sort_values("impurity importance", ascending=False)
noise_tab["permutation rank"] = noise_tab["permutation (val)"].rank(ascending=False)
save_table(noise_tab, "q4_noise_importance_demo")
print("RF (unrestricted depth) with noise columns – validation Macro-F1:", round(f1_score(y_va, rf_n.predict(Xn_va), average="macro"), 4))
noise_tab.round(4)

# %%
# Correlated features share / swap importance: relationship vs marital_status
print(pd.crosstab(X_tr.relationship, X_tr.marital_status).loc[["Husband", "Wife"]])
drop_rel = Pipeline([("pre", make_preprocessor(scale=False, dense=True, cat_cols=[c for c in ADULT_CAT if c != "relationship"])),
                     ("clf", clone(cands["RandomForest"][-1]))]).fit(X_tr, y_tr)
print("RF val Macro-F1 with relationship:", round(comp_tab.loc["RandomForest", "Macro-F1"], 4),
      "| without relationship:", round(f1_score(y_va, drop_rel.predict(X_va), average="macro"), 4))
print("marital_status impurity importance with/without relationship:",
      round(imp_tab.loc["marital_status", ("RandomForest", "impurity")], 4), "/",
      round(builtin_importance(drop_rel).loc["marital_status"], 4))
print("done")
