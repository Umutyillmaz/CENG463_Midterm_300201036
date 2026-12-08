# %% [markdown]
# # Q2 – Classification Algorithms and Error Analysis
# Protocol (identical for every model): hyperparameters chosen by 5-fold stratified CV on the
# TRAIN split (selection metric = Macro-F1); the selected configuration is refit on the full
# train split and evaluated on the VALIDATION split. The test split is not used here.

# %%
import sys, time, json, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score, average_precision_score,
                             RocCurveDisplay, PrecisionRecallDisplay, balanced_accuracy_score)
from src.common import *

X_tr, X_va, X_te, y_tr, y_va, y_te = get_adult_splits()
print("train", X_tr.shape, "val", X_va.shape, "(test not used)")
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
MODELS = ROOT / "results" / "models"; MODELS.mkdir(exist_ok=True)

# %% [markdown]
# ## (a, b) Models, representations and tuning grids

# %%
def discretised_preprocessor(n_bins=5):
    """Fully binary representation for Bernoulli NB: numeric -> quantile bins -> one-hot."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot", strategy="quantile",
                                             quantile_method="averaged_inverted_cdf"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10))])
    return ColumnTransformer([("num", num, ADULT_NUM), ("cat", cat, ADULT_CAT)])

specs = {
    "Dummy (majority)": (Pipeline([("pre", make_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))]),
                         {}),
    "LogReg": (Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=3000))]),
               {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
    "GaussianNB (scaled+one-hot)": (Pipeline([("pre", make_preprocessor(dense=True)), ("clf", GaussianNB())]),
               {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]}),
    "BernoulliNB (binned+one-hot)": (Pipeline([("pre", discretised_preprocessor()), ("clf", BernoulliNB())]),
               {"pre__num__bin__n_bins": [3, 5, 10], "clf__alpha": [0.01, 0.1, 1, 10]}),
    "kNN": (Pipeline([("pre", make_preprocessor()), ("clf", KNeighborsClassifier(n_jobs=-1))]),
            {"clf__n_neighbors": [5, 15, 31, 51], "clf__weights": ["uniform", "distance"]}),
}
grid_df = []
for name, (pipe, grid) in specs.items():
    s = pd.Series({k: str(v) for k, v in grid.items()}, name=name)
    grid_df.append(s)
save_table(pd.DataFrame(grid_df).fillna("—"), "q2_search_spaces")

# %%
searches, cv_rows = {}, []
for name, (pipe, grid) in specs.items():
    t0 = time.time()
    gs = GridSearchCV(pipe, grid or {"clf__strategy": ["most_frequent"]}, scoring="f1_macro",
                      cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_tr, y_tr)
    searches[name] = gs
    r = pd.DataFrame(gs.cv_results_)
    r.insert(0, "model", name)
    cv_rows.append(r[["model", "params", "mean_test_score", "std_test_score", "rank_test_score"]])
    print(f"{name:32s} best CV Macro-F1={gs.best_score_:.4f} params={gs.best_params_} ({time.time()-t0:.1f}s)")
cv_all = pd.concat(cv_rows, ignore_index=True)
save_table(cv_all, "q2_cv_grid_results", index=False)

# %%
# Effect of each hyperparameter (CV Macro-F1)
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
r = pd.DataFrame(searches["LogReg"].cv_results_)
for cw, g in r.groupby(r.param_clf__class_weight.astype(str)):
    axes[0].semilogx(g.param_clf__C.astype(float), g.mean_test_score, "o-", label=f"class_weight={cw}")
axes[0].set_title("LogReg"); axes[0].set_xlabel("C"); axes[0].legend(fontsize=7)
r = pd.DataFrame(searches["GaussianNB (scaled+one-hot)"].cv_results_)
axes[1].semilogx(r.param_clf__var_smoothing.astype(float), r.mean_test_score, "o-")
axes[1].set_title("GaussianNB"); axes[1].set_xlabel("var_smoothing")
r = pd.DataFrame(searches["BernoulliNB (binned+one-hot)"].cv_results_)
for nb, g in r.groupby("param_pre__num__bin__n_bins"):
    axes[2].semilogx(g.param_clf__alpha.astype(float), g.mean_test_score, "o-", label=f"n_bins={nb}")
axes[2].set_title("BernoulliNB"); axes[2].set_xlabel("alpha (smoothing)"); axes[2].legend(fontsize=7)
r = pd.DataFrame(searches["kNN"].cv_results_)
for w, g in r.groupby("param_clf__weights"):
    axes[3].plot(g.param_clf__n_neighbors.astype(int), g.mean_test_score, "o-", label=w)
axes[3].set_title("kNN"); axes[3].set_xlabel("k"); axes[3].legend(fontsize=7)
for a in axes: a.set_ylabel("CV Macro-F1"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "q2_hyperparameter_effects.png", dpi=150); plt.close()

# %% [markdown]
# ## (c) Validation metrics

# %%
def evaluate(model, X, y):
    pred = model.predict(X)
    out = {"Accuracy": accuracy_score(y, pred), "Balanced Acc": balanced_accuracy_score(y, pred),
           "Macro-F1": f1_score(y, pred, average="macro")}
    rep = classification_report(y, pred, output_dict=True, zero_division=0)
    for c, lab in [("0", "<=50K"), ("1", ">50K")]:
        out[f"P({lab})"], out[f"R({lab})"], out[f"F1({lab})"] = rep[c]["precision"], rep[c]["recall"], rep[c]["f1-score"]
    score = model.predict_proba(X)[:, 1]
    out["ROC-AUC"], out["PR-AUC"] = roc_auc_score(y, score), average_precision_score(y, score)
    return out, pred, score

val_rows, preds, scores = {}, {}, {}
for name, gs in searches.items():
    m = gs.best_estimator_
    t0 = time.time(); m.predict(X_va); t_inf = time.time() - t0
    val_rows[name], preds[name], scores[name] = evaluate(m, X_va, y_va)
    val_rows[name]["CV Macro-F1 (mean±std)"] = f"{gs.best_score_:.4f}±{gs.cv_results_['std_test_score'][gs.best_index_]:.4f}"
    val_rows[name]["val inference s"] = t_inf
    joblib.dump(m, MODELS / f"q2_{name.split(' ')[0]}.joblib", compress=3)
val_tab = pd.DataFrame(val_rows).T
save_table(val_tab, "q2_validation_metrics")
json.dump({k: {p: str(v) for p, v in g.best_params_.items()} for k, g in searches.items()},
          open(TAB / "q2_best_params.json", "w"), indent=2)
val_tab

# %%
fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
for ax, (name, p) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_va, p), display_labels=["<=50K", ">50K"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(name, fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "q2_confusion_matrices.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for name, s in scores.items():
    RocCurveDisplay.from_predictions(y_va, s, name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_va, s, name=name, ax=axes[1])
axes[0].set_title("ROC (validation)"); axes[1].set_title("Precision–Recall (validation)")
axes[1].axhline(y_va.mean(), ls="--", c="gray", lw=.8)
plt.tight_layout(); plt.savefig(FIG / "q2_roc_pr_curves.png", dpi=150); plt.close()

# %% [markdown]
# ### Decision threshold
# The 0.5 threshold is arbitrary for imbalanced data. The threshold maximising Macro-F1 is chosen
# on OUT-OF-FOLD training predictions (never on validation), then applied to validation.

# %%
best_lr = searches["LogReg"].best_estimator_
oof = cross_val_predict(clone(best_lr), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
ths = np.linspace(0.05, 0.95, 91)
f1_oof = [f1_score(y_tr, oof >= t, average="macro") for t in ths]
t_star = ths[int(np.argmax(f1_oof))]
f1_val = [f1_score(y_va, scores["LogReg"] >= t, average="macro") for t in ths]
thr_tab = pd.DataFrame({"threshold": [0.5, t_star],
                        "val Macro-F1": [f1_score(y_va, scores["LogReg"] >= t, average="macro") for t in (0.5, t_star)],
                        "val R(>50K)": [((scores["LogReg"] >= t) & (y_va == 1)).sum() / y_va.sum() for t in (0.5, t_star)]},
                       index=["default", "tuned on OOF train"])
save_table(thr_tab, "q2_threshold")
plt.figure(figsize=(6, 4)); plt.plot(ths, f1_oof, label="train OOF (used to choose)"); plt.plot(ths, f1_val, label="validation (reported)")
plt.axvline(t_star, ls="--", c="k"); plt.xlabel("threshold"); plt.ylabel("Macro-F1"); plt.title("LogReg threshold sweep"); plt.legend()
plt.tight_layout(); plt.savefig(FIG / "q2_threshold_sweep.png", dpi=150); plt.close()
thr_tab

# %% [markdown]
# ## (d) Class imbalance – controlled interventions
# Hyperparameters held fixed; only the imbalance handling changes.
# * LogReg: class_weight None vs "balanced"
# * kNN: original training set vs random over-sampling of the minority class (TRAINING split only)

# %%
def oversample(X, y, seed=SEED):
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    extra = rng.choice(pos, len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)

C_best = searches["LogReg"].best_params_["clf__C"]
knn_params = {k.split("__")[1]: v for k, v in searches["kNN"].best_params_.items()}
X_os, y_os = oversample(X_tr, y_tr)
print("oversampled train class counts:", y_os.value_counts().to_dict())
variants = {
    "LogReg (no weighting)": (Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(C=C_best, max_iter=3000))]), X_tr, y_tr),
    "LogReg (class_weight=balanced)": (Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(C=C_best, class_weight="balanced", max_iter=3000))]), X_tr, y_tr),
    "kNN (original)": (Pipeline([("pre", make_preprocessor()), ("clf", KNeighborsClassifier(**knn_params, n_jobs=-1))]), X_tr, y_tr),
    "kNN (train oversampled)": (Pipeline([("pre", make_preprocessor()), ("clf", KNeighborsClassifier(**knn_params, n_jobs=-1))]), X_os, y_os),
}
imb = {}
for name, (m, Xf, yf) in variants.items():
    m.fit(Xf, yf); out, p, _ = evaluate(m, X_va, y_va)
    cm = confusion_matrix(y_va, p)
    out["FN (missed >50K)"], out["FP"] = cm[1, 0], cm[0, 1]
    imb[name] = out
imb_tab = pd.DataFrame(imb).T[["Accuracy", "Balanced Acc", "Macro-F1", "R(<=50K)", "R(>50K)", "P(>50K)", "FN (missed >50K)", "FP"]]
save_table(imb_tab, "q2_imbalance_interventions")
imb_tab

# %% [markdown]
# ## (e) Error analysis on validation (finalised candidate = best CV Macro-F1 model)

# %%
cand = max([k for k in searches if not k.startswith("Dummy")], key=lambda k: searches[k].best_score_)
print("finalised candidate:", cand)
p, s = preds[cand], scores[cand]
err = X_va.assign(true=y_va, pred=p, p_gt50k=s.round(3))
err["error_type"] = np.where((err.true == 1) & (err.pred == 0), "FN", np.where((err.true == 0) & (err.pred == 1), "FP", "correct"))
err["confidence_of_wrong"] = np.where(err.error_type == "FN", 1 - err.p_gt50k, err.p_gt50k)
wrong = err[err.error_type != "correct"]
print(wrong.error_type.value_counts())
# 20 most confident mistakes (10 FN + 10 FP) for manual inspection
sample = pd.concat([wrong[wrong.error_type == t].nlargest(10, "confidence_of_wrong") for t in ("FN", "FP")])
save_table(sample, "q2_misclassified_examples", index=True)
sample

# %%
# Group-level error profile: where does the model fail?
def profile(col):
    g = err.groupby(col, observed=True).agg(n=("true", "size"), pos_rate=("true", "mean"),
                                            error_rate=("error_type", lambda s: (s != "correct").mean()),
                                            FN_rate_among_pos=("error_type", lambda s: (s == "FN").sum()))
    g["FN_rate_among_pos"] = g["FN_rate_among_pos"] / (err.groupby(col, observed=True)["true"].sum().replace(0, np.nan))
    return g.sort_values("n", ascending=False)
err["capital_gain>0"] = err.capital_gain > 0
err["age_band"] = pd.cut(err.age, [16, 25, 35, 45, 55, 65, 91])
err["hours_band"] = pd.cut(err.hours_per_week, [0, 30, 40, 50, 100])
err["occupation_missing"] = X_va.occupation.isna()
profiles = {c: profile(c) for c in ["relationship", "capital_gain>0", "age_band", "hours_band", "occupation_missing", "sex"]}
for c, t in profiles.items():
    save_table(t, f"q2_error_profile_{c.replace('>', 'gt')}")
    print(f"\n== {c} ==\n", t.round(3))

# %%
# Score distributions of errors vs correct predictions
plt.figure(figsize=(6, 4))
for t, c in [("correct", "gray"), ("FN", "tab:red"), ("FP", "tab:blue")]:
    plt.hist(err.loc[err.error_type == t, "p_gt50k"], bins=40, alpha=.6, density=True, label=t, color=c)
plt.xlabel("predicted P(>50K)"); plt.ylabel("density"); plt.legend(); plt.title(f"{cand}: score distribution by outcome")
plt.tight_layout(); plt.savefig(FIG / "q2_error_score_distribution.png", dpi=150); plt.close()
print("done")
